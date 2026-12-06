"""6-phase JCLR-CRE continual trainer with atomic resume, C0-C6 comparators, and buffer guards."""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
import torch.nn.functional as F

from src.dynatree_cre.checkpoint import capture_rng_state, file_sha256, restore_rng_state
from src.dynatree_cre.jclr.data_track_b import GuardedTrackBStream, TrackBSample, build_seed_manifest
from src.dynatree_cre.jclr.losses import RoutingClassifierAlignmentLoss, build_route_incidence_matrix
from src.dynatree_cre.jclr.memory import StatisticalMemoryBank
from src.dynatree_cre.jclr.metrics import JCLRMetricsTracker, compute_classification_calibration
from src.dynatree_cre.jclr.model import JCLRConfig, JCLRModel, PairedExtractionBatch
from src.dynatree_cre.jclr.sampler import ConditionalLatentSampler
from src.dynatree_cre.jclr.statistics import JointStatsEstimator
from src.dynatree_cre.trainer import set_deterministic_seed


class JCLRTrainer:
    """Executes T1..T_end task lifecycle enforcing strict task boundaries and M_raw=0."""

    def __init__(
        self,
        config: JCLRConfig,
        stream: GuardedTrackBStream,
        *,
        output_dir: str | Path | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.stream = stream
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.seed_manifest = build_seed_manifest(config.seed, config.subset_seed)
        set_deterministic_seed(config.seed)

        self.model = JCLRModel(config)
        self.estimator = JointStatsEstimator(
            estimator=config.estimator,
            shrinkage=config.shrinkage,
            eps=config.eps,
            n1_prior_var=config.n1_prior_var,
        )
        proj_fp = self.model.projection.fingerprint if self.model.projection.frozen else "pending_t1_fit"
        self.bank = StatisticalMemoryBank(projection_fingerprint=proj_fp, extraction_policy="assigned_route_frozen")
        self.metrics = JCLRMetricsTracker(stream.num_tasks)
        self.loss_fn = RoutingClassifierAlignmentLoss(
            alpha=config.alpha,
            beta=config.beta,
            gamma=config.gamma,
            detach_classifier_for_js=config.detach_classifier_for_js,
            detach_router_for_js=config.detach_router_for_js,
            js_temperature=config.js_temperature,
            ce_label_smoothing=config.ce_label_smoothing,
        )
        self.replay_rng = torch.Generator(device="cpu").manual_seed(int(self.seed_manifest["latent_sampling"]))
        self.shuffle_rng = torch.Generator(device="cpu").manual_seed(int(self.seed_manifest["pair_shuffling"]))
        self.last_extracted_pairs: PairedExtractionBatch | None = None
        self.stage_records: list[dict[str, Any]] = []

    def _fit_or_update_prompt(self, task_id: int, train_samples: list[TrackBSample]) -> dict[str, Any]:
        """Stage 2: train active prompt (and current classifier slots) strictly on current D_t train."""
        cfg = self.config
        device = self.model.device
        route_id = int(task_id)
        self.model.prompt_pool.set_active_route(route_id)
        self.model.classifier.set_old_trainable(False)

        params = [p for p in self.model.prompt_pool.parameters() if p.requires_grad] + [
            p for p in (self.model.classifier.current_weights, self.model.classifier.current_bias) if p.requires_grad
        ]
        opt = torch.optim.AdamW(params, lr=cfg.lr_prompt, weight_decay=cfg.weight_decay)
        amp_enabled = self.model.extractor.use_amp
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        order_rng = torch.Generator(device="cpu").manual_seed(int(self.seed_manifest["model_init"]) + int(task_id))
        n = len(train_samples)
        last_loss = 0.0
        truncated_total = 0

        for epoch in range(int(cfg.epochs_prompt)):
            perm = torch.randperm(n, generator=order_rng).tolist()
            opt.zero_grad()
            step_losses: list[float] = []
            for b_idx, st in enumerate(range(0, n, int(cfg.batch_size))):
                chunk = [train_samples[i] for i in perm[st : st + int(cfg.batch_size)]]
                batch = self.model.extractor.collate(chunk, max_seq_len=cfg.max_seq_len, device=device)
                if epoch == 0:
                    truncated_total += int(batch["truncated_marker_count"])
                p_tok = self.model.prompt_pool.get_prompt_for_route(route_id).unsqueeze(0).expand(
                    batch["input_ids"].size(0), -1, -1
                )
                z = self.model.extractor.encode_prompted(batch, p_tok)
                feat = self.model.projection.transform_z(z) if self.model.projection.frozen else z
                logits = self.model.classifier(feat.float())
                slots = self.model.classifier.class_ids_to_slots(batch["labels"])
                loss = F.cross_entropy(logits, slots) / float(max(1, cfg.grad_accum_steps))
                scaler.scale(loss).backward()
                step_losses.append(float(loss.item()) * float(max(1, cfg.grad_accum_steps)))
                if (b_idx + 1) % max(1, cfg.grad_accum_steps) == 0 or (st + int(cfg.batch_size)) >= n:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
            last_loss = float(sum(step_losses) / max(1, len(step_losses)))

        self.model.prompt_pool.freeze_all()
        return {"prompt_final_loss": last_loss, "prompt_truncated_markers": truncated_total}

    def _fit_t1_projection_if_needed(self, pairs: PairedExtractionBatch) -> None:
        if self.model.projection.frozen:
            return
        self.bank.projection_fingerprint = self.model.fit_t1_projection(pairs.q, pairs.z)

    @torch.no_grad()
    def _dev_conditional_diagnostic(
        self,
        task_id: int,
        val_samples: list[TrackBSample],
    ) -> dict[str, Any]:
        """Measure held-out conditional MSE and T1-projection diagnostics on clean current-task val."""
        clean_val = [s for s in val_samples if s.is_clean_val]
        if not clean_val:
            return {"val_samples": 0, "raw_val_samples": len(val_samples)}
        val_pairs = self.model.extractor.extract_paired(
            clean_val,
            route_id=task_id,
            prompt_pool=self.model.prompt_pool,
            max_seq_len=self.config.max_seq_len,
            batch_size=self.config.eval_batch_size,
            device=self.model.device,
        )
        proj_diag = self.model.projection.diagnose(val_pairs.q, val_pairs.z)
        a_val = self.model.projection.transform_q(val_pairs.q)
        b_val = self.model.projection.transform_z(val_pairs.z)
        cond_errs: list[float] = []
        mean_errs: list[float] = []
        for idx in range(val_pairs.y.size(0)):
            cid = int(val_pairs.y[idx].item())
            st = self.bank.get(cid)
            b_mean = st.mu_b
            b_cond = st.mu_b + (a_val[idx] - st.mu_a) @ st.b_reg.T
            cond_errs.append(float(((b_val[idx] - b_cond) ** 2).mean().item()))
            mean_errs.append(float(((b_val[idx] - b_mean) ** 2).mean().item()))
        self.model.eval()
        route_ids = self.model.get_route_ids()
        val_lz = self.model.classifier(b_val.to(self.model.device)).cpu()
        raw_val_lq = self.model.router(a_val.to(self.model.device))
        val_lq = self.model.aggregate_router_logits(raw_val_lq).cpu()
        pred_cls = [self.model.classifier.seen_ids[int(s.item())] for s in val_lz.argmax(dim=-1)]
        pred_rt = [route_ids[int(s.item())] for s in val_lq.argmax(dim=-1)]
        cls_acc = float(sum(p == int(y.item()) for p, y in zip(pred_cls, val_pairs.y)) / val_pairs.y.size(0))
        rt_acc = float(sum(p == int(task_id) for p in pred_rt) / val_pairs.y.size(0))
        cil_hits = 0
        for st_idx in range(0, len(clean_val), int(self.config.eval_batch_size)):
            v_chunk = clean_val[st_idx : st_idx + int(self.config.eval_batch_size)]
            v_batch = self.model.extractor.collate(v_chunk, max_seq_len=self.config.max_seq_len, device=self.model.device)
            cil_out = self.model.predict_cil(v_batch)
            cil_hits += int((cil_out["pred_classes"] == v_batch["labels"]).sum().item())
        val_cil_acc = float(cil_hits / max(1, len(clean_val)))
        return {
            "val_post_align": True,
            "val_samples": len(clean_val),
            "raw_val_samples": len(val_samples),
            "val_mean_only_mse": float(sum(mean_errs) / max(1, len(mean_errs))),
            "val_conditional_mse": float(sum(cond_errs) / max(1, len(cond_errs))),
            "val_classifier_acc": cls_acc,
            "val_router_acc": rt_acc,
            "val_cil_acc": val_cil_acc,
            "projection_diag": proj_diag,
        }

    def _fit_analytic_ridge_from_bank(self, ridge_alpha: float) -> dict[str, float]:
        """C8 closed-form Ridge router + classifier solved from aggregate bank moments only."""
        seen_cids = self.model.classifier.seen_ids
        seen_rids = self.model.router.seen_ids
        pz = self.model.classifier.in_dim
        pq = self.model.router.in_dim

        # Solve classifier B [pz+1, C] from X_aug^T X_aug = sum_c ((N_c-1)K_bb_c + N_c m_c m_c^T) + alpha*I
        g_z = torch.zeros(pz + 1, pz + 1, dtype=torch.float64)
        g_z[:pz, :pz] = float(ridge_alpha) * torch.eye(pz, dtype=torch.float64)
        rhs_z = torch.zeros(pz + 1, len(seen_cids), dtype=torch.float64)
        for slot, cid in enumerate(seen_cids):
            st = self.bank.get(cid)
            n_c = float(max(1, st.n_samples))
            mu = st.mu_b.double()
            g_z[:pz, :pz] += max(0.0, n_c - 1.0) * st.k_bb_eff.double() + n_c * torch.outer(mu, mu)
            g_z[:pz, pz] += n_c * mu
            g_z[pz, :pz] += n_c * mu
            g_z[pz, pz] += n_c
            rhs_z[:pz, slot] = n_c * mu
            rhs_z[pz, slot] = n_c
        sol_z = torch.linalg.solve(g_z, rhs_z)
        self.model.classifier.set_analytic_solution(sol_z[:pz].T.float(), sol_z[pz].float())

        # Solve router from aggregated route moments or relation-level moments
        g_q = torch.zeros(pq + 1, pq + 1, dtype=torch.float64)
        g_q[:pq, :pq] = float(ridge_alpha) * torch.eye(pq, dtype=torch.float64)
        n_q_targets = len(seen_rids)
        rhs_q = torch.zeros(pq + 1, n_q_targets, dtype=torch.float64)
        rid_to_slot = {rid: idx for idx, rid in enumerate(seen_rids)}
        for cid in seen_cids:
            st = self.bank.get(cid)
            n_c = float(max(1, st.n_samples))
            mu = st.mu_a.double()
            g_q[:pq, :pq] += max(0.0, n_c - 1.0) * st.k_aa_eff.double() + n_c * torch.outer(mu, mu)
            g_q[:pq, pq] += n_c * mu
            g_q[pq, :pq] += n_c * mu
            g_q[pq, pq] += n_c
            tgt_key = int(st.route_id) if self.config.router_granularity == "task" else int(cid)
            rslot = rid_to_slot[tgt_key]
            rhs_q[:pq, rslot] += n_c * mu
            rhs_q[pq, rslot] += n_c
        sol_q = torch.linalg.solve(g_q, rhs_q)
        self.model.router.set_analytic_solution(sol_q[:pq].T.float(), sol_q[pq].float())
        return {"align_total": 0.0, "align_ce_z": 0.0, "align_ce_q": 0.0, "align_js": 0.0, "analytic_ridge": 1.0}

    def _balanced_current_indices(self, cur_y_slots: torch.Tensor, target_n: int) -> torch.Tensor:
        """Return class-balanced current-task sample indices targeting target_n per class."""
        by_cls: dict[int, list[int]] = {}
        for idx, slot in enumerate(cur_y_slots.tolist()):
            by_cls.setdefault(int(slot), []).append(idx)
        chosen: list[torch.Tensor] = []
        for slot in sorted(by_cls):
            base = torch.tensor(by_cls[slot], dtype=torch.long)
            if base.numel() == target_n:
                chosen.append(base)
            elif base.numel() > target_n:
                perm = torch.randperm(base.numel(), generator=self.replay_rng)[:target_n]
                chosen.append(base[perm])
            else:
                extra = torch.randint(0, base.numel(), (target_n - base.numel(),), generator=self.replay_rng)
                chosen.append(torch.cat([base, base[extra]], dim=0))
        return torch.cat(chosen, dim=0) if chosen else torch.empty(0, dtype=torch.long)

    def _align_heads(
        self,
        *,
        task_id: int,
        cur_a: torch.Tensor,
        cur_b: torch.Tensor,
        cur_y: torch.Tensor,
        cur_routes: torch.Tensor,
    ) -> dict[str, float]:
        """Stage 4: train router gq and classifier gz jointly with real current + synthetic old features."""
        cfg = self.config
        if cfg.replay_mode == "analytic_ridge":
            self.model.prompt_pool.freeze_all()
            return self._fit_analytic_ridge_from_bank(cfg.ridge_alpha)
        device = self.model.device
        self.model.prompt_pool.freeze_all()
        self.model.router.train()
        self.model.classifier.train()
        self.model.router.set_old_trainable(True)
        self.model.classifier.set_old_trainable(True)
        if cfg.reinit_router_on_align:
            self.model.router.reinit_parameters()

        head_params = list(self.model.router.parameters()) + list(self.model.classifier.parameters())
        opt = torch.optim.AdamW(head_params, lr=cfg.lr_head, weight_decay=cfg.weight_decay)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, int(cfg.epochs_align)), eta_min=float(cfg.lr_head) * 0.05
            )
            if cfg.align_lr_schedule == "cosine"
            else None
        )

        seen_classes = sorted(self.bank.seen_class_ids())
        seen_routes = self.model.get_route_ids()
        old_classes = [c for c in seen_classes if int(self.model.class_to_route[c]) < int(task_id)]
        A = self.model.build_incidence(device=device)
        route_id_to_slot = {rid: idx for idx, rid in enumerate(seen_routes)}

        sampler = ConditionalLatentSampler(self.bank) if (old_classes and cfg.replay_mode != "none") else None
        cur_y_slots = self.model.classifier.class_ids_to_slots(cur_y).cpu()
        cur_r_slots = torch.tensor([route_id_to_slot[int(x.item())] for x in cur_routes], dtype=torch.long)

        cur_a_cpu = cur_a.detach().cpu()
        cur_b_cpu = cur_b.detach().cpu()
        cur_class_counts = torch.bincount(cur_y_slots).tolist() if cur_y_slots.numel() > 0 else []
        max_cur_count = max(cur_class_counts) if cur_class_counts else 0
        target_per_class = (
            max(int(cfg.samples_per_old_class), max_cur_count)
            if (cfg.balance_align_classes and sampler is not None)
            else int(cfg.samples_per_old_class)
        )
        bs = max(1, int(cfg.align_batch_size if cfg.align_batch_size is not None else cfg.batch_size))
        last_stats = {"align_total": 0.0, "align_ce_z": 0.0, "align_ce_q": 0.0, "align_js": 0.0}

        for epoch in range(int(cfg.epochs_align)):
            if cfg.balance_align_classes and cur_a_cpu.size(0) > 0 and max_cur_count > 0:
                cur_idx = self._balanced_current_indices(cur_y_slots, target_per_class if sampler is not None else max_cur_count)
                ep_cur_a = cur_a_cpu[cur_idx]
                ep_cur_b = cur_b_cpu[cur_idx]
                ep_cur_y = cur_y_slots[cur_idx]
                ep_cur_r = cur_r_slots[cur_idx]
            else:
                ep_cur_a, ep_cur_b, ep_cur_y, ep_cur_r = cur_a_cpu, cur_b_cpu, cur_y_slots, cur_r_slots

            # Sample fresh synthetic old features each epoch (ephemeral draw set; discarded cleanly)
            if sampler is not None:
                syn = sampler.sample(
                    old_classes,
                    n_per_class=target_per_class,
                    mode=cfg.replay_mode,
                    generator=self.replay_rng,
                    shuffle_generator=self.shuffle_rng,
                )
                syn_y_slots = self.model.classifier.class_ids_to_slots(syn.y)
                syn_r_slots = torch.tensor([route_id_to_slot[int(x.item())] for x in syn.routes], dtype=torch.long)
                all_a = torch.cat([ep_cur_a, syn.a], dim=0)
                all_b = torch.cat([ep_cur_b, syn.b], dim=0)
                all_y = torch.cat([ep_cur_y, syn_y_slots], dim=0)
                all_r = torch.cat([ep_cur_r, syn_r_slots], dim=0)
                is_rep = torch.cat([torch.zeros(ep_cur_a.size(0), dtype=torch.bool), torch.ones(syn.a.size(0), dtype=torch.bool)])
            else:
                all_a, all_b, all_y, all_r = ep_cur_a, ep_cur_b, ep_cur_y, ep_cur_r
                is_rep = torch.zeros(ep_cur_a.size(0), dtype=torch.bool)

            perm = torch.randperm(all_a.size(0), generator=self.replay_rng)
            ep_tot, ep_cz, ep_cq, ep_js, steps = 0.0, 0.0, 0.0, 0.0, 0
            for st in range(0, perm.numel(), bs):
                idx = perm[st : st + bs]
                ba = all_a[idx].to(device)
                bb = all_b[idx].to(device)
                by = all_y[idx].to(device)
                br = all_r[idx].to(device)
                rep_mask = is_rep[idx].to(device)

                opt.zero_grad()
                lz = self.model.classifier(bb)
                raw_lq = self.model.router(ba)
                lq = self.model.aggregate_router_logits(raw_lq, A)
                use_rel_q = cfg.router_granularity != "task"
                lq_ce = raw_lq if use_rel_q else lq
                q_tgt = by if use_rel_q else br
                # Explicit mixture weighting L_real + rho * L_replay
                if rep_mask.any() and (~rep_mask).any():
                    out_real = self.loss_fn(
                        lz[~rep_mask], lq[~rep_mask], by[~rep_mask], br[~rep_mask], A,
                        logits_q_ce=lq_ce[~rep_mask], q_ce_targets=q_tgt[~rep_mask],
                    )
                    out_rep = self.loss_fn(
                        lz[rep_mask], lq[rep_mask], by[rep_mask], br[rep_mask], A,
                        logits_q_ce=lq_ce[rep_mask], q_ce_targets=q_tgt[rep_mask],
                    )
                    loss = out_real.total_loss + float(cfg.rho) * out_rep.total_loss
                    cz = 0.5 * (out_real.ce_z + out_rep.ce_z)
                    cq = 0.5 * (out_real.ce_q + out_rep.ce_q)
                    js = 0.5 * (out_real.js_loss + out_rep.js_loss)
                elif rep_mask.any():
                    out = self.loss_fn(lz, lq, by, br, A, logits_q_ce=lq_ce, q_ce_targets=q_tgt)
                    loss = float(cfg.rho) * out.total_loss
                    cz, cq, js = out.ce_z, out.ce_q, out.js_loss
                else:
                    out = self.loss_fn(lz, lq, by, br, A, logits_q_ce=lq_ce, q_ce_targets=q_tgt)
                    loss, cz, cq, js = out.total_loss, out.ce_z, out.ce_q, out.js_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                opt.step()
                ep_tot += float(loss.item())
                ep_cz += float(cz.item())
                ep_cq += float(cq.item())
                ep_js += float(js.item())
                steps += 1

            denom = max(1, steps)
            last_stats = {
                "align_total": ep_tot / denom,
                "align_ce_z": ep_cz / denom,
                "align_ce_q": ep_cq / denom,
                "align_js": ep_js / denom,
            }
            if scheduler is not None:
                scheduler.step()
        return last_stats

    @torch.no_grad()
    def _evaluate_seen_tasks(self, stage_t: int) -> dict[str, Any]:
        """Stage 5: read-only evaluation across tasks 0..stage_t under immutable protocol masks."""
        self.model.eval()
        device = self.model.device
        active_proto = "clean_marked_test" if self.config.clean_eval_only else self.config.eval_protocol
        proto_task_accs: dict[str, dict[int, float]] = {
            "wave_compatible_raw": {},
            "clean_marked_test": {},
            "entity_pair_overlap_diagnostic": {},
        }
        proto_task_counts: dict[str, dict[int, int]] = {
            "wave_compatible_raw": {},
            "clean_marked_test": {},
            "entity_pair_overlap_diagnostic": {},
        }
        all_logits_z: list[torch.Tensor] = []
        all_logits_q: list[torch.Tensor] = []
        all_y_slots: list[torch.Tensor] = []
        all_active_masks: list[torch.Tensor] = []
        route_hits = 0
        oracle_hits = 0
        tot_active = 0

        A = self.model.build_incidence(device="cpu")

        for j in range(stage_t + 1):
            te_samples = self.stream.get_eval_test_split(j, eval_protocol="wave_compatible_raw")
            cls_hits_j: list[bool] = []
            rt_hits_j: list[bool] = []
            ora_hits_j: list[bool] = []
            for st in range(0, len(te_samples), int(self.config.eval_batch_size)):
                chunk = te_samples[st : st + int(self.config.eval_batch_size)]
                batch = self.model.extractor.collate(chunk, max_seq_len=self.config.max_seq_len, device=device)
                pred_out = self.model.predict_cil(batch)
                ora_out = self.model.oracle_predict(batch, batch["task_ids"])

                cls_ok = (pred_out["pred_classes"] == batch["labels"]).cpu()
                rt_ok = (pred_out["pred_routes"] == batch["task_ids"]).cpu()
                ora_ok = (ora_out["pred_classes"] == batch["labels"]).cpu()
                cls_hits_j.extend(bool(x) for x in cls_ok.tolist())
                rt_hits_j.extend(bool(x) for x in rt_ok.tolist())
                ora_hits_j.extend(bool(x) for x in ora_ok.tolist())

                mask_raw = [True] * len(chunk)
                mask_cm = [s.is_clean_test for s in chunk]
                mask_ep = [s.is_entity_pair_clean for s in chunk]
                act_m = mask_cm if active_proto == "clean_marked_test" else (mask_ep if active_proto == "entity_pair_overlap_diagnostic" else mask_raw)

                all_logits_z.append(pred_out["logits_z"].cpu())
                all_logits_q.append(pred_out["logits_q"].cpu())
                all_y_slots.append(self.model.classifier.class_ids_to_slots(batch["labels"]).cpu())
                all_active_masks.append(torch.tensor(act_m, dtype=torch.bool))

            for proto_name, mask_fn in (
                ("wave_compatible_raw", lambda s: True),
                ("clean_marked_test", lambda s: s.is_clean_test),
                ("entity_pair_overlap_diagnostic", lambda s: s.is_entity_pair_clean),
            ):
                idxs = [idx for idx, s in enumerate(te_samples) if mask_fn(s)]
                proto_task_counts[proto_name][j] = len(idxs)
                proto_task_accs[proto_name][j] = float(sum(cls_hits_j[i] for i in idxs) / max(1, len(idxs)))
                if proto_name == active_proto:
                    route_hits += sum(rt_hits_j[i] for i in idxs)
                    oracle_hits += sum(ora_hits_j[i] for i in idxs)
                    tot_active += len(idxs)

        task_accs = proto_task_accs[active_proto]
        task_counts = proto_task_counts[active_proto]
        self.metrics.record_stage(stage_t, task_accs, task_counts)

        act_mask_cat = torch.cat(all_active_masks, dim=0)
        cat_lz = torch.cat(all_logits_z, dim=0)[act_mask_cat]
        cat_lq = torch.cat(all_logits_q, dim=0)[act_mask_cat]
        cat_y = torch.cat(all_y_slots, dim=0)[act_mask_cat]
        cal = compute_classification_calibration(cat_lz, cat_y, n_bins=10)

        eval_js = 0.0
        if A.size(0) > 1 and cat_lz.size(0) > 0:
            dummy_r = torch.zeros(cat_lz.size(0), dtype=torch.long)
            js_calc = RoutingClassifierAlignmentLoss(
                alpha=0.0, beta=0.0, gamma=1.0, js_temperature=self.config.js_temperature
            )
            eval_js = float(js_calc(cat_lz, cat_lq, cat_y, dummy_r, A).js_loss.item())

        route_acc = float(route_hits / max(1, tot_active))
        oracle_acc = float(oracle_hits / max(1, tot_active))
        w_norms = self.model.classifier.all_weights().detach().cpu().norm(dim=-1)
        proto_macros = {
            p: float(sum(proto_task_accs[p].values()) / max(1, len(proto_task_accs[p])))
            for p in proto_task_accs
        }
        return {
            "active_eval_protocol": active_proto,
            "task_accs": task_accs,
            "task_counts": task_counts,
            "protocol_macros": proto_macros,
            "route_accuracy": route_acc,
            "oracle_route_accuracy": oracle_acc,
            "oracle_route_gap": float(oracle_acc - cal["accuracy"]),
            "eval_route_classifier_js": eval_js,
            "nll": cal["nll"],
            "ece": cal["ece"],
            "classifier_weight_norm_mean": float(w_norms.mean().item()) if w_norms.numel() > 0 else 0.0,
            "classifier_weight_norm_std": float(w_norms.std(unbiased=False).item()) if w_norms.numel() > 1 else 0.0,
        }

    def _save_atomic_checkpoint(self, completed_task_id: int) -> Path | None:
        if self.output_dir is None:
            return None
        ckpt_dir = self.output_dir / "checkpoints" / f"after_T{completed_task_id + 1}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / "state.pt"
        marker = ckpt_path.with_suffix(".sha256")
        payload = {
            "completed_task_id": int(completed_task_id),
            "config": self.config.to_dict(),
            "dataset_fingerprint": self.stream.dataset_fingerprint,
            "task_order_fingerprint": self.stream.task_order_fingerprint,
            "model_state": self.model.export_state(),
            "bank_state": self.bank.state_dict(),
            "metrics_state": self.metrics.state_dict(),
            "stage_records": self.stage_records,
            "rng_state": capture_rng_state(),
            "replay_rng_state": self.replay_rng.get_state(),
            "shuffle_rng_state": self.shuffle_rng.get_state(),
        }
        with NamedTemporaryFile(dir=ckpt_dir, prefix=".state-", delete=False) as h:
            tmp = Path(h.name)
        try:
            with tmp.open("wb") as h:
                torch.save(payload, h)
            digest = file_sha256(tmp)
            marker.unlink(missing_ok=True)
            tmp.replace(ckpt_path)
            tmp.write_text(digest + "\n", encoding="ascii")
            tmp.replace(marker)
        finally:
            tmp.unlink(missing_ok=True)
        if self.config.keep_last_checkpoint:
            import shutil

            for prev_tid in range(int(completed_task_id)):
                old_dir = self.output_dir / "checkpoints" / f"after_T{prev_tid + 1}"
                if old_dir.exists():
                    shutil.rmtree(old_dir, ignore_errors=True)
        return ckpt_path

    def _load_checkpoint(self, ckpt_path: Path) -> int:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if payload["dataset_fingerprint"] != self.stream.dataset_fingerprint:
            raise ValueError("Dataset fingerprint mismatch on JCLR resume.")
        if payload["task_order_fingerprint"] != self.stream.task_order_fingerprint:
            raise ValueError("Task-order fingerprint mismatch on JCLR resume.")
        self.model.restore_state(payload["model_state"])
        self.model.to(self.model.device)
        self.bank.projection_fingerprint = self.model.projection.fingerprint
        self.bank.load_state_dict(payload["bank_state"])
        self.metrics = JCLRMetricsTracker.from_state_dict(payload["metrics_state"])
        self.stage_records = list(payload["stage_records"])
        restore_rng_state(payload["rng_state"])
        self.replay_rng.set_state(payload["replay_rng_state"])
        self.shuffle_rng.set_state(payload["shuffle_rng_state"])
        return int(payload["completed_task_id"])

    def run(self, *, resume_from: str | Path | None = None) -> dict[str, Any]:
        start_task = 0
        if resume_from is not None:
            completed = self._load_checkpoint(Path(resume_from))
            start_task = completed + 1

        for tid in range(start_task, self.stream.num_tasks):
            self.stream.set_active_task(tid)
            class_ids = self.stream.task_class_ids(tid)
            train_samples = self.stream.get_train_split(tid)
            val_samples = self.stream.get_val_split(tid)

            # 1. Expand prompt pool & heads
            self.model.expand_for_task(task_id=tid, class_ids=class_ids)

            # 2. Supervised current-task prompt + current head warmup
            prompt_stats = self._fit_or_update_prompt(tid, train_samples)

            # 3. Deterministic paired extraction in eval(), T1 projection fit, and joint stats insertion
            pairs = self.model.extractor.extract_paired(
                train_samples,
                route_id=tid,
                prompt_pool=self.model.prompt_pool,
                max_seq_len=self.config.max_seq_len,
                batch_size=self.config.eval_batch_size,
                device=self.model.device,
            )
            self.last_extracted_pairs = pairs
            self._fit_t1_projection_if_needed(pairs)
            cur_a = self.model.projection.transform_q(pairs.q)
            cur_b = self.model.projection.transform_z(pairs.z)
            cur_y = pairs.y
            cur_routes = torch.full_like(cur_y, int(tid))

            psd_diag: list[dict[str, Any]] = []
            for cid in class_ids:
                m = cur_y == int(cid)
                st = self.estimator.fit_class(
                    class_id=int(cid),
                    route_id=int(tid),
                    a=cur_a[m],
                    b=cur_b[m],
                )
                self.bank.insert(st)
                psd_diag.append(
                    {
                        "class_id": int(cid),
                        "n": st.n_samples,
                        "shrinkage_used": st.shrinkage_used,
                        "psd_correction_norm": st.psd_correction_norm,
                        "cond_pre": st.cond_pre,
                        "cond_post": st.cond_post,
                    }
                )

            # 4. Align router & classifier on balanced real current + synthetic old pairs
            align_stats = self._align_heads(
                task_id=tid, cur_a=cur_a, cur_b=cur_b, cur_y=cur_y, cur_routes=cur_routes
            )

            # Post-align clean current-task validation diagnostic (reflects trained router & classifier)
            dev_cond = self._dev_conditional_diagnostic(tid, val_samples)

            # Explicit transient buffer release before evaluation & checkpoint (U17)
            del pairs, cur_a, cur_b, cur_y, cur_routes
            self.last_extracted_pairs = None

            # 5. Evaluate seen tasks strictly read-only
            eval_stats = self._evaluate_seen_tasks(tid)
            self.stage_records.append(
                {
                    "task_id": tid,
                    "prompt_stats": prompt_stats,
                    "psd_diag": psd_diag,
                    "dev_conditional": dev_cond,
                    "align_stats": align_stats,
                    "eval_stats": eval_stats,
                }
            )

            # 6. Atomic checkpoint commit at task boundary
            self._save_atomic_checkpoint(tid)

        out = {
            "variant": self.config.variant,
            "seed_manifest": self.seed_manifest,
            "metrics_summary": self.metrics.summary(),
            "memory_bytes": self.bank.byte_accounting(),
            "stages": self.stage_records,
            "transient_buffers_cleared": self.last_extracted_pairs is None,
        }
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir / "metrics.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return out
