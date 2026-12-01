"""Continual Training & Evaluation Orchestrator (Phases A-G) for DynaTree-CRE."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from src.data.protocol_v1_loader import ProtocolV1Sample, ProtocolV1Task, collate_samples_for_bert
from src.dynatree_cre.benchmark import TaskStreamBundle
from src.dynatree_cre.checkpoint import (
    load_dynatree_checkpoint,
    save_dynatree_checkpoint,
    write_json,
)
from src.dynatree_cre.config import DynaTreeConfig
from src.dynatree_cre.diagnostic import compute_m7_routing_decomposition
from src.dynatree_cre.losses import compute_candidate_margin_loss, compute_residual_regularization_loss
from src.dynatree_cre.prototype_bank import aggregate_support_prototype
from src.dynatree_cre.query_adapter import supervised_contrastive_loss
from src.dynatree_cre.transfer.assignment_policy import build_assignment_policy
from src.dynatree_cre.metrics import (
    PerformanceMatrix,
    compute_accuracy,
    compute_confusion_diagnostics,
    compute_continual_summary_metrics,
    compute_macro_f1,
    compute_routing_diagnostics,
)
from src.dynatree_cre.model import DynaTreeCREModel


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available() and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)


class DynaTreeContinualTrainer:
    """Executes Phases A-G per continual task with strict invariant enforcement and resume."""

    def __init__(
        self,
        model: DynaTreeCREModel,
        config: DynaTreeConfig,
        stream: TaskStreamBundle,
        output_dir: str | Path | None = None,
        run_id: str = "run_001",
        git_info: dict[str, Any] | None = None,
        *,
        collect_prompt_gradients: bool = False,
    ) -> None:
        self.model = model
        self.config = config
        self.stream = stream
        self.output_dir = Path(output_dir or config.experiment.output_dir)
        self.run_id = run_id
        self.git_info = git_info or {}
        self.collect_prompt_gradients = collect_prompt_gradients

        num_tasks = len(stream.tasks)
        self.cosine_matrix = PerformanceMatrix(
            num_tasks=num_tasks,
            metric="accuracy",
            dataset=config.experiment.dataset,
            seed=config.experiment.seed,
        )
        self.ncm_matrix = PerformanceMatrix(
            num_tasks=num_tasks,
            metric="ncm_accuracy",
            dataset=config.experiment.dataset,
            seed=config.experiment.seed,
        )
        self.stage_records: list[dict[str, Any]] = []
        self._last_rel_tensors: dict[int, torch.Tensor] = {}
        self._last_adapter_stats: dict[str, float] = {"adapter_loss": 0.0, "representation_drift_l2": 0.0}
        self._seen_train_sample_ids: set[str] = set()

    def _collate_with_rel_ids(
        self, samples: list[ProtocolV1Sample]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        batch = collate_samples_for_bert(
            samples,
            tokenizer=self.model.query_encoder.tokenizer,
            device=self.model.device,
            max_seq_length=self.config.prototype.max_seq_length,
        )
        rel_ids = torch.tensor([s.relation_id for s in samples], dtype=torch.long, device=self.model.device)
        return batch, rel_ids

    def _phase_a_validate_task(self, task: ProtocolV1Task) -> None:
        if len(set(task.relations)) != len(task.relations):
            raise ValueError(f"Duplicate relations in task {task.task_id}.")
        for r_id in task.relations:
            if r_id in self.model.prototype_bank.prototypes:
                raise ValueError(f"Future/overlap violation: relation {r_id} already observed.")

    @torch.no_grad()
    def _encode_relation_descriptions(self, task: ProtocolV1Task) -> dict[int, torch.Tensor]:
        """Encode relation names inside entity-marker template via frozen BERT."""
        desc_samples: list[ProtocolV1Sample] = []
        for idx, (rel_id, rel_name) in enumerate(zip(task.relations, task.relation_names)):
            clean_name = str(rel_name).replace("_", " ").replace(":", " ")
            marked_text = f"[E1] subject entity [/E1] has relation {clean_name} with [E2] object entity [/E2]"
            words = marked_text.split()
            desc_samples.append(
                ProtocolV1Sample(
                    relation_id=int(rel_id),
                    relation_name=str(rel_name),
                    class_idx=int(task.class_indices[idx]) if idx < len(task.class_indices) else idx,
                    task_id=int(task.task_id),
                    words=words,
                    marked_text=marked_text,
                    head_text="subject entity",
                    tail_text="object entity",
                    head_indices=[1, 2],
                    tail_indices=[len(words) - 3, len(words) - 2],
                )
            )
        batch, rel_ids = self._collate_with_rel_ids(desc_samples)
        q_desc = self.model.encode_stationary_queries(
            batch["input_ids"], batch["attention_mask"], batch["e1_indices"], batch["e2_indices"]
        )
        return {int(r): q_desc[i : i + 1].cpu() for i, r in enumerate(rel_ids.tolist())}

    @torch.no_grad()
    def _extract_seen_relation_token_embeddings(self, task: ProtocolV1Task) -> dict[int, torch.Tensor]:
        """Extract frozen BERT input token embeddings [K, d] strictly for seen current-task names."""
        tokenizer = self.model.query_encoder.tokenizer
        word_emb = self.model.query_encoder.encoder.get_input_embeddings().weight.detach().cpu()
        unk_id = int(getattr(tokenizer, "unk_token_id", None) or 0)
        by_rel: dict[int, torch.Tensor] = {}
        for rel_id, rel_name in zip(task.relations, task.relation_names):
            clean = str(rel_name).replace("_", " ").replace(":", " ").strip()
            tok_ids = tokenizer.encode(clean, add_special_tokens=False) if clean else []
            if not tok_ids:
                tok_ids = [unk_id]
            by_rel[int(rel_id)] = word_emb[torch.tensor(tok_ids, dtype=torch.long)]
        return by_rel

    @torch.no_grad()
    def _phase_b_build_prototypes(self, task: ProtocolV1Task) -> dict[int, Any]:
        samples = list(task.train_samples)
        by_rel_q: dict[int, list[torch.Tensor]] = {r: [] for r in task.relations}
        rel_names = {r: name for r, name in zip(task.relations, task.relation_names)}

        bs = self.config.training.eval_batch_size
        for i in range(0, len(samples), bs):
            chunk = samples[i : i + bs]
            batch, rel_ids = self._collate_with_rel_ids(chunk)
            q = self.model.encode_stationary_queries(
                batch["input_ids"], batch["attention_mask"], batch["e1_indices"], batch["e2_indices"]
            )
            for row_idx, r_val in enumerate(rel_ids.tolist()):
                by_rel_q[int(r_val)].append(q[row_idx : row_idx + 1].cpu())

        rel_tensors = {r: torch.cat(chunks, dim=0) for r, chunks in by_rel_q.items()}
        self._last_rel_tensors = rel_tensors
        desc_tensors = (
            self._encode_relation_descriptions(task)
            if self.config.prototype.use_relation_description
            else None
        )
        desc_w = (
            float(self.config.prototype.description_weight)
            if self.config.prototype.use_relation_description
            else 0.0
        )
        if self.model.analytic_head is not None:
            self.model.analytic_head.update_task(
                rel_tensors, rel_to_desc_vec=desc_tensors, desc_weight=desc_w
            )
        return self.model.prototype_bank.register_task_prototypes(
            relation_queries=rel_tensors,
            task_id=task.task_id,
            relation_names=rel_names,
            relation_descriptions=desc_tensors,
            description_weight=desc_w,
        )

    def _train_query_adapter_phase(self, task: ProtocolV1Task) -> dict[str, float]:
        """Train ResidualQueryAdapter strictly on current-task queries (+ raw prototype anchors if enabled)."""
        adapter = self.model.query_adapter
        if adapter is None:
            return {"adapter_loss": 0.0, "representation_drift_l2": 0.0}

        mode = self.config.prototype.query_adapter_mode
        if mode == "t1_frozen" and int(task.task_id) > 0:
            for p in adapter.parameters():
                p.requires_grad = False
            adapter.eval()
            return {"adapter_loss": 0.0, "representation_drift_l2": 0.0}

        device = self.model.device
        for p in adapter.parameters():
            p.requires_grad = True
        adapter.train()

        cur_rels = sorted(int(r) for r in task.relations)
        old_rels = sorted(r for r in self.model.prototype_bank.prototypes if r not in set(cur_rels))
        all_rels = old_rels + cur_rels
        rel_to_slot = {r: idx for idx, r in enumerate(all_rels)}

        cur_raw_np = np.stack(
            [self.model.prototype_bank.prototypes[r].raw_prototype_vector for r in cur_rels], axis=0
        )
        cur_raw_t = torch.from_numpy(cur_raw_np).to(device=device, dtype=torch.float32)

        old_raw_t: torch.Tensor | None = None
        old_target: torch.Tensor | None = None
        if old_rels:
            old_raw_np = np.stack(
                [self.model.prototype_bank.prototypes[r].raw_prototype_vector for r in old_rels], axis=0
            )
            old_raw_t = torch.from_numpy(old_raw_np).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                old_target = adapter(old_raw_t).detach()

        xs: list[torch.Tensor] = []
        ys: list[int] = []
        for r in cur_rels:
            qt = self._last_rel_tensors[r]
            xs.append(qt)
            ys.extend([rel_to_slot[r]] * int(qt.size(0)))
        x_all = torch.cat(xs, dim=0).to(device=device, dtype=torch.float32)
        y_all = torch.tensor(ys, dtype=torch.long, device=device)

        epochs = max(1, int(self.config.prototype.query_adapter_epochs))
        bs = max(1, int(self.config.training.batch_size))
        tau = max(float(self.config.prototype.query_adapter_temperature), 1e-3)
        drift_w = float(self.config.prototype.query_adapter_drift_weight)
        opt = torch.optim.AdamW(
            adapter.parameters(), lr=float(self.config.prototype.query_adapter_lr), weight_decay=1e-4
        )

        last_loss = 0.0
        n_samples = int(x_all.size(0))
        for _ in range(epochs):
            perm = torch.randperm(n_samples, device=device)
            ep_loss = 0.0
            steps = 0
            for st in range(0, n_samples, bs):
                idx = perm[st : st + bs]
                xb = x_all[idx]
                yb = y_all[idx]
                opt.zero_grad()

                ub = adapter(xb)
                proto_in = torch.cat([old_raw_t, cur_raw_t], dim=0) if old_raw_t is not None else cur_raw_t
                all_p = adapter(proto_in)
                proto_logits = torch.mm(ub, all_p.t()) / tau
                l_ce = F.cross_entropy(proto_logits, yb)
                l_sup = supervised_contrastive_loss(ub, yb, temperature=tau)
                loss = l_ce + 0.5 * l_sup
                if old_target is not None:
                    old_now = all_p[: len(old_rels)]
                    l_drift = ((old_now - old_target) ** 2).sum(dim=-1).mean()
                    loss = loss + drift_w * l_drift
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                steps += 1
            last_loss = ep_loss / max(1, steps)

        adapter.eval()
        drift_l2 = 0.0
        if old_raw_t is not None and old_target is not None:
            with torch.no_grad():
                old_after = adapter(old_raw_t)
                drift_l2 = float((old_after - old_target).norm(p=2, dim=-1).mean().item())
        if mode == "t1_frozen":
            for p in adapter.parameters():
                p.requires_grad = False
        return {"adapter_loss": float(last_loss), "representation_drift_l2": drift_l2}

    @torch.no_grad()
    def _compute_prompted_class_means(
        self, task: ProtocolV1Task, use_effective_leaf_prompt: bool = False
    ) -> dict[int, torch.Tensor]:
        """Compute prompted representations per relation strictly from current-task train samples."""
        by_rel: dict[int, list[torch.Tensor]] = {r: [] for r in task.relations}
        for s in task.train_samples:
            by_rel.setdefault(s.relation_id, [])

        bs = self.config.training.eval_batch_size
        for rel_id in sorted(task.relations):
            rel_samples = [s for s in task.train_samples if s.relation_id == rel_id]
            for i in range(0, len(rel_samples), bs):
                chunk = rel_samples[i : i + bs]
                batch, rel_tensor = self._collate_with_rel_ids(chunk)
                if use_effective_leaf_prompt:
                    eff_p = self.model.prompt_bank.get_effective_prompt(rel_id, self.model.tree)
                    prompt_embeds = eff_p.unsqueeze(0).expand(len(chunk), -1, -1)
                    z = self.model.query_encoder.forward_prompted(
                        batch["input_ids"],
                        batch["attention_mask"],
                        batch["e1_indices"],
                        batch["e2_indices"],
                        prompt_embeds=prompt_embeds,
                    )
                else:
                    out = self.model.forward_batch(
                        batch["input_ids"],
                        batch["attention_mask"],
                        batch["e1_indices"],
                        batch["e2_indices"],
                        gold_relation_ids=None,
                    )
                    z = out["representations"]
                by_rel[rel_id].append(z.detach())

        return {r: torch.cat(chunks, dim=0) for r, chunks in by_rel.items()}

    def _phase_d_prepare_model(self, task: ProtocolV1Task) -> None:
        if self.model.is_prototype_only:
            return
        word_emb = self.model.query_encoder.encoder.get_input_embeddings().weight
        rel_tok_embs = (
            self._extract_seen_relation_token_embeddings(task)
            if self.config.prompt.init_strategy == "semantic_desc"
            else None
        )
        self.model.prompt_bank.synchronize_with_tree(
            self.model.tree,
            task_id=task.task_id,
            word_embedding_weight=word_emb,
            relation_token_embeddings=rel_tok_embs,
        )
        self.model.prompt_bank.apply_freeze_policy(task_id=task.task_id)

        init_vecs: torch.Tensor | None = None
        if self.config.classifier.init_from_prompted_prototype:
            rel_feats = self._compute_prompted_class_means(task, use_effective_leaf_prompt=True)
            ordered = sorted(task.relations)
            eff_ncm_agg = (
                self.config.prototype.aggregation
                if self.config.classifier.ncm_aggregation == "inherit"
                else self.config.classifier.ncm_aggregation
            )
            if eff_ncm_agg == "weighted_support":
                init_vecs = torch.stack(
                    [
                        aggregate_support_prototype(
                            rel_feats[r],
                            aggregation="weighted_support",
                            support_weight_tau=float(self.config.prototype.support_weight_tau),
                        )
                        for r in ordered
                    ],
                    dim=0,
                )
            else:
                init_vecs = torch.stack(
                    [F.normalize(rel_feats[r].mean(dim=0), p=2, dim=-1, eps=1e-12) for r in ordered],
                    dim=0,
                )
        self.model.classifier.expand_for_task(sorted(task.relations), init_vectors=init_vecs)

    def _train_step_candidate_rerank(
        self,
        batch: dict[str, torch.Tensor],
        rel_ids: torch.Tensor,
        *,
        current_task_id: int = 0,
        margin_stats_out: list[dict[str, float | int]] | None = None,
    ) -> tuple[torch.Tensor, list[list[int]]]:
        """Candidate-aware training: global CE on P_{r_true} + candidate CE over {r_true} U hard negs."""
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        e1_idx = batch["e1_indices"]
        e2_idx = batch["e2_indices"]
        bsz = input_ids.size(0)
        device = input_ids.device

        # 1. Stationary retrieval to find hard negatives (zero gradient through retrieval)
        with torch.no_grad():
            raw_q = self.model.encode_stationary_queries(input_ids, attention_mask, e1_idx, e2_idx)
            ret_q = self.model.prototype_bank.transform_queries_for_retrieval(raw_q)
            ord_rels, _, leaf_ret, clus_ret, analytic_scores = self.model.get_retrieval_context(raw_q)
            raw_scores, _, _, _, _, _ = self.model.router.compute_retrieval_scores(
                queries=ret_q,
                tree=self.model.tree,
                leaf_protos_override=leaf_ret,
                cluster_protos_override=clus_ret,
                analytic_scores_override=analytic_scores,
            )
            k_ret = min(int(self.config.routing.top_k), len(ord_rels))
            _, ret_topk_pos = torch.topk(raw_scores, k=k_ret, dim=-1)
            ret_topk_rels = [[ord_rels[p] for p in row] for row in ret_topk_pos.cpu().tolist()]

            m_eff = min(int(self.config.routing.rerank_train_cand_k), len(ord_rels))
            ranked_all = torch.argsort(raw_scores, dim=-1, descending=True).cpu().tolist()
            train_cands: list[list[int]] = []
            for r_true, rank_row in zip(rel_ids.tolist(), ranked_all):
                cands = [int(r_true)]
                for pos in rank_row:
                    cand_r = int(ord_rels[pos])
                    if cand_r != int(r_true):
                        cands.append(cand_r)
                    if len(cands) >= m_eff:
                        break
                train_cands.append(cands)

        # 2. Positive candidate forward pass (always passes grad into new leaf prompt P_{r_true})
        pos_prompts = self.model.prompt_bank.compose_for_relation_ids(rel_ids, self.model.tree)
        z_pos = self.model.query_encoder.forward_prompted(
            input_ids, attention_mask, e1_idx, e2_idx, pos_prompts
        )
        targets = self.model.classifier.relation_ids_to_slots(rel_ids)
        loss_global = F.cross_entropy(self.model.classifier(z_pos), targets)

        if m_eff <= 1:
            return loss_global, ret_topk_rels

        # 3. Hard negative candidate forward passes for candidate-conditioned contrast
        neg_rels = torch.tensor([c[1:] for c in train_cands], dtype=torch.long, device=device)  # [B, M-1]
        n_neg = neg_rels.size(1)
        neg_prompts = self.model.prompt_bank.compose_for_relation_ids(neg_rels.reshape(-1), self.model.tree)
        z_neg = self.model.query_encoder.forward_prompted(
            input_ids.repeat_interleave(n_neg, dim=0),
            attention_mask.repeat_interleave(n_neg, dim=0),
            e1_idx.repeat_interleave(n_neg, dim=0),
            e2_idx.repeat_interleave(n_neg, dim=0),
            neg_prompts,
        ).view(bsz, n_neg, self.model.rep_dim)

        cand_z = torch.cat([z_pos.unsqueeze(1), z_neg], dim=1)  # [B, M, D]
        cand_z_norm = F.normalize(cand_z, p=2, dim=-1, eps=1e-12)
        cand_slots = torch.tensor(
            [[self.model.classifier.relation_to_slot[r] for r in row] for row in train_cands],
            dtype=torch.long,
            device=device,
        )
        all_w = F.normalize(self.model.classifier._all_weights(), p=2, dim=-1, eps=1e-12)
        cand_w = all_w[cand_slots]  # [B, M, D]
        cand_cos = (cand_z_norm * cand_w).sum(dim=-1)
        cand_logits = self.model.classifier.scale * cand_cos
        loss_cand = F.cross_entropy(cand_logits, torch.zeros(bsz, dtype=torch.long, device=device))
        total_loss = 0.5 * loss_global + 0.5 * loss_cand

        margin_w = float(self.config.loss.candidate_margin_weight)
        if margin_w > 0.0:
            rel_to_cluster = {
                rel: self.model.tree.nodes[lid].parent_id
                for rel, lid in self.model.tree.relation_to_node.items()
            }
            loss_margin, m_stats = compute_candidate_margin_loss(
                cand_cos,
                train_cands=train_cands,
                margin=float(self.config.loss.candidate_margin),
                strategy=self.config.loss.candidate_margin_strategy,
                current_task_id=current_task_id,
                relation_to_cluster=rel_to_cluster,
                relation_to_task=self.stream.relation_to_task,
                focal_gamma=float(self.config.loss.candidate_margin_focal_gamma),
                scale=float(self.model.classifier.scale),
            )
            total_loss = total_loss + margin_w * loss_margin
            if margin_stats_out is not None:
                margin_stats_out.append({"loss": float(loss_margin.item()), **m_stats})

        return total_loss, ret_topk_rels

    def _phase_e_train_task(self, task: ProtocolV1Task) -> dict[str, Any]:
        if self.model.is_prototype_only:
            return {
                "final_loss": 0.0,
                "trainable_param_count": 0,
                "train_target_in_topk_rate": 1.0,
                "train_new_leaf_selected_rate": 1.0,
                "train_zero_prompt_grad_steps": 0,
                "total_train_steps": 0,
            }

        param_groups = self.model.trainable_parameter_groups()
        trainable_tensors = [p for g in param_groups for p in g["params"]]
        trainable_param_count = int(sum(p.numel() for p in trainable_tensors))

        optimizer = torch.optim.AdamW(param_groups)
        samples = list(task.train_samples)
        bs = self.config.training.batch_size
        epochs = max(1, int(self.config.training.epochs_per_task))
        steps_per_epoch = max(1, (len(samples) + bs - 1) // bs)
        total_steps = epochs * steps_per_epoch
        warmup_steps = int(total_steps * float(self.config.training.warmup_ratio))
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        frozen_snapshot = self.model.snapshot_frozen_state()
        current_rel_set = set(task.relations)
        current_leaf_ids = [self.model.tree.relation_to_node[r] for r in task.relations]
        init_leaf_snaps = {
            lid: self.model.prompt_bank.leaf_prompts[lid].detach().clone().cpu()
            for lid in current_leaf_ids
            if lid in self.model.prompt_bank.leaf_prompts
        }

        total_samples_seen = 0
        target_in_topk_hits = 0
        new_leaf_selected_hits = 0
        zero_prompt_grad_steps = 0
        leaf_nonzero_grad_counts: dict[str, int] = {lid: 0 for lid in current_leaf_ids}
        total_exec_steps = 0
        last_loss = 0.0

        gradient_steps: dict[str, list[float]] = {}
        gradient_groups: dict[str, list[nn.Parameter]] = {}
        margin_step_stats: list[dict[str, float | int]] = []
        reg_step_stats: list[dict[str, float]] = []
        epoch_losses: list[float] = []
        l2_lam = float(self.config.loss.leaf_l2_lambda)
        decorr_lam = float(self.config.loss.leaf_decorr_lambda)
        decorr_target = self.config.loss.leaf_decorr_target
        if self.collect_prompt_gradients:
            bank = self.model.prompt_bank
            gradient_groups = {
                "root": [bank.root_prompt] if bank.root_prompt is not None else [],
                "cluster": list(bank.cluster_prompts.values()),
                "leaf": list(bank.leaf_prompts.values()),
            }
            gradient_steps = {name: [] for name in gradient_groups}

        self.model.prompt_bank.train()
        self.model.classifier.train()
        self.model.query_encoder.eval()

        for epoch in range(epochs):
            perm = list(range(len(samples)))
            random.shuffle(perm)
            epoch_loss = 0.0
            epoch_steps = 0

            strategy_override: str | None = None
            if self.config.routing.train_mode == "dense_soft":
                strategy_override = "dense_soft"
            elif (
                self.config.routing.train_mode == "warmup_target_assist"
                and epoch < int(self.config.routing.warmup_epochs)
            ):
                strategy_override = "oracle_route"

            for start in range(0, len(samples), bs):
                batch_samples = [samples[idx] for idx in perm[start : start + bs]]
                batch, rel_ids = self._collate_with_rel_ids(batch_samples)
                gold_arg = rel_ids if strategy_override == "oracle_route" else None

                optimizer.zero_grad()
                if self.config.routing.inference_mode == "candidate_rerank" and strategy_override is None:
                    loss, topk_lists = self._train_step_candidate_rerank(
                        batch,
                        rel_ids,
                        current_task_id=task.task_id,
                        margin_stats_out=margin_step_stats,
                    )
                    has_routing = True
                else:
                    out = self.model.forward_batch(
                        batch["input_ids"],
                        batch["attention_mask"],
                        batch["e1_indices"],
                        batch["e2_indices"],
                        strategy_override=strategy_override,
                        gold_relation_ids=gold_arg,
                    )
                    targets = self.model.classifier.relation_ids_to_slots(rel_ids)
                    loss = F.cross_entropy(out["logits"], targets)
                    has_routing = out["routing"] is not None
                    topk_lists = (
                        out["routing"].selected_relation_ids.detach().cpu().tolist() if has_routing else []
                    )
                if l2_lam > 0.0 or decorr_lam > 0.0:
                    reg_loss, reg_stats = compute_residual_regularization_loss(
                        self.model.prompt_bank,
                        self.model.tree,
                        current_relation_ids=list(task.relations),
                        l2_lambda=l2_lam,
                        decorr_lambda=decorr_lam,
                        decorr_target=decorr_target,
                    )
                    loss = loss + reg_loss
                    reg_step_stats.append(reg_stats)
                loss.backward()
                for name, group in gradient_groups.items():
                    norms = [p.grad.detach().norm() for p in group if p.requires_grad and p.grad is not None]
                    if norms:
                        gradient_steps[name].append(torch.stack(norms).norm().item())

                # Track routing recall and zero-grad prompt steps during training
                if has_routing:
                    for r_true, topk_r in zip(rel_ids.tolist(), topk_lists):
                        total_samples_seen += 1
                        if r_true in topk_r:
                            target_in_topk_hits += 1
                        if any(cand in current_rel_set for cand in topk_r):
                            new_leaf_selected_hits += 1

                    has_leaf_grad = False
                    for lid in current_leaf_ids:
                        grad_t = self.model.prompt_bank.leaf_prompts[lid].grad
                        if grad_t is not None and float(grad_t.abs().sum().item()) > 0.0:
                            has_leaf_grad = True
                            leaf_nonzero_grad_counts[lid] += 1
                    if not has_leaf_grad:
                        zero_prompt_grad_steps += 1

                nn.utils.clip_grad_norm_(trainable_tensors, float(self.config.training.gradient_clip_norm))
                optimizer.step()
                scheduler.step()

                epoch_loss += float(loss.item())
                epoch_steps += 1
                total_exec_steps += 1

            last_loss = epoch_loss / max(1, epoch_steps)
            epoch_losses.append(float(last_loss))

        # Verify frozen parameters (encoder, old prompts, old classifier weights) remained bit-identical
        self.model.assert_frozen_unchanged(frozen_snapshot)

        # Populate prompted NCM class prototypes after task training finishes
        self.model.eval()
        use_eff = self.config.routing.inference_mode == "candidate_rerank"
        ncm_feats = self._compute_prompted_class_means(task, use_effective_leaf_prompt=use_eff)
        eff_ncm_agg = (
            self.config.prototype.aggregation
            if self.config.classifier.ncm_aggregation == "inherit"
            else self.config.classifier.ncm_aggregation
        )
        rel_to_cluster = {
            rel: self.model.tree.nodes[lid].parent_id
            for rel, lid in self.model.tree.relation_to_node.items()
        }
        self.model.classifier.update_ncm_prototypes(
            ncm_feats,
            ncm_aggregation=eff_ncm_agg,
            support_weight_tau=float(self.config.prototype.support_weight_tau),
            shrinkage_alpha=float(self.config.classifier.ncm_shrinkage_alpha),
            shrinkage_target=self.config.classifier.ncm_shrinkage_target,
            relation_to_cluster=rel_to_cluster,
        )

        zero_grad_new_leaf_count = sum(1 for c in leaf_nonzero_grad_counts.values() if c == 0)
        init_norms = [float(t.norm().item()) for t in init_leaf_snaps.values()]
        post_norms = [
            float(self.model.prompt_bank.leaf_prompts[lid].detach().cpu().norm().item())
            for lid in init_leaf_snaps
        ]
        init_post_cos = []
        for lid, t0 in init_leaf_snaps.items():
            t1 = self.model.prompt_bank.leaf_prompts[lid].detach().cpu()
            if float(t0.norm().item()) > 1e-12 and float(t1.norm().item()) > 1e-12:
                init_post_cos.append(float(F.cosine_similarity(t0.reshape(-1), t1.reshape(-1), dim=0).item()))
        return {
            "final_loss": float(last_loss),
            "epoch_losses": epoch_losses,
            "leaf_init_stats": {
                "strategy": self.config.prompt.init_strategy,
                "eta": float(self.config.prompt.semantic_init_eta),
                "mean_init_norm": float(np.mean(init_norms)) if init_norms else 0.0,
                "mean_post_norm": float(np.mean(post_norms)) if post_norms else 0.0,
                "mean_init_to_post_cosine": float(np.mean(init_post_cos)) if init_post_cos else None,
            },
            "parent_mixture_stats": self.model.prompt_bank.parent_mixture_stats(self.model.tree),
            "trainable_param_count": trainable_param_count,
            "train_target_in_topk_rate": (
                float(target_in_topk_hits / total_samples_seen) if total_samples_seen > 0 else 0.0
            ),
            "train_new_leaf_selected_rate": (
                float(new_leaf_selected_hits / total_samples_seen) if total_samples_seen > 0 else 0.0
            ),
            "train_zero_prompt_grad_steps": int(zero_prompt_grad_steps),
            "train_zero_grad_new_leaf_count": int(zero_grad_new_leaf_count),
            "total_train_steps": int(total_exec_steps),
            **({"candidate_margin": {
                "weight": float(self.config.loss.candidate_margin_weight),
                "margin": float(self.config.loss.candidate_margin),
                "strategy": self.config.loss.candidate_margin_strategy,
                "steps": len(margin_step_stats),
                "mean_loss": float(np.mean([s["loss"] for s in margin_step_stats])),
                "mean_hardest_margin": float(np.mean([s["mean_hardest_margin"] for s in margin_step_stats])),
                "mean_violation_rate": float(np.mean([s["violation_rate"] for s in margin_step_stats])),
                "mean_active_pairs": float(np.mean([s["active_pairs"] for s in margin_step_stats])),
            }} if margin_step_stats else {}),
            **({"residual_reg": {
                "leaf_l2_lambda": l2_lam,
                "leaf_decorr_lambda": decorr_lam,
                "leaf_decorr_target": decorr_target,
                "leaf_prompt_dropout": float(self.config.prompt.leaf_prompt_dropout),
                "mean_l2_loss": float(np.mean([s["l2_loss"] for s in reg_step_stats])),
                "mean_decorr_loss": float(np.mean([s["decorr_loss"] for s in reg_step_stats])),
                "mean_total_reg_loss": float(np.mean([s["total_reg_loss"] for s in reg_step_stats])),
            }} if reg_step_stats else {}),
            **({"prompt_gradient_norms": {
                name: {
                    "steps_with_gradient": len(norms),
                    "mean_preclip_l2": float(np.mean(norms)) if norms else None,
                    "max_preclip_l2": max(norms) if norms else None,
                } for name, norms in gradient_steps.items()
            }} if gradient_groups else {}),
        }

    @torch.no_grad()
    def _evaluate_single_task(
        self,
        eval_task: ProtocolV1Task,
        strategy_override: str | None = None,
        *,
        use_current_support: bool = False,
    ) -> dict[str, Any]:
        self.model.eval()
        samples = list(eval_task.train_samples if use_current_support else eval_task.test_samples)
        bs = self.config.training.eval_batch_size

        true_rels: list[int] = []
        pred_cos_rels: list[int] = []
        pred_ncm_rels: list[int] = []
        topk_selected_all: list[list[int]] = []
        ranked_top10_all: list[list[int]] = []
        top1_probs_all: list[float] = []
        entropies: list[float] = []

        t0 = time.perf_counter()
        for i in range(0, len(samples), bs):
            chunk = samples[i : i + bs]
            batch, rel_ids = self._collate_with_rel_ids(chunk)
            gold_arg = rel_ids if strategy_override == "oracle_route" else None
            out = self.model.forward_batch(
                batch["input_ids"],
                batch["attention_mask"],
                batch["e1_indices"],
                batch["e2_indices"],
                strategy_override=strategy_override,
                gold_relation_ids=gold_arg,
            )
            ordered = out["ordered_relation_ids"]
            cos_slots = torch.argmax(out["logits"], dim=-1).cpu().tolist()
            pred_cos_rels.extend(ordered[s] for s in cos_slots)

            if out["ncm_logits"] is not None:
                ncm_slots = torch.argmax(out["ncm_logits"], dim=-1).cpu().tolist()
                pred_ncm_rels.extend(ordered[s] for s in ncm_slots)
            else:
                pred_ncm_rels.extend(ordered[s] for s in cos_slots)

            true_rels.extend(rel_ids.cpu().tolist())
            if out["routing"] is not None:
                routing = out["routing"]
                topk_selected_all.extend(routing.selected_relation_ids.cpu().tolist())
                entropies.extend(routing.routing_entropy.cpu().tolist())
                k_rank = min(10, routing.relation_probabilities.size(1))
                r_probs, r_pos = torch.topk(routing.relation_probabilities, k=k_rank, dim=-1)
                ord_ids = routing.ordered_relation_ids
                for row_pos, row_p in zip(r_pos.cpu().tolist(), r_probs.cpu().tolist()):
                    ranked_top10_all.append([ord_ids[idx] for idx in row_pos])
                    top1_probs_all.append(float(row_p[0]))

        elapsed = time.perf_counter() - t0
        return {
            "true_rels": true_rels,
            "pred_cos_rels": pred_cos_rels,
            "pred_ncm_rels": pred_ncm_rels,
            "topk_selected": topk_selected_all,
            "ranked_top10": ranked_top10_all,
            "top1_probs": top1_probs_all,
            "entropies": entropies,
            "cosine_acc": compute_accuracy(true_rels, pred_cos_rels),
            "cosine_macro_f1": compute_macro_f1(true_rels, pred_cos_rels),
            "ncm_acc": compute_accuracy(true_rels, pred_ncm_rels),
            "ncm_macro_f1": compute_macro_f1(true_rels, pred_ncm_rels),
            "eval_time_sec": float(elapsed),
            "num_samples": len(true_rels),
        }

    def _phase_f_evaluate_seen(self, current_task_id: int) -> dict[str, Any]:
        per_task_results: dict[int, dict[str, Any]] = {}
        all_true: list[int] = []
        all_cos_pred: list[int] = []
        all_ncm_pred: list[int] = []
        all_topk: list[list[int]] = []
        all_ranked_top10: list[list[int]] = []
        all_top1_probs: list[float] = []
        all_entropies: list[float] = []
        total_eval_time = 0.0

        for j in range(current_task_id + 1):
            eval_res = self._evaluate_single_task(self.stream.tasks[j])
            per_task_results[j] = eval_res
            self.cosine_matrix.set_score(current_task_id, j, eval_res["cosine_acc"])
            self.ncm_matrix.set_score(current_task_id, j, eval_res["ncm_acc"])

            all_true.extend(eval_res["true_rels"])
            all_cos_pred.extend(eval_res["pred_cos_rels"])
            all_ncm_pred.extend(eval_res["pred_ncm_rels"])
            all_topk.extend(eval_res["topk_selected"])
            all_ranked_top10.extend(eval_res["ranked_top10"])
            all_top1_probs.extend(eval_res["top1_probs"])
            all_entropies.extend(eval_res["entropies"])
            total_eval_time += eval_res["eval_time_sec"]

        # Optional oracle routing diagnostic on seen tasks (strictly separated)
        oracle_acc: float | None = None
        if not self.model.is_prototype_only:
            oracle_true: list[int] = []
            oracle_pred: list[int] = []
            for j in range(current_task_id + 1):
                ores = self._evaluate_single_task(
                    self.stream.tasks[j], strategy_override="oracle_route"
                )
                oracle_true.extend(ores["true_rels"])
                oracle_pred.extend(ores["pred_cos_rels"])
            oracle_acc = compute_accuracy(oracle_true, oracle_pred)

        cos_whole = compute_accuracy(all_true, all_cos_pred)
        ncm_whole = compute_accuracy(all_true, all_ncm_pred)

        routing_diag = (
            compute_routing_diagnostics(
                true_relation_ids=all_true,
                selected_topk_relation_ids=all_topk,
                routing_entropies=all_entropies,
                tree=self.model.tree,
                relation_to_task=self.stream.relation_to_task,
                oracle_acc=oracle_acc,
                routed_acc=cos_whole,
            )
            if all_topk
            else {}
        )
        current_rels = set(self.stream.tasks[current_task_id].relations)
        retrieval_ovn: dict[str, Any] = {}
        if all_true:
            ret_preds = (
                [r[0] for r in all_ranked_top10]
                if all_ranked_top10
                else list(all_ncm_pred)
            )
            ret_top5 = (
                [r[:5] for r in all_ranked_top10]
                if all_ranked_top10
                else [[p] for p in all_ncm_pred]
            )
            old_idx = [i for i, rt in enumerate(all_true) if rt not in current_rels]
            new_idx = [i for i, rt in enumerate(all_true) if rt in current_rels]
            retrieval_ovn = {
                "retrieval_all_top1_acc": float(sum(1 for rt, rp in zip(all_true, ret_preds) if rt == rp) / len(all_true)),
                "retrieval_old_top1_acc": (
                    float(sum(1 for i in old_idx if all_true[i] == ret_preds[i]) / len(old_idx))
                    if old_idx
                    else None
                ),
                "retrieval_new_top1_acc": (
                    float(sum(1 for i in new_idx if all_true[i] == ret_preds[i]) / len(new_idx))
                    if new_idx
                    else None
                ),
                "retrieval_all_recall_at_5": float(sum(1 for rt, t5 in zip(all_true, ret_top5) if rt in t5) / len(all_true)),
                "retrieval_old_recall_at_5": (
                    float(sum(1 for i in old_idx if all_true[i] in ret_top5[i]) / len(old_idx))
                    if old_idx
                    else None
                ),
                "retrieval_new_recall_at_5": (
                    float(sum(1 for i in new_idx if all_true[i] in ret_top5[i]) / len(new_idx))
                    if new_idx
                    else None
                ),
                "representation_drift_l2": float(self._last_adapter_stats.get("representation_drift_l2", 0.0)),
                "adapter_loss": float(self._last_adapter_stats.get("adapter_loss", 0.0)),
            }

        confusion_cos = compute_confusion_diagnostics(
            true_relation_ids=all_true,
            pred_relation_ids=all_cos_pred,
            current_task_relation_ids=current_rels,
            tree=self.model.tree,
            relation_to_task=self.stream.relation_to_task,
        )
        confusion_ncm = compute_confusion_diagnostics(
            true_relation_ids=all_true,
            pred_relation_ids=all_ncm_pred,
            current_task_relation_ids=current_rels,
            tree=self.model.tree,
            relation_to_task=self.stream.relation_to_task,
        )

        m7_1_decomp: dict[str, Any] = {}
        if all_ranked_top10:
            diag_records = []
            for r_true, p_ncm, p_cos, r_top10, t1_p, ent in zip(
                all_true, all_ncm_pred, all_cos_pred, all_ranked_top10, all_top1_probs, all_entropies
            ):
                top1_r = r_top10[0]
                true_cid = self.model.tree.nodes[self.model.tree.relation_to_node[r_true]].parent_id
                pred_cid = self.model.tree.nodes[self.model.tree.relation_to_node[top1_r]].parent_id
                diag_records.append({
                    "true_rel": r_true,
                    "pred_ncm": p_ncm,
                    "pred_cos": p_cos,
                    "ranked_rel_ids": r_top10,
                    "top1_prob": t1_p,
                    "routing_top1_correct": top1_r == r_true,
                    "cluster_top1_correct": true_cid == pred_cid,
                    "entropy": ent,
                })
            m7_1_decomp = compute_m7_routing_decomposition(
                diag_records, self.model.tree, self.stream.relation_to_task, ks=(1, 3, 5, 10)
            )

        rerank_diag: dict[str, Any] = {}
        if self.config.routing.inference_mode == "candidate_rerank" and all_topk:
            n_tot = len(all_true)
            hits_k = [(rt in tk) for rt, tk in zip(all_true, all_topk)]
            n_hit = sum(1 for h in hits_k if h)
            ncm_hit_ok = sum(
                1 for rt, pn, h in zip(all_true, all_ncm_pred, hits_k) if h and pn == rt
            )
            cos_hit_ok = sum(
                1 for rt, pc, h in zip(all_true, all_cos_pred, hits_k) if h and pc == rt
            )
            rerank_diag = {
                "top_k": int(self.config.routing.top_k),
                "fusion_mode": self.config.routing.rerank_fusion_mode,
                "fusion_lambda": float(self.config.routing.rerank_fusion_lambda),
                "candidate_recall_at_k": float(n_hit / n_tot) if n_tot else 0.0,
                "conditional_rerank_ncm_acc": float(ncm_hit_ok / n_hit) if n_hit else 0.0,
                "conditional_rerank_cos_acc": float(cos_hit_ok / n_hit) if n_hit else 0.0,
                "candidate_hits": int(n_hit),
                "num_samples": int(n_tot),
            }

        return {
            "cosine_whole_accuracy": cos_whole,
            "cosine_whole_macro_f1": compute_macro_f1(all_true, all_cos_pred),
            "ncm_whole_accuracy": ncm_whole,
            "ncm_whole_macro_f1": compute_macro_f1(all_true, all_ncm_pred),
            "oracle_cosine_whole_accuracy": oracle_acc,
            "per_task": {
                str(j): {
                    "cosine_acc": r["cosine_acc"],
                    "ncm_acc": r["ncm_acc"],
                    "num_samples": r["num_samples"],
                }
                for j, r in per_task_results.items()
            },
            "routing_diagnostics": routing_diag,
            "retrieval_old_vs_new": retrieval_ovn,
            "rerank_diagnostics": rerank_diag,
            "m7_1_decomposition": m7_1_decomp,
            "confusion_cosine": confusion_cos,
            "confusion_ncm": confusion_ncm,
            "eval_time_sec": float(total_eval_time),
            "inference_latency_ms_per_sample": (
                float(1000.0 * total_eval_time / len(all_true)) if all_true else 0.0
            ),
        }

    def run(self, resume_from: str | Path | None = None) -> dict[str, Any]:
        """Run full continual task stream (with optional clean checkpoint resume)."""
        set_deterministic_seed(self.config.experiment.seed)
        self.model.query_encoder.reset_forward_counters()
        if torch.cuda.is_available() and self.model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.model.device)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config.save_yaml(self.output_dir / "resolved_config.yaml")

        start_task = 0
        previous_peak_memory = 0
        if resume_from is not None:
            payload = load_dynatree_checkpoint(
                ckpt_path=Path(resume_from),
                config=self.config,
                model=self.model,
                dataset_fingerprint=self.stream.dataset_fingerprint,
                task_order_fingerprint=self.stream.task_order_fingerprint,
            )
            start_task = int(payload["completed_task_id"]) + 1
            if self.collect_prompt_gradients:
                self.run_id = payload["run_id"]
            m_state = payload.get("matrices_state", {})
            if "cosine" in m_state:
                self.cosine_matrix = PerformanceMatrix.from_dict(m_state["cosine"])
            if "ncm" in m_state:
                self.ncm_matrix = PerformanceMatrix.from_dict(m_state["ncm"])
            self.stage_records = list(payload.get("stage_records", []))
            if self.stage_records:
                self.stage_records[-1]["checkpoint_bytes"] = Path(resume_from).stat().st_size
                if self.collect_prompt_gradients:
                    counters = self.stage_records[-1]["trace_resource_counters"]
                    self.model.query_encoder.stationary_forward_samples = counters["stationary_forward_samples"]
                    self.model.query_encoder.prompted_forward_samples = counters["prompted_forward_samples"]
                    previous_peak_memory = counters["peak_allocated_bytes"]

        prev_cluster_protos: dict[str, np.ndarray] = {}
        if self.model.tree.initialized:
            prev_cluster_protos = {
                cid: self.model.tree.nodes[cid].prototype.copy()
                for cid in self.model.tree.cluster_ids()
                if self.model.tree.nodes[cid].prototype is not None
            }

        for task_id in range(start_task, len(self.stream.tasks)):
            task = self.stream.tasks[task_id]
            t_start = time.perf_counter()

            # Phase A: Validate current task
            self._phase_a_validate_task(task)

            # Phase B: Build new relation prototypes
            new_protos = self._phase_b_build_prototypes(task)
            self._last_adapter_stats = self._train_query_adapter_phase(task)
            if self.collect_prompt_gradients:
                self._last_rel_tensors.clear()

            # Phase C: Update Dynamic Semantic Prompt Tree (via Semantic or M8 Transfer Policy)
            transfer_summary_dict: dict[str, Any] | None = None
            if (
                self.config.transfer.enabled
                and self.config.transfer.assignment_policy != "semantic"
            ):
                policy = build_assignment_policy(self.config)
                probe_dir = (
                    self.output_dir / "tree_assignments" / f"task_{task_id + 1:02d}_probe"
                    if task_id > 0 and self.config.transfer.assignment_policy == "direct_transfer"
                    else None
                )
                topo_event, assign_summary = policy.apply_task(
                    model=self.model,
                    task=task,
                    new_prototypes=new_protos,
                    probe_output_dir=probe_dir,
                )
                transfer_summary_dict = {
                    "task_id": assign_summary.task_id,
                    "policy_name": assign_summary.policy_name,
                    "metrics": assign_summary.metrics,
                    "decisions": assign_summary.decisions,
                }
                write_json(
                    self.output_dir / "tree_assignments" / f"task_{task_id + 1:02d}.json",
                    transfer_summary_dict,
                )
            else:
                topo_event = self.model.tree.insert_task_relations(
                    new_protos, task_id=task.task_id, config=self.config.tree
                )
            tree_metrics = self.model.tree.compute_metrics(prev_cluster_protos or None)
            prev_cluster_protos = {
                cid: self.model.tree.nodes[cid].prototype.copy()
                for cid in self.model.tree.cluster_ids()
                if self.model.tree.nodes[cid].prototype is not None
            }

            # Phase D: Prepare prompts & classifier
            self._phase_d_prepare_model(task)

            # Phase E: Train current task
            train_stats = self._phase_e_train_task(task)
            train_time = time.perf_counter() - t_start

            if self.collect_prompt_gradients:
                support_eval = self._evaluate_single_task(task, use_current_support=True)
                train_stats["postfit_current_support_accuracy"] = support_eval["ncm_acc"]

            # Phase F: Evaluate all seen tasks
            eval_stats = self._phase_f_evaluate_seen(task_id)

            # Phase G: Save tree snapshot, checkpoint, and stage record
            write_json(
                self.output_dir / "trees" / f"task_{task_id + 1:02d}.json",
                self.model.tree.to_dict(),
            )
            stage_rec = {
                "task_id": task_id,
                "relations": task.relations,
                "relation_names": task.relation_names,
                "topology_event": topo_event,
                "tree_metrics": tree_metrics,
                "train_stats": train_stats,
                "train_time_sec": float(train_time),
                "eval_stats": eval_stats,
                "memory_bytes": self.model.memory_breakdown_bytes(),
            }
            if self.collect_prompt_gradients:
                peak = torch.cuda.max_memory_allocated(self.model.device) if self.model.device.type == "cuda" else 0
                stage_rec["trace_resource_counters"] = {
                    "stationary_forward_samples": int(self.model.query_encoder.stationary_forward_samples),
                    "prompted_forward_samples": int(self.model.query_encoder.prompted_forward_samples),
                    "peak_allocated_bytes": max(previous_peak_memory, peak),
                }
            if transfer_summary_dict is not None:
                stage_rec["transfer_summary"] = transfer_summary_dict
            self.stage_records.append(stage_rec)

            ckpt_path = save_dynatree_checkpoint(
                output_dir=self.output_dir,
                completed_task_id=task_id,
                config=self.config,
                model=self.model,
                dataset_fingerprint=self.stream.dataset_fingerprint,
                task_order_fingerprint=self.stream.task_order_fingerprint,
                git_info=self.git_info,
                run_id=self.run_id,
                matrices_state={
                    "cosine": self.cosine_matrix.to_dict(),
                    "ncm": self.ncm_matrix.to_dict(),
                },
                stage_records=self.stage_records,
                write_checksum=self.collect_prompt_gradients,
            )
            stage_rec["checkpoint_bytes"] = int(ckpt_path.stat().st_size)

        last_stage = len(self.stream.tasks) - 1
        cosine_summary = compute_continual_summary_metrics(self.cosine_matrix, current_task=last_stage)
        ncm_summary = compute_continual_summary_metrics(self.ncm_matrix, current_task=last_stage)

        self.cosine_matrix.export_csv(self.output_dir / "performance_matrix.csv")
        self.cosine_matrix.export_json(self.output_dir / "performance_matrix.json")
        self.ncm_matrix.export_csv(self.output_dir / "ncm_performance_matrix.csv")

        final_stage = self.stage_records[-1]
        metrics_payload = {
            "experiment_id": self.config.experiment.experiment_id,
            "variant": self.config.method.variant,
            "dataset": self.config.experiment.dataset,
            "task_distribution": self.config.experiment.task_distribution,
            "seed": self.config.experiment.seed,
            "num_tasks_executed": len(self.stream.tasks),
            "cosine_summary": cosine_summary,
            "ncm_summary": ncm_summary,
            "final_cosine_whole_accuracy": final_stage["eval_stats"]["cosine_whole_accuracy"],
            "final_ncm_whole_accuracy": final_stage["eval_stats"]["ncm_whole_accuracy"],
            "final_oracle_cosine_whole_accuracy": final_stage["eval_stats"][
                "oracle_cosine_whole_accuracy"
            ],
            "final_tree_metrics": final_stage["tree_metrics"],
            "stages": self.stage_records,
        }
        write_json(self.output_dir / "metrics.json", metrics_payload)
        write_json(
            self.output_dir / "routing_metrics.json",
            {
                "stages": [
                    {
                        "task_id": r["task_id"],
                        "train_routing": {
                            "target_in_topk_rate": r["train_stats"]["train_target_in_topk_rate"],
                            "new_leaf_selected_rate": r["train_stats"]["train_new_leaf_selected_rate"],
                            "zero_prompt_grad_steps": r["train_stats"]["train_zero_prompt_grad_steps"],
                            "zero_grad_new_leaf_count": r["train_stats"].get("train_zero_grad_new_leaf_count", 0),
                        },
                        "eval_routing": r["eval_stats"]["routing_diagnostics"],
                        "m7_1_decomposition": r["eval_stats"].get("m7_1_decomposition", {}),
                    }
                    for r in self.stage_records
                ]
            },
        )
        total_persistent_params = int(
            sum(p.numel() for p in self.model.prompt_bank.parameters())
            + sum(p.numel() for p in self.model.classifier.parameters())
            + self.model.classifier.old_weights.numel()
            + self.model.classifier.ncm_prototypes.numel()
            + sum(
                p.prototype_vector.size + p.raw_prototype_vector.size
                for p in self.model.prototype_bank.prototypes.values()
            )
        )
        peak_mem = (
            int(torch.cuda.max_memory_allocated(self.model.device))
            if torch.cuda.is_available() and self.model.device.type == "cuda"
            else 0
        )
        resource_payload = {
            "backbone_params_frozen": int(sum(p.numel() for p in self.model.query_encoder.parameters())),
            "total_persistent_adapter_and_state_params": total_persistent_params,
            "memory_bytes": final_stage["memory_bytes"],
            "peak_memory_bytes": max(previous_peak_memory, peak_mem),
            "final_checkpoint_bytes": final_stage["checkpoint_bytes"],
            "total_train_time_sec": float(sum(r["train_time_sec"] for r in self.stage_records)),
            "total_eval_time_sec": float(sum(r["eval_stats"]["eval_time_sec"] for r in self.stage_records)),
            "final_inference_latency_ms_per_sample": final_stage["eval_stats"][
                "inference_latency_ms_per_sample"
            ],
            "stationary_forward_samples": int(self.model.query_encoder.stationary_forward_samples),
            "prompted_forward_samples": int(self.model.query_encoder.prompted_forward_samples),
            "total_bert_sample_forward_passes": int(self.model.query_encoder.total_forward_samples),
        }
        write_json(self.output_dir / "resource_metrics.json", resource_payload)
        transfer_stages = [r["transfer_summary"] for r in self.stage_records if "transfer_summary" in r]
        if transfer_stages:
            t2_plus = [s for s in transfer_stages if s["task_id"] > 0]
            write_json(
                self.output_dir / "transfer_metrics.json",
                {
                    "assignment_policy": self.config.transfer.assignment_policy,
                    "insertion_minimum_transfer": float(self.config.transfer.insertion_minimum_transfer),
                    "rejected_fallback_policy": self.config.transfer.rejected_fallback_policy,
                    "mean_existing_cluster_reuse_rate": (
                        float(np.mean([s["metrics"].get("existing_cluster_reuse_rate", 0.0) for s in t2_plus]))
                        if t2_plus
                        else 0.0
                    ),
                    "mean_semantic_cen_agreement": (
                        float(
                            np.mean([s["metrics"].get("assignment_agreement_with_semantic_cen", 0.0) for s in t2_plus])
                        )
                        if t2_plus and "assignment_agreement_with_semantic_cen" in t2_plus[0]["metrics"]
                        else None
                    ),
                    "total_probe_wall_time_ms": float(
                        sum(float(s["metrics"].get("probe_wall_time_ms", 0.0)) for s in t2_plus)
                    ),
                    "total_probe_bert_forward_samples": int(
                        sum(int(s["metrics"].get("probe_bert_forward_samples", 0)) for s in t2_plus)
                    ),
                    "stages": transfer_stages,
                },
            )
        anchor_policy = (
            "rehearsal_free_raw_prototype_anchors_only"
            if self.config.prototype.use_query_adapter
            and self.config.prototype.query_adapter_mode == "continual_anchor_preserved"
            else "rehearsal_free_strict_zero_pseudo_replay"
        )
        mem_policy = dict(self.config.memory.__dict__)
        mem_policy["prototype_anchor_policy"] = anchor_policy
        write_json(
            self.output_dir / "manifest.json",
            {
                "run_id": self.run_id,
                "dataset_fingerprint": self.stream.dataset_fingerprint,
                "task_order_fingerprint": self.stream.task_order_fingerprint,
                "git_info": self.git_info,
                "memory_policy": mem_policy,
            },
        )
        return metrics_payload

    @torch.no_grad()
    def evaluate_rerank_sweep(
        self,
        ks: tuple[int, ...] = (1, 3, 5, 10),
        modes: tuple[str, ...] = ("retrieval_only", "prompted_only", "fusion"),
        fusion_lambda: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate K in ks x fusion modes from a single batched K=max(ks) pass (zero leakage)."""
        self.model.eval()
        max_k = min(max(ks), len(self.model.tree.seen_relation_ids()))
        lam = (
            float(fusion_lambda)
            if fusion_lambda is not None
            else float(self.config.routing.rerank_fusion_lambda)
        )

        all_true: list[int] = []
        cand_ids_list: list[torch.Tensor] = []
        ret_list: list[torch.Tensor] = []
        p_ncm_list: list[torch.Tensor] = []
        p_cos_list: list[torch.Tensor] = []

        bs = self.config.training.eval_batch_size
        t0 = time.perf_counter()
        for task in self.stream.tasks:
            samples = list(task.test_samples)
            for i in range(0, len(samples), bs):
                chunk = samples[i : i + bs]
                batch, rel_ids = self._collate_with_rel_ids(chunk)
                out = self.model.forward_candidate_rerank(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["e1_indices"],
                    batch["e2_indices"],
                    top_k_override=max_k,
                    fusion_mode_override="fusion",
                )
                det = out["rerank_details"]
                all_true.extend(rel_ids.cpu().tolist())
                cand_ids_list.append(det["cand_rel_ids"].cpu())
                ret_list.append(det["ret_scores"].cpu())
                p_ncm_list.append(det["prompt_ncm_scores"].cpu())
                p_cos_list.append(det["prompt_cos_scores"].cpu())
        sweep_time_sec = float(time.perf_counter() - t0)

        all_cands = torch.cat(cand_ids_list, dim=0)
        all_ret = torch.cat(ret_list, dim=0)
        all_p_ncm = torch.cat(p_ncm_list, dim=0)
        all_p_cos = torch.cat(p_cos_list, dim=0)
        n_tot = len(all_true)

        cells: list[dict[str, Any]] = []
        for k in ks:
            k_eff = min(k, max_k)
            ck = all_cands[:, :k_eff]
            rk = all_ret[:, :k_eff]
            pnk = all_p_ncm[:, :k_eff]
            pck = all_p_cos[:, :k_eff]

            hits = [int(rt) in ck_row for rt, ck_row in zip(all_true, ck.tolist())]
            n_hit = sum(1 for h in hits if h)
            cand_recall = float(n_hit / n_tot) if n_tot else 0.0

            for mode in modes:
                fn = self.model.fuse_rerank_scores(rk, pnk, mode, lam)
                fc = self.model.fuse_rerank_scores(rk, pck, mode, lam)
                idx_n = torch.argmax(fn, dim=-1).tolist()
                idx_c = torch.argmax(fc, dim=-1).tolist()
                pred_n = [int(ck[row_i, col_i].item()) for row_i, col_i in enumerate(idx_n)]
                pred_c = [int(ck[row_i, col_i].item()) for row_i, col_i in enumerate(idx_c)]

                ncm_ok = sum(1 for rt, pn in zip(all_true, pred_n) if pn == rt)
                cos_ok = sum(1 for rt, pc in zip(all_true, pred_c) if pc == rt)
                cond_ncm_ok = sum(1 for rt, pn, h in zip(all_true, pred_n, hits) if h and pn == rt)
                cond_cos_ok = sum(1 for rt, pc, h in zip(all_true, pred_c, hits) if h and pc == rt)

                cells.append({
                    "k": int(k),
                    "k_effective": int(k_eff),
                    "fusion_mode": mode,
                    "fusion_lambda": float(lam),
                    "num_samples": int(n_tot),
                    "candidate_recall_at_k": cand_recall,
                    "conditional_rerank_ncm_acc": float(cond_ncm_ok / n_hit) if n_hit else 0.0,
                    "conditional_rerank_cos_acc": float(cond_cos_ok / n_hit) if n_hit else 0.0,
                    "final_ncm_whole_accuracy": float(ncm_ok / n_tot) if n_tot else 0.0,
                    "final_cos_whole_accuracy": float(cos_ok / n_tot) if n_tot else 0.0,
                })

        sweep_payload = {
            "experiment_id": self.config.experiment.experiment_id,
            "variant": self.config.method.variant,
            "dataset": self.config.experiment.dataset,
            "task_distribution": self.config.experiment.task_distribution,
            "seed": int(self.config.experiment.seed),
            "max_k_evaluated": int(max_k),
            "sweep_eval_time_sec": sweep_time_sec,
            "cells": cells,
        }
        write_json(self.output_dir / "rerank_sweep.json", sweep_payload)
        return sweep_payload
