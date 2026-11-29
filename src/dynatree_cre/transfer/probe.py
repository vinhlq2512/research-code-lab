"""M8.2 Direct Cluster Prompt Transfer Probing (Gate 2: Rehearsal-Free, Cloned Isolation)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from src.data.protocol_v1_loader import ProtocolV1Sample, ProtocolV1Task, collate_samples_for_bert
from src.dynatree_cre.checkpoint import capture_rng_state, restore_rng_state
from src.dynatree_cre.config import TransferConfig
from src.dynatree_cre.prototype_bank import RelationPrototype
from src.dynatree_cre.transfer.episode_builder import build_current_task_episode_folds
from src.dynatree_cre.transfer.types import (
    AggregatedTransferPair,
    ProbeClassifierContext,
    TransferProbeResult,
)


class DirectTransferProbe:
    """Measures direct prompt inheritance utility T(C -> r) on cloned temporary tensors only."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def _collate(
        self,
        samples: Sequence[ProtocolV1Sample],
        rel_to_slot: dict[int, int],
        max_seq_length: int,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        batch = collate_samples_for_bert(
            samples,
            tokenizer=self.model.query_encoder.tokenizer,
            device=self.model.device,
            max_seq_length=max_seq_length,
        )
        targets = torch.tensor(
            [rel_to_slot[int(s.relation_id)] for s in samples],
            dtype=torch.long,
            device=self.model.device,
        )
        return batch, targets

    @torch.no_grad()
    def _build_condition_prototypes(
        self,
        context: ProbeClassifierContext,
        shared_prompt: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Build [|R_t|, D] L2-normalized class prototypes strictly from fold support samples."""
        self.model.query_encoder.eval()
        proto_rows: list[torch.Tensor] = []
        fwd_samples = 0
        p_ref = shared_prompt.detach().to(device=self.model.device, dtype=torch.float32)

        for cid_rel in context.candidate_relation_ids:
            sup = context.support_by_rel[cid_rel]
            batch, _ = self._collate(sup, context.rel_to_slot, context.max_seq_length)
            p_exp = p_ref.unsqueeze(0).expand(len(sup), -1, -1)
            z = self.model.query_encoder.forward_prompted(
                batch["input_ids"],
                batch["attention_mask"],
                batch["e1_indices"],
                batch["e2_indices"],
                prompt_embeds=p_exp,
            )
            fwd_samples += len(sup)
            mean_v = F.normalize(z, p=2, dim=-1, eps=1e-12).mean(dim=0)
            proto_rows.append(F.normalize(mean_v, p=2, dim=-1, eps=1e-12))
        return torch.stack(proto_rows, dim=0), fwd_samples

    def _run_condition(
        self,
        relation_support: Sequence[ProtocolV1Sample],
        relation_query: Sequence[ProtocolV1Sample],
        fixed_prompt: torch.Tensor,
        context: ProbeClassifierContext,
        config: TransferConfig,
        trainable_cluster_init: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Adapt leaf (and optional singleton cluster) identically on support; score on local query."""
        device = self.model.device
        self.model.query_encoder.eval()

        p_fixed = fixed_prompt.detach().to(device=device, dtype=torch.float32)
        leaf_param = (
            context.init_leaf_prompt.detach()
            .clone()
            .to(device=device, dtype=torch.float32)
            .requires_grad_(True)
        )
        adapt_params: list[torch.Tensor] = [leaf_param]
        cluster_param: torch.Tensor | None = None
        if trainable_cluster_init is not None:
            cluster_param = (
                trainable_cluster_init.detach()
                .clone()
                .to(device=device, dtype=torch.float32)
                .requires_grad_(True)
            )
            adapt_params.append(cluster_param)

        def _effective_prompt() -> torch.Tensor:
            eff = p_fixed + leaf_param
            if cluster_param is not None:
                eff = eff + cluster_param
            return eff

        ref_protos, proto_fwds = self._build_condition_prototypes(
            context=context,
            shared_prompt=(p_fixed + context.init_leaf_prompt.detach().to(device=device, dtype=torch.float32))
            if trainable_cluster_init is None
            else (
                p_fixed
                + context.init_leaf_prompt.detach().to(device=device, dtype=torch.float32)
                + trainable_cluster_init.detach().to(device=device, dtype=torch.float32)
            ),
        )

        sup_batch, sup_targets = self._collate(relation_support, context.rel_to_slot, context.max_seq_length)
        qry_batch, qry_targets = self._collate(relation_query, context.rel_to_slot, context.max_seq_length)
        scale = float(context.scale)
        fwd_samples = proto_fwds
        bwd_calls = 0

        def _eval_query_with(current_ref: torch.Tensor) -> tuple[float, float]:
            nonlocal fwd_samples
            with torch.no_grad():
                p_q = _effective_prompt().detach().unsqueeze(0).expand(len(relation_query), -1, -1)
                zq = self.model.query_encoder.forward_prompted(
                    qry_batch["input_ids"],
                    qry_batch["attention_mask"],
                    qry_batch["e1_indices"],
                    qry_batch["e2_indices"],
                    prompt_embeds=p_q,
                )
                fwd_samples += len(relation_query)
                zq_n = F.normalize(zq, p=2, dim=-1, eps=1e-12)
                w_n = F.normalize(current_ref, p=2, dim=-1, eps=1e-12)
                logits = scale * torch.mm(zq_n, w_n.t())
                loss_v = float(F.cross_entropy(logits, qry_targets).item())
                acc_v = float((torch.argmax(logits, dim=-1) == qry_targets).float().mean().item())
                return loss_v, acc_v

        zero_step_loss, zero_step_acc = _eval_query_with(ref_protos)

        steps = int(config.probe_adaptation_steps)
        if steps > 0:
            if config.probe_optimizer == "adamw":
                opt: torch.optim.Optimizer = torch.optim.AdamW(
                    adapt_params, lr=float(context.leaf_lr), weight_decay=float(config.probe_weight_decay)
                )
            else:
                opt = torch.optim.SGD(adapt_params, lr=float(context.leaf_lr))

            w_norm = F.normalize(ref_protos, p=2, dim=-1, eps=1e-12)
            for _ in range(steps):
                opt.zero_grad()
                p_s = _effective_prompt().unsqueeze(0).expand(len(relation_support), -1, -1)
                zs = self.model.query_encoder.forward_prompted(
                    sup_batch["input_ids"],
                    sup_batch["attention_mask"],
                    sup_batch["e1_indices"],
                    sup_batch["e2_indices"],
                    prompt_embeds=p_s,
                )
                fwd_samples += len(relation_support)
                zs_n = F.normalize(zs, p=2, dim=-1, eps=1e-12)
                logits_s = scale * torch.mm(zs_n, w_norm.t())
                loss_s = F.cross_entropy(logits_s, sup_targets)
                loss_s.backward()
                opt.step()
                bwd_calls += 1

        eval_ref = ref_protos
        if config.probe_classifier_protocol == "candidate_ncm":
            with torch.no_grad():
                p_s = _effective_prompt().detach().unsqueeze(0).expand(len(relation_support), -1, -1)
                zs_final = self.model.query_encoder.forward_prompted(
                    sup_batch["input_ids"],
                    sup_batch["attention_mask"],
                    sup_batch["e1_indices"],
                    sup_batch["e2_indices"],
                    prompt_embeds=p_s,
                )
                fwd_samples += len(relation_support)
                slot_idx = context.rel_to_slot[context.target_relation_id]
                updated_proto = F.normalize(
                    F.normalize(zs_final, p=2, dim=-1, eps=1e-12).mean(dim=0),
                    p=2,
                    dim=-1,
                    eps=1e-12,
                )
                eval_ref = ref_protos.clone()
                eval_ref[slot_idx] = updated_proto

        final_loss, final_acc = _eval_query_with(eval_ref)
        return {
            "loss": final_loss,
            "accuracy": final_acc,
            "zero_step_loss": zero_step_loss,
            "zero_step_accuracy": zero_step_acc,
            "fwd_samples": fwd_samples,
            "bwd_calls": bwd_calls,
        }

    def evaluate(
        self,
        relation_support: Sequence[ProtocolV1Sample],
        relation_query: Sequence[ProtocolV1Sample],
        source_cluster_prompt: torch.Tensor | None,
        root_prompt: torch.Tensor | None,
        classifier_context: ProbeClassifierContext,
        config: TransferConfig,
        source_cluster_id: str = "cluster_000",
        fold_id: int = 0,
        baseline_cache: dict[str, Any] | None = None,
        singleton_cache: dict[str, Any] | None = None,
    ) -> TransferProbeResult:
        """Compare Condition A (Root+Leaf) vs Condition B (Root+FrozenCluster+Leaf) cleanly."""
        if len(classifier_context.candidate_relation_ids) < 2:
            raise ValueError(
                "Controlled multiclass probe classifier requires >= 2 classes to avoid single-class loss trap."
            )
        if not relation_support or not relation_query:
            raise ValueError("DirectTransferProbe requires non-empty support and query samples.")

        rng_before = capture_rng_state()
        t0 = time.perf_counter()
        eps = 1e-12
        try:
            p_root = (
                root_prompt.detach().clone()
                if root_prompt is not None
                else torch.zeros_like(classifier_context.init_leaf_prompt)
            )
            if source_cluster_prompt is None:
                return TransferProbeResult(
                    source_cluster_id=source_cluster_id,
                    target_relation_id=classifier_context.target_relation_id,
                    fold_id=int(fold_id),
                    baseline_loss=float("nan"),
                    inherited_loss=float("nan"),
                    absolute_transfer=float("nan"),
                    relative_transfer=float("nan"),
                    baseline_accuracy=float("nan"),
                    inherited_accuracy=float("nan"),
                    adaptation_steps=int(config.probe_adaptation_steps),
                    runtime_ms=float((time.perf_counter() - t0) * 1000.0),
                    valid=False,
                    failure_reason="missing_source_cluster_prompt",
                )

            p_cluster = source_cluster_prompt.detach().clone()

            # Condition A: No Inheritance (Root + Leaf)
            base_res = (
                baseline_cache
                if baseline_cache is not None
                else self._run_single_condition_safe(
                    relation_support, relation_query, p_root, classifier_context, config, trainable_cluster_init=None
                )
            )
            # Condition B: Frozen Cluster Inheritance (Root + FrozenCluster + Leaf)
            inh_res = self._run_single_condition_safe(
                relation_support,
                relation_query,
                p_root.to(device=p_cluster.device) + p_cluster,
                classifier_context,
                config,
                trainable_cluster_init=None,
            )

            # Condition C: Singleton Capacity-Controlled Reference (Root + NewCluster + Leaf)
            sing_res: dict[str, Any] | None = None
            if config.probe_include_singleton_control and classifier_context.init_cluster_prompt is not None:
                sing_res = (
                    singleton_cache
                    if singleton_cache is not None
                    else self._run_single_condition_safe(
                        relation_support,
                        relation_query,
                        p_root,
                        classifier_context,
                        config,
                        trainable_cluster_init=classifier_context.init_cluster_prompt,
                    )
                )

            b_loss = float(base_res["loss"])
            i_loss = float(inh_res["loss"])
            if not (np.isfinite(b_loss) and np.isfinite(i_loss)):
                return TransferProbeResult(
                    source_cluster_id=source_cluster_id,
                    target_relation_id=classifier_context.target_relation_id,
                    fold_id=int(fold_id),
                    baseline_loss=b_loss,
                    inherited_loss=i_loss,
                    absolute_transfer=float("nan"),
                    relative_transfer=float("nan"),
                    baseline_accuracy=float(base_res["accuracy"]),
                    inherited_accuracy=float(inh_res["accuracy"]),
                    adaptation_steps=int(config.probe_adaptation_steps),
                    runtime_ms=float((time.perf_counter() - t0) * 1000.0),
                    valid=False,
                    failure_reason="non_finite_loss",
                )

            abs_t = b_loss - i_loss
            rel_t = abs_t / max(abs(b_loss), eps)

            z_abs = (
                float(base_res["zero_step_loss"]) - float(inh_res["zero_step_loss"])
                if config.probe_include_zero_step
                else None
            )
            s_loss = float(sing_res["loss"]) if sing_res is not None else None
            s_acc = float(sing_res["accuracy"]) if sing_res is not None else None
            s_abs = (s_loss - i_loss) if (s_loss is not None and np.isfinite(s_loss)) else None

            fwd_tot = int(inh_res["fwd_samples"]) + (0 if baseline_cache is not None else int(base_res["fwd_samples"]))
            bwd_tot = int(inh_res["bwd_calls"]) + (0 if baseline_cache is not None else int(base_res["bwd_calls"]))
            if sing_res is not None and singleton_cache is None:
                fwd_tot += int(sing_res["fwd_samples"])
                bwd_tot += int(sing_res["bwd_calls"])

            return TransferProbeResult(
                source_cluster_id=source_cluster_id,
                target_relation_id=classifier_context.target_relation_id,
                fold_id=int(fold_id),
                baseline_loss=b_loss,
                inherited_loss=i_loss,
                absolute_transfer=float(abs_t),
                relative_transfer=float(rel_t),
                baseline_accuracy=float(base_res["accuracy"]),
                inherited_accuracy=float(inh_res["accuracy"]),
                adaptation_steps=int(config.probe_adaptation_steps),
                runtime_ms=float((time.perf_counter() - t0) * 1000.0),
                valid=True,
                failure_reason="",
                zero_step_baseline_loss=float(base_res["zero_step_loss"]) if config.probe_include_zero_step else None,
                zero_step_inherited_loss=float(inh_res["zero_step_loss"]) if config.probe_include_zero_step else None,
                zero_step_absolute_transfer=z_abs,
                singleton_loss=s_loss,
                singleton_accuracy=s_acc,
                singleton_absolute_transfer=s_abs,
                bert_forward_samples=fwd_tot,
                bert_backward_calls=bwd_tot,
            )
        finally:
            restore_rng_state(rng_before)

    def _run_single_condition_safe(
        self,
        relation_support: Sequence[ProtocolV1Sample],
        relation_query: Sequence[ProtocolV1Sample],
        fixed_prompt: torch.Tensor,
        context: ProbeClassifierContext,
        config: TransferConfig,
        trainable_cluster_init: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        return self._run_condition(
            relation_support=relation_support,
            relation_query=relation_query,
            fixed_prompt=fixed_prompt,
            context=context,
            config=config,
            trainable_cluster_init=trainable_cluster_init,
        )


def _init_deterministic_prompt(
    shape: tuple[int, int],
    std: float,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    t = torch.empty(shape, dtype=torch.float32)
    t.normal_(mean=0.0, std=std, generator=gen)
    return t


def _safe_corr(x: list[float], y: list[float]) -> dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xv, yv = xa[mask], ya[mask]
    n = int(xv.size)
    if n < 3 or float(np.std(xv)) < 1e-12 or float(np.std(yv)) < 1e-12:
        return {"n_pairs": n, "pearson_r": None, "spearman_rho": None}
    pr = float(pearsonr(xv, yv)[0])
    sr = float(spearmanr(xv, yv)[0])
    return {
        "n_pairs": n,
        "pearson_r": pr if np.isfinite(pr) else None,
        "spearman_rho": sr if np.isfinite(sr) else None,
    }


def evaluate_task_transfer_matrix(
    model: Any,
    task: ProtocolV1Task,
    new_prototypes: dict[int, RelationPrototype],
    transfer_cfg: TransferConfig,
    max_seq_length: int = 128,
    seed: int = 2021,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate DirectTransferProbe for every (frozen_cluster C, new_relation r) across folds.

    Caches baseline Condition A and singleton Condition C per (relation, fold) so each
    baseline condition runs only once per fold across all source clusters.
    """
    cluster_ids = model.tree.cluster_ids()
    if not cluster_ids:
        raise ValueError("No existing trained clusters found in tree.")
    ordered_rels = sorted(int(r) for r in task.relations)
    rel_names = {int(r): nm for r, nm in zip(task.relations, task.relation_names)}

    folds = build_current_task_episode_folds(
        task=task,
        support_shots=transfer_cfg.probe_support_shots,
        query_shots=transfer_cfg.probe_query_shots,
        num_folds=transfer_cfg.probe_num_folds,
        seed=seed,
    )
    probe = DirectTransferProbe(model=model)
    root_p = (
        model.prompt_bank.root_prompt.detach().clone()
        if model.prompt_bank.root_prompt is not None
        else torch.zeros(model.prompt_bank.prompt_length, model.hidden_size, dtype=torch.float32)
    )
    prompt_shape = (model.prompt_bank.prompt_length, model.hidden_size)
    rel_to_slot = {r: idx for idx, r in enumerate(ordered_rels)}

    # Cache Condition A and Condition C once per (rel_id, fold_id)
    baseline_cache: dict[tuple[int, int], dict[str, Any]] = {}
    singleton_cache: dict[tuple[int, int], dict[str, Any]] = {}
    fold_contexts: dict[tuple[int, int], ProbeClassifierContext] = {}

    for fold in folds:
        for rel_id in ordered_rels:
            init_leaf = _init_deterministic_prompt(
                prompt_shape, std=0.01, seed=int(seed) * 131 + task.task_id * 37 + fold.fold_id * 17 + rel_id
            )
            init_clus = (
                _init_deterministic_prompt(
                    prompt_shape, std=0.02, seed=int(seed) * 257 + task.task_id * 53 + fold.fold_id * 19 + rel_id
                )
                if transfer_cfg.probe_include_singleton_control
                else None
            )
            ctx = ProbeClassifierContext(
                target_relation_id=rel_id,
                candidate_relation_ids=ordered_rels,
                rel_to_slot=rel_to_slot,
                support_by_rel=fold.support_by_rel,
                init_leaf_prompt=init_leaf,
                init_cluster_prompt=init_clus,
                leaf_lr=float(transfer_cfg.probe_lr),
                scale=float(transfer_cfg.classifier_scale),
                max_seq_length=max_seq_length,
                seed=seed,
            )
            fold_contexts[(rel_id, fold.fold_id)] = ctx
            baseline_cache[(rel_id, fold.fold_id)] = probe._run_single_condition_safe(
                fold.support_by_rel[rel_id],
                fold.query_by_rel[rel_id],
                root_p,
                ctx,
                transfer_cfg,
                trainable_cluster_init=None,
            )
            if init_clus is not None:
                singleton_cache[(rel_id, fold.fold_id)] = probe._run_single_condition_safe(
                    fold.support_by_rel[rel_id],
                    fold.query_by_rel[rel_id],
                    root_p,
                    ctx,
                    transfer_cfg,
                    trainable_cluster_init=init_clus,
                )

    pair_records: list[dict[str, Any]] = []
    agg_pairs: list[AggregatedTransferPair] = []
    matrix_abs = np.full((len(cluster_ids), len(ordered_rels)), np.nan, dtype=np.float64)

    all_raw_cos: list[float] = []
    all_cen_cos: list[float] = []
    all_abs_t: list[float] = []
    all_rel_t: list[float] = []

    for c_idx, cid in enumerate(cluster_ids):
        c_prompt = (
            model.prompt_bank.cluster_prompts[cid].detach().clone()
            if cid in model.prompt_bank.cluster_prompts
            else None
        )
        # Cluster prototypes in raw & centered spaces for semantic correlation check
        c_cen = model.tree.nodes[cid].prototype
        c_raw = np.mean(
            np.stack(
                [
                    model.prototype_bank.prototypes[int(model.tree.nodes[lid].relation_id)].raw_prototype_vector
                    for lid in model.tree.nodes[cid].children_ids
                ],
                axis=0,
            ),
            axis=0,
        )
        c_raw = c_raw / max(float(np.linalg.norm(c_raw)), 1e-12)

        for r_idx, rel_id in enumerate(ordered_rels):
            fold_results: list[TransferProbeResult] = []
            for fold in folds:
                ctx = fold_contexts[(rel_id, fold.fold_id)]
                res = probe.evaluate(
                    relation_support=fold.support_by_rel[rel_id],
                    relation_query=fold.query_by_rel[rel_id],
                    source_cluster_prompt=c_prompt,
                    root_prompt=root_p,
                    classifier_context=ctx,
                    config=transfer_cfg,
                    source_cluster_id=cid,
                    fold_id=fold.fold_id,
                    baseline_cache=baseline_cache[(rel_id, fold.fold_id)],
                    singleton_cache=singleton_cache.get((rel_id, fold.fold_id)),
                )
                fold_results.append(res)

            valid_f = [fr for fr in fold_results if fr.valid]
            if valid_f:
                abs_vals = [fr.absolute_transfer for fr in valid_f]
                rel_vals = [fr.relative_transfer for fr in valid_f]
                zero_vals = [
                    fr.zero_step_absolute_transfer
                    for fr in valid_f
                    if fr.zero_step_absolute_transfer is not None
                ]
                sing_vals = [
                    fr.singleton_absolute_transfer
                    for fr in valid_f
                    if fr.singleton_absolute_transfer is not None
                ]
                mean_abs = float(np.mean(abs_vals))
                matrix_abs[c_idx, r_idx] = mean_abs

                r_proto = new_prototypes[rel_id]
                raw_sim = float(np.dot(c_raw, r_proto.raw_prototype_vector))
                cen_sim = float(np.dot(c_cen, r_proto.prototype_vector)) if c_cen is not None else raw_sim
                all_raw_cos.append(raw_sim)
                all_cen_cos.append(cen_sim)
                all_abs_t.append(mean_abs)
                all_rel_t.append(float(np.mean(rel_vals)))

                agg = AggregatedTransferPair(
                    source_cluster_id=cid,
                    target_relation_id=rel_id,
                    target_relation_name=rel_names.get(rel_id, f"rel_{rel_id}"),
                    num_valid_folds=len(valid_f),
                    num_total_folds=len(fold_results),
                    mean_baseline_loss=float(np.mean([fr.baseline_loss for fr in valid_f])),
                    mean_inherited_loss=float(np.mean([fr.inherited_loss for fr in valid_f])),
                    mean_absolute_transfer=mean_abs,
                    std_absolute_transfer=float(np.std(abs_vals)),
                    mean_relative_transfer=float(np.mean(rel_vals)),
                    std_relative_transfer=float(np.std(rel_vals)),
                    mean_baseline_accuracy=float(np.mean([fr.baseline_accuracy for fr in valid_f])),
                    mean_inherited_accuracy=float(np.mean([fr.inherited_accuracy for fr in valid_f])),
                    mean_zero_step_absolute_transfer=float(np.mean(zero_vals)) if zero_vals else None,
                    mean_singleton_absolute_transfer=float(np.mean(sing_vals)) if sing_vals else None,
                    total_runtime_ms=float(sum(fr.runtime_ms for fr in fold_results)),
                    valid=True,
                    fold_results=fold_results,
                )
            else:
                r_proto = new_prototypes[rel_id]
                raw_sim = float(np.dot(c_raw, r_proto.raw_prototype_vector))
                cen_sim = float(np.dot(c_cen, r_proto.prototype_vector)) if c_cen is not None else raw_sim
                agg = AggregatedTransferPair(
                    source_cluster_id=cid,
                    target_relation_id=rel_id,
                    target_relation_name=rel_names.get(rel_id, f"rel_{rel_id}"),
                    num_valid_folds=0,
                    num_total_folds=len(fold_results),
                    mean_baseline_loss=float("nan"),
                    mean_inherited_loss=float("nan"),
                    mean_absolute_transfer=float("nan"),
                    std_absolute_transfer=float("nan"),
                    mean_relative_transfer=float("nan"),
                    std_relative_transfer=float("nan"),
                    mean_baseline_accuracy=float("nan"),
                    mean_inherited_accuracy=float("nan"),
                    mean_zero_step_absolute_transfer=None,
                    mean_singleton_absolute_transfer=None,
                    total_runtime_ms=float(sum(fr.runtime_ms for fr in fold_results)),
                    valid=False,
                    fold_results=fold_results,
                )

            agg_pairs.append(agg)
            pair_records.append(
                {
                    "source_cluster_id": agg.source_cluster_id,
                    "target_relation_id": agg.target_relation_id,
                    "target_relation_name": agg.target_relation_name,
                    "raw_cosine": raw_sim,
                    "centered_cosine": cen_sim,
                    "mean_baseline_loss": agg.mean_baseline_loss,
                    "mean_inherited_loss": agg.mean_inherited_loss,
                    "mean_absolute_transfer": agg.mean_absolute_transfer,
                    "std_absolute_transfer": agg.std_absolute_transfer,
                    "mean_relative_transfer": agg.mean_relative_transfer,
                    "std_relative_transfer": agg.std_relative_transfer,
                    "mean_baseline_accuracy": agg.mean_baseline_accuracy,
                    "mean_inherited_accuracy": agg.mean_inherited_accuracy,
                    "mean_zero_step_absolute_transfer": agg.mean_zero_step_absolute_transfer,
                    "mean_singleton_absolute_transfer": agg.mean_singleton_absolute_transfer,
                    "num_valid_folds": agg.num_valid_folds,
                    "total_runtime_ms": agg.total_runtime_ms,
                    "valid": agg.valid,
                }
            )

    summary = {
        "task_id": int(task.task_id),
        "num_clusters": len(cluster_ids),
        "num_relations": len(ordered_rels),
        "num_folds": int(transfer_cfg.probe_num_folds),
        "adaptation_steps": int(transfer_cfg.probe_adaptation_steps),
        "classifier_protocol": transfer_cfg.probe_classifier_protocol,
        "total_pair_eval_runtime_ms": float(sum(p.total_runtime_ms for p in agg_pairs)),
        "mean_fold_std_abs": float(np.mean([p.std_absolute_transfer for p in agg_pairs if p.valid]))
        if any(p.valid for p in agg_pairs)
        else None,
        "positive_pair_fraction": float(np.mean([p.mean_absolute_transfer > 0.0 for p in agg_pairs if p.valid]))
        if any(p.valid for p in agg_pairs)
        else None,
        "raw_cosine_vs_abs_transfer": _safe_corr(all_raw_cos, all_abs_t),
        "centered_cosine_vs_abs_transfer": _safe_corr(all_cen_cos, all_abs_t),
        "centered_cosine_vs_rel_transfer": _safe_corr(all_cen_cos, all_rel_t),
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / "probe_matrix.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["cluster_id"] + [f"{r}:{rel_names.get(r, '')}" for r in ordered_rels])
            for cid, row in zip(cluster_ids, matrix_abs.tolist()):
                writer.writerow([cid] + [f"{v:.6f}" if np.isfinite(v) else "" for v in row])
        (out_path / "probe_results.json").write_text(
            json.dumps(pair_records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_path / "probe_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    summary["pair_records"] = pair_records
    return summary
