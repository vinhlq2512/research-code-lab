"""Margin losses over candidate-conditioned representations for M9.4."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

RESIDUAL_DECORR_TARGETS = ("cluster", "root", "parent")

CANDIDATE_MARGIN_STRATEGIES = (
    "hardest_1",
    "top_2",
    "same_cluster",
    "old",
    "mixed",
    "focal",
)


def compute_candidate_margin_loss(
    cand_cos: torch.Tensor,
    *,
    train_cands: list[list[int]],
    margin: float,
    strategy: str,
    current_task_id: int,
    relation_to_cluster: dict[int, str | None],
    relation_to_task: dict[int, int],
    focal_gamma: float = 2.0,
    scale: float = 20.0,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Compute pairwise cosine hinge margin loss between positive (col 0) and selected negatives."""
    if strategy not in CANDIDATE_MARGIN_STRATEGIES:
        raise ValueError(f"Unsupported candidate_margin_strategy: {strategy}")

    if cand_cos.ndim != 2 or cand_cos.size(0) == 0 or cand_cos.size(1) <= 1:
        return cand_cos.new_zeros(()), {
            "active_pairs": 0,
            "mean_hardest_margin": 0.0,
            "violation_rate": 0.0,
        }

    s_pos = cand_cos[:, 0]
    s_neg = cand_cos[:, 1:]
    bsz, n_neg = s_neg.shape
    diffs = s_pos.unsqueeze(1) - s_neg
    hinge = F.relu(float(margin) - diffs)
    hardest_margin = (s_pos - s_neg.max(dim=-1).values).detach()

    if strategy == "hardest_1":
        idx = s_neg.argmax(dim=-1, keepdim=True)
        mask = torch.zeros_like(s_neg, dtype=torch.bool).scatter_(1, idx, True)
    elif strategy == "top_2":
        k_sel = min(2, n_neg)
        idx = torch.topk(s_neg, k=k_sel, dim=-1).indices
        mask = torch.zeros_like(s_neg, dtype=torch.bool).scatter_(1, idx, True)
    elif strategy == "same_cluster":
        mask = torch.tensor(
            [
                [
                    relation_to_cluster.get(row[0]) is not None
                    and relation_to_cluster.get(neg_r) == relation_to_cluster.get(row[0])
                    for neg_r in row[1:]
                ]
                for row in train_cands
            ],
            dtype=torch.bool,
            device=cand_cos.device,
        )
    elif strategy == "old":
        mask = torch.tensor(
            [
                [relation_to_task.get(neg_r, current_task_id) < current_task_id for neg_r in row[1:]]
                for row in train_cands
            ],
            dtype=torch.bool,
            device=cand_cos.device,
        )
    else:
        mask = torch.ones_like(s_neg, dtype=torch.bool)

    active_pairs = int(mask.sum().item())
    if active_pairs == 0:
        return cand_cos.new_zeros(()), {
            "active_pairs": 0,
            "mean_hardest_margin": float(hardest_margin.mean().item()),
            "violation_rate": 0.0,
        }

    if strategy == "focal":
        weights = torch.sigmoid((s_neg - s_pos.unsqueeze(1) + float(margin)) * float(scale)).detach()
        if float(focal_gamma) != 1.0:
            weights = weights.pow(float(focal_gamma))
        loss = (hinge * weights).sum() / weights.sum().clamp(min=1e-12)
    else:
        row_counts = mask.sum(dim=-1)
        active_rows = row_counts > 0
        row_means = (hinge * mask.to(hinge.dtype)).sum(dim=-1)[active_rows] / row_counts[active_rows].to(hinge.dtype)
        loss = row_means.mean()

    violated = ((diffs < float(margin)) & mask).sum().item()
    return loss, {
        "active_pairs": active_pairs,
        "mean_hardest_margin": float(hardest_margin.mean().item()),
        "violation_rate": float(violated / active_pairs),
    }


def _safe_squared_cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_flat = a.reshape(-1)
    b_flat = b.detach().reshape(-1)
    denom = a_flat.norm() * b_flat.norm()
    if float(denom.item()) <= 1e-12:
        return a.new_zeros(())
    cos = torch.dot(a_flat, b_flat) / denom.clamp(min=1e-12)
    return cos.pow(2)


def compute_residual_regularization_loss(
    prompt_bank: Any,
    tree: Any,
    *,
    current_relation_ids: list[int],
    l2_lambda: float,
    decorr_lambda: float,
    decorr_target: str = "parent",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Apply L2 shrinkage and/or parent cosine decorrelation strictly to active current-task leaves."""
    if decorr_target not in RESIDUAL_DECORR_TARGETS:
        raise ValueError(f"Unsupported leaf_decorr_target: {decorr_target}")

    anchor = next(iter(prompt_bank.parameters()), None)
    zero = anchor.new_zeros(()) if anchor is not None else torch.zeros(())
    active_items: list[tuple[int, str, torch.Tensor]] = []
    for rel_id in current_relation_ids:
        lid = tree.relation_to_node.get(int(rel_id))
        if lid is None or lid not in prompt_bank.leaf_prompts:
            continue
        leaf = prompt_bank.leaf_prompts[lid]
        if leaf.requires_grad:
            active_items.append((int(rel_id), lid, leaf))

    if not active_items or (float(l2_lambda) <= 0.0 and float(decorr_lambda) <= 0.0):
        return zero, {"l2_loss": 0.0, "decorr_loss": 0.0, "total_reg_loss": 0.0}

    l2_term = zero
    if float(l2_lambda) > 0.0:
        l2_term = torch.stack([leaf.pow(2).mean() for _, _, leaf in active_items]).mean()

    decorr_term = zero
    if float(decorr_lambda) > 0.0:
        per_leaf_decorr: list[torch.Tensor] = []
        root_p = prompt_bank.root_prompt
        use_clusters = bool(getattr(prompt_bank.config, "use_cluster_prompts", True))
        for _, lid, leaf in active_items:
            cid = tree.nodes[lid].parent_id
            cluster_p = (
                prompt_bank.cluster_prompts[cid]
                if (use_clusters and cid is not None and cid in prompt_bank.cluster_prompts)
                else None
            )
            refs: list[torch.Tensor] = []
            if decorr_target in ("cluster", "parent") and cluster_p is not None:
                refs.append(cluster_p)
            if decorr_target in ("root", "parent") and root_p is not None:
                refs.append(root_p)
            if refs:
                per_leaf_decorr.append(torch.stack([_safe_squared_cosine(leaf, ref) for ref in refs]).mean())
        if per_leaf_decorr:
            decorr_term = torch.stack(per_leaf_decorr).mean()

    total_reg = float(l2_lambda) * l2_term + float(decorr_lambda) * decorr_term
    return total_reg, {
        "l2_loss": float(l2_term.detach().item()),
        "decorr_loss": float(decorr_term.detach().item()),
        "total_reg_loss": float(total_reg.detach().item()),
    }
