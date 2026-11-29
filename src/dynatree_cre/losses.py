"""Margin losses over candidate-conditioned representations for M9.4."""

from __future__ import annotations

import torch
import torch.nn.functional as F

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
