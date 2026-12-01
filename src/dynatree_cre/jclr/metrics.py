"""10x10 triangular continual metric tracker and calibration metrics (NLL, ECE)."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn.functional as F


def compute_classification_calibration(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute NLL, reliability-binned ECE, and accuracy over logits [N, C]."""
    if logits.numel() == 0:
        return {"accuracy": 0.0, "nll": 0.0, "ece": 0.0}
    lf = logits.detach().cpu().float()
    yf = targets.detach().cpu().long()
    nll = float(F.cross_entropy(lf, yf, reduction="mean").item())
    probs = F.softmax(lf, dim=-1)
    confs, preds = probs.max(dim=-1)
    accs = (preds == yf).float()
    accuracy = float(accs.mean().item())

    ece = 0.0
    n = float(lf.size(0))
    edges = torch.linspace(0.0, 1.0, steps=int(n_bins) + 1)
    for b in range(int(n_bins)):
        lo, hi = float(edges[b].item()), float(edges[b + 1].item())
        mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        if mask.any():
            prop = float(mask.float().sum().item()) / n
            ece += prop * abs(float(accs[mask].mean().item()) - float(confs[mask].mean().item()))
    return {"accuracy": accuracy, "nll": nll, "ece": float(ece)}


class JCLRMetricsTracker:
    """Maintains strictly lower-triangular task accuracy matrix A[t, j] and derived CIL metrics."""

    def __init__(self, num_tasks: int) -> None:
        self.num_tasks = int(num_tasks)
        self.matrix: list[list[float | None]] = [
            [None for _ in range(self.num_tasks)] for _ in range(self.num_tasks)
        ]
        self.counts: list[list[int | None]] = [
            [None for _ in range(self.num_tasks)] for _ in range(self.num_tasks)
        ]

    def record_stage(
        self,
        stage_t: int,
        task_accs: Mapping[int, float],
        task_counts: Mapping[int, int],
    ) -> None:
        t = int(stage_t)
        for j in range(t + 1):
            if j not in task_accs or j not in task_counts:
                raise ValueError(f"Missing evaluation entry for seen task j={j} at stage t={t}.")
            self.matrix[t][j] = float(task_accs[j])
            self.counts[t][j] = int(task_counts[j])

    def summary(self) -> dict[str, Any]:
        macro_a: list[float | None] = []
        micro_a: list[float | None] = []
        forgetting: list[float | None] = []

        for t in range(self.num_tasks):
            vals = [self.matrix[t][j] for j in range(t + 1) if self.matrix[t][j] is not None]
            cnts = [self.counts[t][j] for j in range(t + 1) if self.counts[t][j] is not None]
            if len(vals) != t + 1:
                macro_a.append(None)
                micro_a.append(None)
                forgetting.append(None)
                continue
            macro_a.append(float(sum(vals) / len(vals)))
            tot_n = max(1, sum(cnts))
            micro_a.append(float(sum(v * c for v, c in zip(vals, cnts)) / tot_n))

            if t == 0:
                forgetting.append(None)
            else:
                # Preserve signed forgetting (negative => backward transfer) without clipping
                fgts = []
                for j in range(t):
                    hist = [self.matrix[k][j] for k in range(j, t) if self.matrix[k][j] is not None]
                    fgts.append(max(hist) - float(self.matrix[t][j]))
                forgetting.append(float(sum(fgts) / len(fgts)))

        completed_macro = [x for x in macro_a if x is not None]
        completed_micro = [x for x in micro_a if x is not None]
        return {
            "accuracy_matrix": [list(row) for row in self.matrix],
            "count_matrix": [list(row) for row in self.counts],
            "macro_a": macro_a,
            "micro_a": micro_a,
            "forgetting": forgetting,
            "final_macro": completed_macro[-1] if completed_macro else None,
            "final_micro": completed_micro[-1] if completed_micro else None,
            "aia": float(sum(completed_macro) / len(completed_macro)) if completed_macro else None,
            "final_forgetting": forgetting[-1] if forgetting else None,
        }

    def state_dict(self) -> dict[str, Any]:
        return {"num_tasks": self.num_tasks, "matrix": self.matrix, "counts": self.counts}

    @classmethod
    def from_state_dict(cls, d: dict[str, Any]) -> JCLRMetricsTracker:
        obj = cls(int(d["num_tasks"]))
        obj.matrix = [list(r) for r in d["matrix"]]
        obj.counts = [list(r) for r in d["counts"]]
        return obj
