"""Coupled routing-classifier alignment loss (CE_z + CE_q + gamma * JS(p_r, p_c A^T))."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_route_incidence_matrix(
    seen_class_ids: Sequence[int],
    seen_route_ids: Sequence[int],
    class_to_route: Mapping[int, int],
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build [R, C] binary route incidence matrix A where each column sums to 1."""
    r_index = {int(r): i for i, r in enumerate(seen_route_ids)}
    c_num = len(seen_class_ids)
    r_num = len(seen_route_ids)
    A = torch.zeros((r_num, c_num), dtype=dtype, device=device)
    for col, cid in enumerate(seen_class_ids):
        rid = int(class_to_route[int(cid)])
        if rid not in r_index:
            raise ValueError(f"Route {rid} for class {cid} missing from seen_route_ids.")
        A[r_index[rid], col] = 1.0
    if c_num > 0 and not torch.allclose(A.sum(dim=0), torch.ones(c_num, dtype=dtype, device=device)):
        raise ValueError("Each class column in incidence matrix A must sum to 1.")
    return A


@dataclass
class LossOutput:
    total_loss: torch.Tensor
    ce_z: torch.Tensor
    ce_q: torch.Tensor
    js_loss: torch.Tensor


class RoutingClassifierAlignmentLoss(nn.Module):
    """L_replay = alpha * CE_z + beta * CE_q + gamma * JS(p_r, p_c A^T) in FP32."""

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 0.1,
        detach_classifier_for_js: bool = False,
        detach_router_for_js: bool = False,
        js_temperature: float = 1.0,
        ce_label_smoothing: float = 0.0,
        prob_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        if float(js_temperature) <= 0.0:
            raise ValueError("js_temperature must be positive.")
        if not (0.0 <= float(ce_label_smoothing) < 1.0):
            raise ValueError("ce_label_smoothing must be in [0.0, 1.0).")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.detach_classifier_for_js = bool(detach_classifier_for_js)
        self.detach_router_for_js = bool(detach_router_for_js)
        self.js_temperature = float(js_temperature)
        self.ce_label_smoothing = float(ce_label_smoothing)
        self.prob_eps = float(prob_eps)

    def forward(
        self,
        logits_z: torch.Tensor,
        logits_q: torch.Tensor,
        y: torch.Tensor,
        routes: torch.Tensor,
        incidence_matrix: torch.Tensor,
        *,
        logits_q_ce: torch.Tensor | None = None,
        q_ce_targets: torch.Tensor | None = None,
    ) -> LossOutput:
        lz = logits_z.float()
        lq = logits_q.float()
        A = incidence_matrix.float().to(device=lz.device)

        ce_z = (
            F.cross_entropy(lz, y, label_smoothing=self.ce_label_smoothing)
            if self.alpha != 0.0
            else lz.new_zeros(())
        )
        q_logits_for_ce = lq if logits_q_ce is None else logits_q_ce.float()
        q_targets_for_ce = routes if q_ce_targets is None else q_ce_targets
        ce_q = (
            F.cross_entropy(q_logits_for_ce, q_targets_for_ce, label_smoothing=self.ce_label_smoothing)
            if self.beta != 0.0
            else q_logits_for_ce.new_zeros(())
        )

        if self.gamma != 0.0 and A.size(0) > 1:
            tau = self.js_temperature
            p_r = F.softmax((lq.detach() if self.detach_router_for_js else lq) / tau, dim=-1)
            p_c = F.softmax((lz.detach() if self.detach_classifier_for_js else lz) / tau, dim=-1)
            p_group = p_c @ A.T
            p_r = p_r.clamp(min=self.prob_eps)
            p_group = p_group.clamp(min=self.prob_eps)
            p_r = p_r / p_r.sum(dim=-1, keepdim=True)
            p_group = p_group / p_group.sum(dim=-1, keepdim=True)
            m = 0.5 * (p_r + p_group)
            kl_rm = (p_r * (p_r.log() - m.log())).sum(dim=-1)
            kl_gm = (p_group * (p_group.log() - m.log())).sum(dim=-1)
            js_loss = (0.5 * (kl_rm + kl_gm)).clamp(min=0.0).mean()
        else:
            js_loss = lz.new_zeros(())

        total = self.alpha * ce_z + self.beta * ce_q + self.gamma * js_loss
        return LossOutput(total_loss=total, ce_z=ce_z, ce_q=ce_q, js_loss=js_loss)
