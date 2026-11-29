"""M8.1 Directional First-Order Lookahead Transfer Matrix D_{i -> j}."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from src.dynatree_cre.config import TransferConfig
from src.dynatree_cre.transfer.gradient_affinity import compute_multiclass_probe_loss
from src.dynatree_cre.transfer.types import EpisodeSplit, GradientExtractionResult


def compute_directional_lookahead_from_gradients(
    relation_ids: list[int],
    probe_prompt: torch.Tensor,
    grad_tensors: dict[int, torch.Tensor],
    valid_flags: dict[int, bool],
    eval_loss_fn: Callable[[int, torch.Tensor], float],
    eta: float = 0.05,
    step_mode: str = "raw",
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute D_{i->j} = (L_j(P) - L_j(P - eta * step(g_i))) / (L_j(P) + eps) and asymmetry."""
    if step_mode not in ("raw", "normalized"):
        raise ValueError(f"Unsupported lookahead step_mode: {step_mode}")

    n = len(relation_ids)
    d_mat = np.full((n, n), np.nan, dtype=np.float64)
    base_losses: dict[int, float] = {}

    with torch.no_grad():
        for rid in relation_ids:
            base_losses[rid] = float(eval_loss_fn(rid, probe_prompt))

        for i, src_id in enumerate(relation_ids):
            if not valid_flags.get(src_id, False):
                continue
            g = grad_tensors[src_id].to(device=probe_prompt.device, dtype=probe_prompt.dtype)
            if step_mode == "normalized":
                g_step = g / g.norm(p=2).clamp(min=eps)
            else:
                g_step = g
            p_updated = probe_prompt - float(eta) * g_step

            for j, tgt_id in enumerate(relation_ids):
                base_l = base_losses[tgt_id]
                upd_l = float(eval_loss_fn(tgt_id, p_updated))
                if not (np.isfinite(base_l) and np.isfinite(upd_l)):
                    continue
                d_mat[i, j] = (base_l - upd_l) / (abs(base_l) + eps)

    asym_mat = d_mat - d_mat.T
    return d_mat, asym_mat


@torch.no_grad()
def compute_directional_lookahead_matrix(
    model: Any,
    episode: EpisodeSplit,
    probe_prompt: torch.Tensor,
    ref_classifier: torch.Tensor,
    rel_to_slot: dict[int, int],
    grad_result: GradientExtractionResult,
    config: TransferConfig,
    max_seq_length: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate directional lookahead strictly on disjoint held-out local-query examples."""

    def _eval_rel_query(rid: int, prompt_t: torch.Tensor) -> float:
        q_samples = episode.query_by_rel[rid]
        loss = compute_multiclass_probe_loss(
            model=model,
            samples=q_samples,
            probe_prompt=prompt_t,
            ref_classifier=ref_classifier,
            rel_to_slot=rel_to_slot,
            max_seq_length=max_seq_length,
            scale=float(config.classifier_scale),
        )
        return float(loss.detach().cpu().item())

    return compute_directional_lookahead_from_gradients(
        relation_ids=episode.relation_ids,
        probe_prompt=probe_prompt.to(device=model.device, dtype=torch.float32),
        grad_tensors=grad_result.gradient_tensors,
        valid_flags=grad_result.valid_flags,
        eval_loss_fn=_eval_rel_query,
        eta=float(config.lookahead_eta),
        step_mode=config.lookahead_step_mode,
    )
