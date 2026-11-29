"""M8.1 Symmetric Gradient Alignment on cloned P^probe with fixed support reference classifier."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.data.protocol_v1_loader import ProtocolV1Sample, collate_samples_for_bert
from src.dynatree_cre.checkpoint import capture_rng_state, restore_rng_state
from src.dynatree_cre.config import TransferConfig
from src.dynatree_cre.transfer.types import EpisodeSplit, GradientExtractionResult


def _collate_probe_samples(
    samples: list[ProtocolV1Sample],
    model: Any,
    max_seq_length: int,
    rel_to_slot: dict[int, int],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    batch = collate_samples_for_bert(
        samples,
        tokenizer=model.query_encoder.tokenizer,
        device=model.device,
        max_seq_length=max_seq_length,
    )
    targets = torch.tensor(
        [rel_to_slot[int(s.relation_id)] for s in samples],
        dtype=torch.long,
        device=model.device,
    )
    return batch, targets


@torch.no_grad()
def build_support_reference_classifier(
    model: Any,
    episode: EpisodeSplit,
    probe_prompt: torch.Tensor,
    max_seq_length: int = 128,
) -> tuple[torch.Tensor, dict[int, int]]:
    """Build fixed L2-normalized reference prototypes strictly from episode support samples."""
    if len(episode.relation_ids) < 2:
        raise ValueError(
            "Controlled probe classifier requires >= 2 classes to avoid single-class CE degeneracy."
        )

    rel_to_slot = {r: idx for idx, r in enumerate(episode.relation_ids)}
    proto_rows: list[torch.Tensor] = []
    p_detached = probe_prompt.detach().to(device=model.device, dtype=torch.float32)

    for rel_id in episode.relation_ids:
        samples = episode.support_by_rel[rel_id]
        batch, _ = _collate_probe_samples(samples, model, max_seq_length, rel_to_slot)
        p_expand = p_detached.unsqueeze(0).expand(len(samples), -1, -1)
        z = model.query_encoder.forward_prompted(
            batch["input_ids"],
            batch["attention_mask"],
            batch["e1_indices"],
            batch["e2_indices"],
            prompt_embeds=p_expand,
        )
        mean_vec = F.normalize(z, p=2, dim=-1, eps=1e-12).mean(dim=0)
        proto_rows.append(F.normalize(mean_vec, p=2, dim=-1, eps=1e-12))

    return torch.stack(proto_rows, dim=0), rel_to_slot


def build_probe_prompt_snapshot(
    model: Any,
    episode: EpisodeSplit,
    config: TransferConfig,
    max_seq_length: int = 128,
    seed: int = 2021,
) -> torch.Tensor:
    """Create cloned shared P^probe without mutating root_prompt, main model, or main RNG."""
    if model.prompt_bank.root_prompt is not None:
        base_prompt = model.prompt_bank.root_prompt.detach().clone().to(device=model.device, dtype=torch.float32)
    else:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        base_prompt = torch.empty(
            model.prompt_bank.prompt_length,
            model.prompt_bank.hidden_size,
            dtype=torch.float32,
        )
        base_prompt.normal_(mean=0.0, std=0.02, generator=gen)
        base_prompt = base_prompt.to(device=model.device)

    if episode.task_id != 0 or config.probe_reference_mode == "init_snapshot":
        return base_prompt

    if config.probe_reference_mode != "warmup_snapshot":
        raise ValueError(f"Unsupported probe_reference_mode: {config.probe_reference_mode}")

    # Deterministic warm-up strictly on cloned tensor + cloned classifier outside model
    rng_before = capture_rng_state()
    try:
        p_warm = base_prompt.detach().clone().requires_grad_(True)
        w_init, rel_to_slot = build_support_reference_classifier(
            model=model,
            episode=episode,
            probe_prompt=p_warm.detach(),
            max_seq_length=max_seq_length,
        )
        w_warm = w_init.detach().clone().requires_grad_(True)
        opt = torch.optim.AdamW([p_warm, w_warm], lr=float(config.probe_warmup_lr), weight_decay=0.0)
        sup_samples = episode.support_all()
        batch, targets = _collate_probe_samples(sup_samples, model, max_seq_length, rel_to_slot)
        epochs = max(1, int(config.probe_warmup_epochs))
        model.query_encoder.eval()
        for _ in range(epochs):
            opt.zero_grad()
            p_exp = p_warm.unsqueeze(0).expand(len(sup_samples), -1, -1)
            z = model.query_encoder.forward_prompted(
                batch["input_ids"],
                batch["attention_mask"],
                batch["e1_indices"],
                batch["e2_indices"],
                prompt_embeds=p_exp,
            )
            z_n = F.normalize(z, p=2, dim=-1, eps=1e-12)
            w_n = F.normalize(w_warm, p=2, dim=-1, eps=1e-12)
            logits = float(config.classifier_scale) * torch.mm(z_n, w_n.t())
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            opt.step()
        return p_warm.detach().clone()
    finally:
        restore_rng_state(rng_before)


def compute_multiclass_probe_loss(
    model: Any,
    samples: list[ProtocolV1Sample],
    probe_prompt: torch.Tensor,
    ref_classifier: torch.Tensor,
    rel_to_slot: dict[int, int],
    max_seq_length: int,
    scale: float,
) -> torch.Tensor:
    """Compute multiclass cross-entropy over shared current-task classes on prompt tensor."""
    batch, targets = _collate_probe_samples(samples, model, max_seq_length, rel_to_slot)
    p_expand = probe_prompt.unsqueeze(0).expand(len(samples), -1, -1)
    z = model.query_encoder.forward_prompted(
        batch["input_ids"],
        batch["attention_mask"],
        batch["e1_indices"],
        batch["e2_indices"],
        prompt_embeds=p_expand,
    )
    z_n = F.normalize(z, p=2, dim=-1, eps=1e-12)
    w_n = F.normalize(ref_classifier, p=2, dim=-1, eps=1e-12)
    logits = float(scale) * torch.mm(z_n, w_n.t())
    return F.cross_entropy(logits, targets)


def extract_probe_gradients(
    model: Any,
    episode: EpisodeSplit,
    config: TransferConfig,
    max_seq_length: int = 128,
    seed: int = 2021,
    probe_prompt_override: torch.Tensor | None = None,
    ref_classifier_override: tuple[torch.Tensor, dict[int, int]] | None = None,
) -> GradientExtractionResult:
    """Extract per-relation gradients g_i on identical cloned P^probe and fixed support classifier."""
    rng_before = capture_rng_state()
    try:
        base_prompt = (
            probe_prompt_override.detach().clone().to(device=model.device, dtype=torch.float32)
            if probe_prompt_override is not None
            else build_probe_prompt_snapshot(model, episode, config, max_seq_length=max_seq_length, seed=seed)
        )
        if ref_classifier_override is not None:
            ref_classifier, rel_to_slot = ref_classifier_override
        else:
            ref_classifier, rel_to_slot = build_support_reference_classifier(
                model=model,
                episode=episode,
                probe_prompt=base_prompt,
                max_seq_length=max_seq_length,
            )

        gradients: dict[int, np.ndarray] = {}
        gradient_tensors: dict[int, torch.Tensor] = {}
        grad_norms: dict[int, float] = {}
        valid_flags: dict[int, bool] = {}
        invalid_reasons: dict[int, str] = {}
        support_losses: dict[int, float] = {}
        rel_names: list[str] = []

        model.query_encoder.eval()
        for rel_id in episode.relation_ids:
            samples = episode.support_by_rel[rel_id]
            rel_names.append(samples[0].relation_name if samples else f"rel_{rel_id}")
            p_var = base_prompt.detach().clone().requires_grad_(True)
            loss = compute_multiclass_probe_loss(
                model=model,
                samples=samples,
                probe_prompt=p_var,
                ref_classifier=ref_classifier,
                rel_to_slot=rel_to_slot,
                max_seq_length=max_seq_length,
                scale=float(config.classifier_scale),
            )
            loss.backward()
            assert p_var.grad is not None
            g_cpu = p_var.grad.detach().cpu().clone()
            g_flat = g_cpu.numpy().astype(np.float32).reshape(-1)
            support_losses[rel_id] = float(loss.detach().cpu().item())

            if np.isnan(g_flat).any() or np.isinf(g_flat).any():
                grad_norms[rel_id] = float("nan")
                valid_flags[rel_id] = False
                invalid_reasons[rel_id] = "nan_or_inf_gradient"
            else:
                norm_val = float(np.linalg.norm(g_flat))
                grad_norms[rel_id] = norm_val
                if norm_val < float(config.zero_grad_threshold):
                    valid_flags[rel_id] = False
                    invalid_reasons[rel_id] = "zero_or_near_zero_gradient"
                else:
                    valid_flags[rel_id] = True
                    invalid_reasons[rel_id] = ""
            gradients[rel_id] = g_flat
            gradient_tensors[rel_id] = g_cpu

        return GradientExtractionResult(
            relation_ids=list(episode.relation_ids),
            relation_names=rel_names,
            gradients=gradients,
            gradient_tensors=gradient_tensors,
            grad_norms=grad_norms,
            valid_flags=valid_flags,
            invalid_reasons=invalid_reasons,
            support_losses=support_losses,
            probe_reference_mode=config.probe_reference_mode,
            probe_shape=(int(base_prompt.size(0)), int(base_prompt.size(1))),
        )
    finally:
        restore_rng_state(rng_before)


def compute_gradient_cosine_matrix(
    relation_ids: list[int],
    gradients: dict[int, np.ndarray],
    zero_grad_threshold: float = 1e-10,
) -> tuple[np.ndarray, dict[int, float], dict[int, bool], dict[int, str]]:
    """Compute symmetric gradient cosine matrix A_ij; invalid gradients produce NaN (never 0.0)."""
    n = len(relation_ids)
    mat = np.full((n, n), np.nan, dtype=np.float64)
    norms: dict[int, float] = {}
    valid: dict[int, bool] = {}
    reasons: dict[int, str] = {}

    vecs: list[np.ndarray | None] = []
    for rel_id in relation_ids:
        g = np.asarray(gradients[rel_id], dtype=np.float64).reshape(-1)
        if np.isnan(g).any() or np.isinf(g).any():
            norms[rel_id] = float("nan")
            valid[rel_id] = False
            reasons[rel_id] = "nan_or_inf_gradient"
            vecs.append(None)
        else:
            nm = float(np.linalg.norm(g))
            norms[rel_id] = nm
            if nm < float(zero_grad_threshold):
                valid[rel_id] = False
                reasons[rel_id] = "zero_or_near_zero_gradient"
                vecs.append(None)
            else:
                valid[rel_id] = True
                reasons[rel_id] = ""
                vecs.append(g / (nm + 1e-12))

    for i in range(n):
        if vecs[i] is None:
            continue
        mat[i, i] = 1.0
        for j in range(i + 1, n):
            if vecs[j] is None:
                continue
            val = float(np.clip(np.dot(vecs[i], vecs[j]), -1.0, 1.0))
            mat[i, j] = val
            mat[j, i] = val

    return mat, norms, valid, reasons
