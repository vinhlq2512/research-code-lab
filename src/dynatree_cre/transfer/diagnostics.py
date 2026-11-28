"""M8.1 Gradient Affinity Diagnostics Orchestrator and Artifact Writer."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from src.data.protocol_v1_loader import ProtocolV1Task, collate_samples_for_bert
from src.dynatree_cre.checkpoint import capture_rng_state, restore_rng_state
from src.dynatree_cre.config import TransferConfig
from src.dynatree_cre.prototype_bank import l2_normalize_np
from src.dynatree_cre.transfer.directional_lookahead import compute_directional_lookahead_matrix
from src.dynatree_cre.transfer.episode_builder import build_current_task_episode_folds
from src.dynatree_cre.transfer.gradient_affinity import (
    build_probe_prompt_snapshot,
    build_support_reference_classifier,
    compute_gradient_cosine_matrix,
    extract_probe_gradients,
)
from src.dynatree_cre.transfer.types import EpisodeSplit, GradientAffinityReport


def _write_matrix_csv(path: Path, labels: list[str], mat: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["relation"] + labels)
        for row_lbl, row in zip(labels, mat.tolist()):
            fmt = [("" if (v is None or not np.isfinite(v)) else f"{float(v):.6f}") for v in row]
            writer.writerow([row_lbl] + fmt)


@torch.no_grad()
def _compute_semantic_matrices(
    model: Any,
    episode: EpisodeSplit,
    max_seq_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw_cosine and t1_centered_cosine matrices over current-task relations."""
    rel_ids = episode.relation_ids
    raw_vecs: list[np.ndarray] = []
    centered_vecs: list[np.ndarray] = []

    use_bank = all(r in model.prototype_bank.prototypes for r in rel_ids)
    if use_bank:
        for r in rel_ids:
            p = model.prototype_bank.prototypes[r]
            raw_vecs.append(l2_normalize_np(p.raw_prototype_vector))
            centered_vecs.append(l2_normalize_np(p.prototype_vector))
    else:
        for r in rel_ids:
            samples = episode.support_by_rel[r]
            batch = collate_samples_for_bert(
                samples,
                tokenizer=model.query_encoder.tokenizer,
                device=model.device,
                max_seq_length=max_seq_length,
            )
            q = model.encode_stationary_queries(
                batch["input_ids"],
                batch["attention_mask"],
                batch["e1_indices"],
                batch["e2_indices"],
            )
            raw_vec = l2_normalize_np(q.mean(dim=0).detach().cpu().numpy())
            raw_vecs.append(raw_vec)

        anchor = (
            model.prototype_bank.anchor_mean
            if model.prototype_bank.anchor_mean is not None
            else np.mean(np.stack(raw_vecs, axis=0), axis=0)
        )
        for rv in raw_vecs:
            diff = rv - anchor
            if float(np.linalg.norm(diff)) < 1e-8:
                centered_vecs.append(rv.copy())
            else:
                centered_vecs.append(l2_normalize_np(diff))

    raw_mat = np.stack(raw_vecs, axis=0)
    cen_mat = np.stack(centered_vecs, axis=0)
    raw_cos = np.clip(raw_mat @ raw_mat.T, -1.0, 1.0)
    cen_cos = np.clip(cen_mat @ cen_mat.T, -1.0, 1.0)
    return raw_cos, cen_cos


def _pair_correlation(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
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


def _analyze_correlations_and_conflicts(
    relation_ids: list[int],
    relation_names: list[str],
    raw_cos: np.ndarray,
    cen_cos: np.ndarray,
    grad_cos: np.ndarray,
    dir_mat: np.ndarray,
    asym_mat: np.ndarray,
    top_n: int = 10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    n = len(relation_ids)
    triu = np.triu_indices(n, k=1)
    offdiag = ~np.eye(n, dtype=bool)

    grad_upper = grad_cos[triu]
    valid_grad_upper = grad_upper[np.isfinite(grad_upper)]
    conflict_ratio = (
        float(np.mean(valid_grad_upper < 0.0)) if valid_grad_upper.size > 0 else None
    )

    dir_off = dir_mat[offdiag]
    asym_off = asym_mat[triu]
    valid_asym = asym_off[np.isfinite(asym_off)]

    correlations = {
        "raw_vs_gradient_cosine": _pair_correlation(raw_cos[triu], grad_cos[triu]),
        "centered_vs_gradient_cosine": _pair_correlation(cen_cos[triu], grad_cos[triu]),
        "raw_vs_directional_transfer": _pair_correlation(raw_cos[offdiag], dir_off),
        "centered_vs_directional_transfer": _pair_correlation(cen_cos[offdiag], dir_off),
        "gradient_vs_directional_transfer": _pair_correlation(grad_cos[offdiag], dir_off),
        "gradient_conflict_ratio": conflict_ratio,
        "mean_abs_directional_asymmetry": (
            float(np.mean(np.abs(valid_asym))) if valid_asym.size > 0 else None
        ),
        "max_abs_directional_asymmetry": (
            float(np.max(np.abs(valid_asym))) if valid_asym.size > 0 else None
        ),
        "non_independence_note": (
            "Pairwise relation entries share source/target nodes and are NOT statistically independent; "
            "treat correlation magnitudes as structural diagnostics, not independent experimental runs."
        ),
    }

    sym_pairs: list[dict[str, Any]] = []
    for i, j in zip(triu[0].tolist(), triu[1].tolist()):
        gc = grad_cos[i, j]
        if not np.isfinite(gc):
            continue
        sym_pairs.append(
            {
                "rel_i": int(relation_ids[i]),
                "name_i": relation_names[i],
                "rel_j": int(relation_ids[j]),
                "name_j": relation_names[j],
                "raw_cosine": float(raw_cos[i, j]),
                "centered_cosine": float(cen_cos[i, j]),
                "gradient_cosine": float(gc),
                "disagreement_cen_minus_grad": float(cen_cos[i, j] - gc),
                "directional_i_to_j": float(dir_mat[i, j]) if np.isfinite(dir_mat[i, j]) else None,
                "directional_j_to_i": float(dir_mat[j, i]) if np.isfinite(dir_mat[j, i]) else None,
            }
        )

    high_sem_neg_grad = sorted(
        [p for p in sym_pairs if p["gradient_cosine"] < 0.0],
        key=lambda p: p["centered_cosine"] - p["gradient_cosine"],
        reverse=True,
    )[:top_n]
    low_sem_pos_grad = sorted(
        [p for p in sym_pairs if p["gradient_cosine"] > 0.0],
        key=lambda p: p["gradient_cosine"] - p["centered_cosine"],
        reverse=True,
    )[:top_n]
    largest_disagreements = sorted(
        sym_pairs,
        key=lambda p: abs(p["disagreement_cen_minus_grad"]),
        reverse=True,
    )[:top_n]

    asym_pairs: list[dict[str, Any]] = []
    for i, j in zip(triu[0].tolist(), triu[1].tolist()):
        if not np.isfinite(asym_mat[i, j]):
            continue
        asym_pairs.append(
            {
                "rel_i": int(relation_ids[i]),
                "name_i": relation_names[i],
                "rel_j": int(relation_ids[j]),
                "name_j": relation_names[j],
                "d_i_to_j": float(dir_mat[i, j]),
                "d_j_to_i": float(dir_mat[j, i]),
                "asymmetry": float(asym_mat[i, j]),
            }
        )
    asym_pairs.sort(key=lambda p: abs(p["asymmetry"]), reverse=True)

    conflicts = {
        "high_semantic_negative_gradient": high_sem_neg_grad,
        "low_semantic_positive_gradient": low_sem_pos_grad,
        "largest_disagreements": largest_disagreements,
        "top_directional_asymmetries": asym_pairs[:top_n],
    }
    return correlations, conflicts


def _save_diagnostic_figures(report: GradientAffinityReport, fig_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig_dir.mkdir(parents=True, exist_ok=True)
    n = len(report.relation_ids)
    triu = np.triu_indices(n, k=1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    panels = [
        ("Centered Cosine", report.centered_cosine_matrix, "coolwarm", (-1.0, 1.0)),
        ("Gradient Cosine A_ij", report.gradient_cosine_matrix, "coolwarm", (-1.0, 1.0)),
        ("Directional Lookahead D_{i->j}", report.directional_transfer_matrix, "RdBu", None),
    ]
    for ax, (title, mat, cmap, vlim) in zip(axes, panels):
        kwargs: dict[str, Any] = {"cmap": cmap}
        if vlim is not None:
            kwargs["vmin"], kwargs["vmax"] = vlim
        im = ax.imshow(mat, **kwargs)
        ax.set_title(title)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([str(r) for r in report.relation_ids], rotation=45, fontsize=8)
        ax.set_yticklabels([str(r) for r in report.relation_ids], fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_dir / "heatmaps_comparison.png", dpi=150)
    plt.close(fig)

    x = report.centered_cosine_matrix[triu]
    y = report.gradient_cosine_matrix[triu]
    mask = np.isfinite(x) & np.isfinite(y)
    if np.any(mask):
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.scatter(x[mask], y[mask], alpha=0.8)
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
        ax.set_xlabel("T1-Centered Semantic Cosine")
        ax.set_ylabel("Gradient Cosine Alignment A_ij")
        ax.set_title(f"Semantic vs Gradient Alignment (T{report.task_id + 1})")
        fig.tight_layout()
        fig.savefig(fig_dir / "semantic_vs_gradient_scatter.png", dpi=150)
        plt.close(fig)


def run_m8_1_gradient_diagnostics(
    model: Any,
    task: ProtocolV1Task,
    transfer_cfg: TransferConfig,
    max_seq_length: int = 128,
    seed: int = 2021,
    output_dir: str | Path | None = None,
    save_figures: bool = True,
) -> GradientAffinityReport:
    """Execute full M8.1 diagnostic on current task cleanly without touching main model state."""
    rng_before = capture_rng_state()
    try:
        episodes = build_current_task_episode_folds(
            task=task,
            support_shots=transfer_cfg.gradient_support_shots,
            query_shots=transfer_cfg.gradient_query_shots,
            num_folds=1,
            seed=seed,
        )
        episode = episodes[0]

        probe_prompt = build_probe_prompt_snapshot(
            model=model,
            episode=episode,
            config=transfer_cfg,
            max_seq_length=max_seq_length,
            seed=seed,
        )
        ref_classifier, rel_to_slot = build_support_reference_classifier(
            model=model,
            episode=episode,
            probe_prompt=probe_prompt,
            max_seq_length=max_seq_length,
        )
        grad_res = extract_probe_gradients(
            model=model,
            episode=episode,
            config=transfer_cfg,
            max_seq_length=max_seq_length,
            seed=seed,
            probe_prompt_override=probe_prompt,
            ref_classifier_override=(ref_classifier, rel_to_slot),
        )
        grad_cos, norms, valid, reasons = compute_gradient_cosine_matrix(
            relation_ids=grad_res.relation_ids,
            gradients=grad_res.gradients,
            zero_grad_threshold=float(transfer_cfg.zero_grad_threshold),
        )
        dir_mat, asym_mat = compute_directional_lookahead_matrix(
            model=model,
            episode=episode,
            probe_prompt=probe_prompt,
            ref_classifier=ref_classifier,
            rel_to_slot=rel_to_slot,
            grad_result=grad_res,
            config=transfer_cfg,
            max_seq_length=max_seq_length,
        )
        raw_cos, cen_cos = _compute_semantic_matrices(model, episode, max_seq_length=max_seq_length)

        correlations, conflicts = _analyze_correlations_and_conflicts(
            relation_ids=grad_res.relation_ids,
            relation_names=grad_res.relation_names,
            raw_cos=raw_cos,
            cen_cos=cen_cos,
            grad_cos=grad_cos,
            dir_mat=dir_mat,
            asym_mat=asym_mat,
        )

        report = GradientAffinityReport(
            task_id=int(task.task_id),
            relation_ids=grad_res.relation_ids,
            relation_names=grad_res.relation_names,
            raw_cosine_matrix=raw_cos,
            centered_cosine_matrix=cen_cos,
            gradient_cosine_matrix=grad_cos,
            directional_transfer_matrix=dir_mat,
            asymmetry_matrix=asym_mat,
            grad_norms=norms,
            valid_flags=valid,
            invalid_reasons=reasons,
            correlation_metrics=correlations,
            conflict_pairs=conflicts,
            probe_reference_mode=transfer_cfg.probe_reference_mode,
            lookahead_step_mode=transfer_cfg.lookahead_step_mode,
            lookahead_eta=float(transfer_cfg.lookahead_eta),
        )

        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            labels = [f"{r}:{name}" for r, name in zip(report.relation_ids, report.relation_names)]
            _write_matrix_csv(out_path / "raw_cosine.csv", labels, report.raw_cosine_matrix)
            _write_matrix_csv(out_path / "centered_cosine.csv", labels, report.centered_cosine_matrix)
            _write_matrix_csv(out_path / "gradient_cosine.csv", labels, report.gradient_cosine_matrix)
            _write_matrix_csv(out_path / "directional_transfer.csv", labels, report.directional_transfer_matrix)

            norms_payload = {
                "task_id": int(task.task_id),
                "probe_reference_mode": transfer_cfg.probe_reference_mode,
                "zero_grad_threshold": float(transfer_cfg.zero_grad_threshold),
                "num_valid": int(sum(1 for v in valid.values() if v)),
                "num_invalid": int(sum(1 for v in valid.values() if not v)),
                "per_relation": [
                    {
                        "relation_id": int(r),
                        "relation_name": nm,
                        "grad_norm": None if not np.isfinite(norms[r]) else float(norms[r]),
                        "valid": bool(valid[r]),
                        "invalid_reason": reasons[r],
                        "support_loss": float(grad_res.support_losses[r]),
                    }
                    for r, nm in zip(report.relation_ids, report.relation_names)
                ],
            }
            (out_path / "gradient_norms.json").write_text(
                json.dumps(norms_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (out_path / "correlation_metrics.json").write_text(
                json.dumps(correlations, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (out_path / "conflict_pairs.json").write_text(
                json.dumps(conflicts, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if save_figures:
                _save_diagnostic_figures(report, out_path / "figures")

        return report
    finally:
        restore_rng_state(rng_before)
