"""TDD tests for M8.1 Directional Lookahead, Diagnostics, Artifacts, and Warmup Mode."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.dynatree_cre import DynaTreeConfig, DynaTreeCREModel, build_synthetic_task_stream
from src.dynatree_cre.prototype_bank import l2_normalize_np
from src.dynatree_cre.transfer.diagnostics import run_m8_1_gradient_diagnostics
from src.dynatree_cre.transfer.directional_lookahead import (
    compute_directional_lookahead_from_gradients,
)


def _tiny_config(tmp_path: Path, ref_mode: str = "init_snapshot") -> DynaTreeConfig:
    cfg = DynaTreeConfig()
    cfg.prototype.encoder = "synthetic_tiny"
    cfg.training.device = "cpu"
    cfg.prompt.length = 4
    cfg.experiment.seed = 2021
    cfg.experiment.output_dir = str(tmp_path / "run")
    cfg.transfer.enabled = True
    cfg.transfer.gradient_diagnostic_enabled = True
    cfg.transfer.probe_reference_mode = ref_mode
    cfg.transfer.probe_warmup_epochs = 2
    cfg.transfer.lookahead_eta = 0.1
    return cfg


def test_directional_lookahead_asymmetric_synthetic_case_and_correct_sign() -> None:
    """Verify D_{i->j} can be asymmetric (D_{0->1} != D_{1->0}) and carries exact sign."""
    # Construct a quadratic / linear objective on parameter p_probe [2]:
    # L_0(p) = 0.5 * (p[0] - 2.0)^2 + 0.05 * (p[1])^2  -> steep gradient along dim 0 (-2.0)
    # L_1(p) = 0.5 * (p[0] - 1.0)^2 + 2.0 * (p[1] - 3.0)^2 -> taking step -eta*g_0 helps p[0] slightly toward 1.0,
    # whereas taking step -eta*g_1 moves p[1] sharply by +12.0 away from 0, hurting L_0 on dim 1!
    p_probe = torch.zeros(2, dtype=torch.float32, requires_grad=True)

    def loss_fn_0(p: torch.Tensor) -> torch.Tensor:
        return 0.5 * (p[0] - 2.0) ** 2 + 2.5 * (p[1] - 0.0) ** 2

    def loss_fn_1(p: torch.Tensor) -> torch.Tensor:
        return 0.5 * (p[0] - 1.0) ** 2 + 0.5 * (p[1] - 3.0) ** 2

    grads = {}
    for idx, fn in enumerate((loss_fn_0, loss_fn_1)):
        p_clone = p_probe.detach().clone().requires_grad_(True)
        val = fn(p_clone)
        val.backward()
        assert p_clone.grad is not None
        grads[idx] = p_clone.grad.detach().clone()

    d_mat, asym_mat = compute_directional_lookahead_from_gradients(
        relation_ids=[0, 1],
        probe_prompt=p_probe.detach(),
        grad_tensors=grads,
        valid_flags={0: True, 1: True},
        eval_loss_fn=lambda rid, prompt_t: float((loss_fn_0 if rid == 0 else loss_fn_1)(prompt_t).item()),
        eta=0.1,
        step_mode="raw",
    )

    assert d_mat.shape == (2, 2)
    # Moving along g_0=(-2, 0) reduces p[0] error for loss_1 -> positive transfer 0 -> 1
    assert d_mat[0, 1] > 0.0
    # Moving along g_1=(-1, -3) increases p[1] away from 0 where loss_0 has heavy weight 2.5 -> negative 1 -> 0
    assert d_mat[1, 0] < 0.0
    # Strictly asymmetric
    assert abs(float(asym_mat[0, 1])) > 0.04
    assert np.isclose(asym_mat[0, 1], -asym_mat[1, 0], atol=1e-6)


def test_full_m8_1_diagnostic_artifacts_and_no_historical_access(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path, ref_mode="warmup_snapshot")
    model = DynaTreeCREModel(cfg, local_files_only=True)
    # Build ONLY T1 synthetic stream (verify works strictly on T1 without future/historical access)
    stream = build_synthetic_task_stream(num_tasks=1, relations_per_task=4, train_shot=5, test_shot=4)
    task0 = stream.tasks[0]

    # Build raw & centered prototypes strictly from task0 train samples
    by_rel = {r: [] for r in task0.relations}
    for s in task0.train_samples:
        batch_ids = model.query_encoder.tokenizer([s.marked_text], return_tensors="pt")
        # Quick dummy L2 vector via prototype bank register helper
        by_rel[s.relation_id].append(
            torch.from_numpy(l2_normalize_np(np.random.RandomState(s.relation_id * 17 + len(by_rel[s.relation_id])).randn(model.rep_dim)))
            .unsqueeze(0)
        )
    rel_tensors = {r: torch.cat(v, dim=0) for r, v in by_rel.items()}
    model.prototype_bank.register_task_prototypes(
        relation_queries=rel_tensors,
        task_id=0,
        relation_names={r: n for r, n in zip(task0.relations, task0.relation_names)},
    )

    frozen_before = model.snapshot_frozen_state()
    diag_dir = tmp_path / "gradient_diagnostics"
    report = run_m8_1_gradient_diagnostics(
        model=model,
        task=task0,
        transfer_cfg=cfg.transfer,
        max_seq_length=cfg.prototype.max_seq_length,
        seed=cfg.experiment.seed,
        output_dir=diag_dir,
        save_figures=True,
    )

    model.assert_frozen_unchanged(frozen_before)
    assert report.probe_reference_mode == "warmup_snapshot"
    assert report.raw_cosine_matrix.shape == (4, 4)
    assert report.centered_cosine_matrix.shape == (4, 4)
    assert report.gradient_cosine_matrix.shape == (4, 4)
    assert report.directional_transfer_matrix.shape == (4, 4)

    for fname in (
        "raw_cosine.csv",
        "centered_cosine.csv",
        "gradient_cosine.csv",
        "directional_transfer.csv",
        "gradient_norms.json",
        "correlation_metrics.json",
        "conflict_pairs.json",
    ):
        assert (diag_dir / fname).exists(), f"Missing M8.1 diagnostic artifact: {fname}"

    corr = json.loads((diag_dir / "correlation_metrics.json").read_text(encoding="utf-8"))
    assert "raw_vs_gradient_cosine" in corr
    assert "centered_vs_gradient_cosine" in corr
    assert "gradient_conflict_ratio" in corr
    assert "non_independence_note" in corr

    norms_json = json.loads((diag_dir / "gradient_norms.json").read_text(encoding="utf-8"))
    assert len(norms_json["per_relation"]) == 4
