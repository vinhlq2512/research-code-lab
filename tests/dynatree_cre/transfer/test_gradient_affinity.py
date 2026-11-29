"""TDD tests for M8.1 Gradient Affinity (symmetry, diagonal, zero-grad, NaN, determinism, isolation)."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dynatree_cre import DynaTreeConfig, DynaTreeCREModel, build_synthetic_task_stream
from src.dynatree_cre.transfer.episode_builder import build_current_task_episode_folds
from src.dynatree_cre.transfer.gradient_affinity import (
    compute_gradient_cosine_matrix,
    extract_probe_gradients,
)


def _tiny_config(tmp_path: Path, seed: int = 2021) -> DynaTreeConfig:
    cfg = DynaTreeConfig()
    cfg.prototype.encoder = "synthetic_tiny"
    cfg.training.device = "cpu"
    cfg.prompt.length = 4
    cfg.experiment.seed = seed
    cfg.experiment.output_dir = str(tmp_path / "run")
    cfg.transfer.enabled = True
    cfg.transfer.gradient_diagnostic_enabled = True
    cfg.transfer.probe_reference_mode = "init_snapshot"
    return cfg


def test_gradient_cosine_symmetry_diagonal_and_zero_nan_handling() -> None:
    rel_ids = [1, 2, 3, 4]
    g1 = np.array([1.0, 2.0, 0.0, -1.0], dtype=np.float32)
    g2 = np.array([2.0, 4.0, 0.0, -2.0], dtype=np.float32)  # collinear (+1.0)
    g3 = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)  # zero gradient -> invalid!
    g4 = np.array([1.0, float("nan"), 0.0, 0.0], dtype=np.float32)  # NaN -> invalid!

    mat, norms, valid, reasons = compute_gradient_cosine_matrix(
        relation_ids=rel_ids,
        gradients={1: g1, 2: g2, 3: g3, 4: g4},
        zero_grad_threshold=1e-8,
    )

    assert mat.shape == (4, 4)
    assert valid[1] and valid[2]
    assert not valid[3] and "zero" in reasons[3].lower()
    assert not valid[4] and "nan" in reasons[4].lower()

    # Valid diagonal must be 1.0; symmetric valid pairs must match
    assert math.isclose(float(mat[0, 0]), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(mat[1, 1]), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(mat[0, 1]), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(mat[0, 1]), float(mat[1, 0]), rel_tol=1e-7, abs_tol=1e-7)

    # Zero-gradient / NaN rows & columns must be NaN (never silently treated as 0.0 neutral)
    assert np.isnan(mat[2, 0]) and np.isnan(mat[0, 2]) and np.isnan(mat[2, 2])
    assert np.isnan(mat[3, 0]) and np.isnan(mat[0, 3]) and np.isnan(mat[3, 3])
    assert norms[3] == 0.0


def test_episode_split_disjointness_and_no_rng_mutation(tmp_path: Path) -> None:
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=4, train_shot=5, test_shot=4)
    task0 = stream.tasks[0]

    random.seed(999)
    before_py = random.getstate()
    np.random.seed(999)
    before_np = np.random.get_state()

    folds = build_current_task_episode_folds(task0, support_shots=3, query_shots=2, num_folds=3, seed=2021)
    assert random.getstate() == before_py
    assert np.array_equal(np.random.get_state()[1], before_np[1])
    assert len(folds) == 3

    for fold in folds:
        for rel_id in task0.relations:
            sup = fold.support_by_rel[rel_id]
            qry = fold.query_by_rel[rel_id]
            assert len(sup) == 3
            assert len(qry) == 2
            sup_ids = {id(s) for s in sup}
            qry_ids = {id(s) for s in qry}
            assert sup_ids.isdisjoint(qry_ids)


def test_extract_probe_gradients_determinism_frozen_state_and_cleanup(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path, seed=2021)
    model = DynaTreeCREModel(cfg, local_files_only=True)
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=4, train_shot=5, test_shot=4)
    task0 = stream.tasks[0]

    # Set up root_prompt on prompt_bank (as T1 would) without changing official training state afterwards
    root_before = model.prompt_bank.root_prompt.detach().clone()
    frozen_before = model.snapshot_frozen_state()
    param_count_before = sum(1 for _ in model.named_parameters())

    fold = build_current_task_episode_folds(task0, support_shots=3, query_shots=2, num_folds=1, seed=2021)[0]

    res1 = extract_probe_gradients(
        model=model,
        episode=fold,
        config=cfg.transfer,
        max_seq_length=cfg.prototype.max_seq_length,
        seed=cfg.experiment.seed,
    )
    res2 = extract_probe_gradients(
        model=model,
        episode=fold,
        config=cfg.transfer,
        max_seq_length=cfg.prototype.max_seq_length,
        seed=cfg.experiment.seed,
    )

    # Determinism
    assert res1.relation_ids == res2.relation_ids
    for r in res1.relation_ids:
        assert np.allclose(res1.gradients[r], res2.gradients[r], atol=1e-6)
        assert res1.valid_flags[r]
        assert res1.grad_norms[r] > 0.0

    # Symmetry check on extracted real-forward gradients
    mat, _, _, _ = compute_gradient_cosine_matrix(res1.relation_ids, res1.gradients, cfg.transfer.zero_grad_threshold)
    assert np.allclose(mat, mat.T, atol=1e-6)
    assert np.allclose(np.diag(mat), 1.0, atol=1e-6)

    # Frozen model & root_prompt unchanged, no stray params or grads
    model.assert_frozen_unchanged(frozen_before)
    assert torch.equal(model.prompt_bank.root_prompt.detach(), root_before)
    assert sum(1 for _ in model.named_parameters()) == param_count_before
    for name, p in model.named_parameters():
        assert p.grad is None, f"Unexpected gradient retained on main model param {name}"


def test_m8_1_yaml_config_and_no_historical_pair_retention() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    yaml_path = repo_root / "configs/ta_dynatree_cre/ta_g1_g2_gradient_diagnostic_fewrel_t1_seed2021.yaml"
    cfg = DynaTreeConfig.from_yaml(yaml_path)
    assert cfg.transfer.enabled is True
    assert cfg.transfer.gradient_diagnostic_enabled is True
    assert cfg.transfer.retain_historical_pairs is False
    assert cfg.memory.exemplar_budget == 0

    with pytest.raises(ValueError, match="forbids retaining historical transfer pairs"):
        cfg.transfer.retain_historical_pairs = True
        cfg.validate()

