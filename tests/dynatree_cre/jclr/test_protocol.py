"""TDD tests U16, U19: Track B loader normalization, data access guard, and continual metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.dynatree_cre.jclr.data_track_b import build_synthetic_track_b_stream, load_track_b_stream
from src.dynatree_cre.jclr.metrics import JCLRMetricsTracker, compute_classification_calibration


def test_u16_track_b_data_access_guard_and_marker_normalization(tmp_path: Path) -> None:
    # Build tiny synthetic Track B stream with spy guard
    stream = build_synthetic_track_b_stream(num_tasks=3, rels_per_task=2, train_per_rel=8, val_per_rel=3, test_per_rel=4)
    assert stream.num_tasks == 3

    # Opening task 1 train/val is allowed; accessing task 2 (future) or task 0 train while on task 1 is forbidden
    stream.set_active_task(1)
    t1_data = stream.get_train_split(1)
    assert len(t1_data) == 16
    assert len(stream.get_val_split(1)) == 6
    with pytest.raises(PermissionError, match="Data access violation"):
        stream.get_train_split(0)
    with pytest.raises(PermissionError, match="Data access violation"):
        stream.get_train_split(2)
    with pytest.raises(PermissionError, match="Data access violation"):
        stream.get_val_split(0)

    # Evaluator read-only test access allowed only for seen tasks j <= active_task
    assert len(stream.get_eval_test_split(0)) == 8
    assert len(stream.get_eval_test_split(1)) == 8
    with pytest.raises(PermissionError, match="future task"):
        stream.get_eval_test_split(2)

    # Verify WAVE-style [E11]..[E22] normalization on tiny mock JSON file
    mock_json = {
        "rA": [{"relation": "rA", "tokens": ["Alice", "[E11]", "Bob", "[E12]", "visited", "[E21]", "Paris", "[E22]", "."]} for _ in range(12)],
        "rB": [{"relation": "rB", "tokens": ["[E21]", "Rome", "[E22]", "in", "[E11]", "Italy", "[E12]"]} for _ in range(12)],
    }
    data_p = tmp_path / "mock_wave.json"
    rel_p = tmp_path / "id2rel.json"
    data_p.write_text(json.dumps(mock_json))
    rel_p.write_text(json.dumps(["rA", "rB"]))
    loaded = load_track_b_stream(
        dataset="fewrel",
        data_file=data_p,
        relation_file=rel_p,
        num_tasks=2,
        rels_per_task=1,
        train_shot=6,
        val_shot=3,
        test_shot=3,
        seed=2021,
    )
    loaded.set_active_task(0)
    samp = loaded.get_train_split(0)[0]
    assert "[E1]" in samp.marked_text and "[/E1]" in samp.marked_text
    assert "[E2]" in samp.marked_text and "[/E2]" in samp.marked_text
    assert "[E11]" not in samp.marked_text


def test_u19_triangular_matrix_aia_negative_forgetting_and_calibration() -> None:
    tracker = JCLRMetricsTracker(num_tasks=3)
    # Stage 0: T0=0.80 (n=10)
    tracker.record_stage(0, task_accs={0: 0.80}, task_counts={0: 10})
    # Stage 1: T0=0.70 (n=10), T1=0.90 (n=20)
    tracker.record_stage(1, task_accs={0: 0.70, 1: 0.90}, task_counts={0: 10, 1: 20})
    # Stage 2: T0 improves back to 0.75 vs max 0.80 (+0.05 forget), T1 improves 0.95 vs max 0.90 (-0.05 negative forgetting!)
    tracker.record_stage(2, task_accs={0: 0.75, 1: 0.95, 2: 0.60}, task_counts={0: 10, 1: 20, 2: 10})

    summary = tracker.summary()
    mat = summary["accuracy_matrix"]
    assert mat[0][1] is None and mat[0][2] is None and mat[1][2] is None
    assert summary["macro_a"][0] == pytest.approx(0.80)
    assert summary["macro_a"][1] == pytest.approx(0.80)
    assert summary["micro_a"][1] == pytest.approx((0.70 * 10 + 0.90 * 20) / 30)
    assert summary["macro_a"][2] == pytest.approx((0.75 + 0.95 + 0.60) / 3)
    assert summary["final_macro"] == pytest.approx((0.75 + 0.95 + 0.60) / 3)
    assert summary["aia"] == pytest.approx((0.80 + 0.80 + (0.75 + 0.95 + 0.60) / 3) / 3)
    assert summary["forgetting"][0] is None
    # Verify negative forgetting is NOT clipped: at T2, F_2 = mean([(0.80-0.75), (0.90-0.95)]) = 0.0
    assert summary["forgetting"][2] == pytest.approx(0.0)
    tracker2 = JCLRMetricsTracker(num_tasks=2)
    tracker2.record_stage(0, {0: 0.60}, {0: 10})
    tracker2.record_stage(1, {0: 0.80, 1: 0.70}, {0: 10, 1: 10})
    assert tracker2.summary()["forgetting"][1] == pytest.approx(-0.20)

    logits = torch.tensor([[3.0, 0.0], [0.0, 3.0], [1.0, 2.0]])
    y = torch.tensor([0, 1, 0])
    cal = compute_classification_calibration(logits, y, n_bins=5)
    assert cal["nll"] > 0.0 and 0.0 <= cal["ece"] <= 1.0
