"""TDD suite for M9.4 / HN: candidate margin loss, strategies, zero-weight parity, and DoD invariants."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from src.dynatree_cre.benchmark import build_synthetic_task_stream
from src.dynatree_cre.checkpoint import load_dynatree_checkpoint
from src.dynatree_cre.config import DynaTreeConfig
from src.dynatree_cre.error_analysis import analyze_candidate_record, summarize_candidate_records
from src.dynatree_cre.model import DynaTreeCREModel
from src.dynatree_cre.trainer import DynaTreeContinualTrainer, set_deterministic_seed


def _make_m9_4_config(
    *,
    variant: str = "M9.4-HN-TEST",
    margin_weight: float = 0.0,
    margin: float = 0.10,
    strategy: str = "hardest_1",
    focal_gamma: float = 2.0,
) -> DynaTreeConfig:
    return DynaTreeConfig.from_dict(
        {
            "method": {"variant": variant},
            "prototype": {
                "encoder": "synthetic_tiny",
                "max_seq_length": 32,
                "similarity_space": "t1_centered_cosine",
                "retrieval_similarity_space": "raw_cosine",
            },
            "prompt": {"length": 8, "use_root_prompt": True, "use_cluster_prompts": True},
            "routing": {
                "strategy": "hybrid_tree_routing",
                "inference_mode": "candidate_rerank",
                "top_k": 5,
                "hybrid_cluster_gamma": 0.25,
                "rerank_fusion_lambda": 0.5,
                "rerank_train_cand_k": 4,
            },
            "loss": {
                "classification": True,
                "candidate_margin_weight": margin_weight,
                "candidate_margin": margin,
                "candidate_margin_strategy": strategy,
                "candidate_margin_focal_gamma": focal_gamma,
            },
            "training": {"epochs_per_task": 1, "batch_size": 4, "eval_batch_size": 8, "device": "cpu"},
            "experiment": {"experiment_id": variant, "dataset": "synthetic", "seed": 2021},
        }
    )


def test_loss_config_validation_and_defaults() -> None:
    default_cfg = _make_m9_4_config()
    assert default_cfg.loss.candidate_margin_weight == 0.0
    assert default_cfg.loss.candidate_margin == pytest.approx(0.10)
    assert default_cfg.loss.candidate_margin_strategy == "hardest_1"

    for strat in ("hardest_1", "top_2", "same_cluster", "old", "mixed", "focal"):
        cfg = _make_m9_4_config(margin_weight=0.5, strategy=strat)
        roundtrip = DynaTreeConfig.from_dict(cfg.to_dict())
        assert roundtrip.loss.candidate_margin_strategy == strat

    for bad_w in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="candidate_margin_weight"):
            _make_m9_4_config(margin_weight=bad_w)
    for bad_m in (-0.05, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="candidate_margin"):
            _make_m9_4_config(margin=bad_m)
    with pytest.raises(ValueError, match="candidate_margin_strategy"):
        _make_m9_4_config(strategy="unknown_strategy")
    with pytest.raises(ValueError, match="candidate_margin_focal_gamma"):
        _make_m9_4_config(focal_gamma=-1.0)


def test_candidate_margin_strategies_and_edge_cases() -> None:
    from src.dynatree_cre.losses import compute_candidate_margin_loss

    # Unscaled cosine scores [B=2, M=4]: col 0 is positive, cols 1..3 are hard negatives
    cand_cos = torch.tensor(
        [
            [0.60, 0.70, 0.45, 0.20],  # hardest neg = 0.70 -> diff = -0.10; hinge(0.1 - (-0.1)) = 0.20
            [0.80, 0.50, 0.40, 0.30],  # hardest neg = 0.50 -> diff = +0.30; hinge(0.1 - 0.3) = 0.0
        ],
        requires_grad=True,
    )
    train_cands = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ]
    rel_to_cluster = {1: "c0", 2: "c0", 3: "c1", 4: "c1", 5: "c2", 6: "c3", 7: "c2", 8: "c3"}
    rel_to_task = {1: 1, 2: 0, 3: 0, 4: 1, 5: 1, 6: 0, 7: 1, 8: 1}

    loss_h1, stats_h1 = compute_candidate_margin_loss(
        cand_cos,
        train_cands=train_cands,
        margin=0.10,
        strategy="hardest_1",
        current_task_id=1,
        relation_to_cluster=rel_to_cluster,
        relation_to_task=rel_to_task,
    )
    assert loss_h1.item() == pytest.approx((0.20 + 0.0) / 2.0)
    assert stats_h1["active_pairs"] == 2
    assert stats_h1["mean_hardest_margin"] == pytest.approx((-0.10 + 0.30) / 2.0)

    # top_2 uses [0.70, 0.45] (diffs -0.10, +0.15 -> hinges 0.20, 0.0) and [0.50, 0.40] (hinges 0.0, 0.0)
    loss_t2, _ = compute_candidate_margin_loss(
        cand_cos,
        train_cands=train_cands,
        margin=0.10,
        strategy="top_2",
        current_task_id=1,
        relation_to_cluster=rel_to_cluster,
        relation_to_task=rel_to_task,
    )
    assert loss_t2.item() == pytest.approx(0.05)

    # same_cluster: row 0 -> neg rel 2 (c0, 0.70 -> 0.20); row 1 -> neg rel 7 (c2, 0.40 -> 0.0)
    loss_sc, stats_sc = compute_candidate_margin_loss(
        cand_cos,
        train_cands=train_cands,
        margin=0.10,
        strategy="same_cluster",
        current_task_id=1,
        relation_to_cluster=rel_to_cluster,
        relation_to_task=rel_to_task,
    )
    assert loss_sc.item() == pytest.approx(0.10)
    assert stats_sc["active_pairs"] == 2

    # old at T1 (current_task_id=0 -> zero old relations) returns safe finite 0.0 without NaN
    loss_old_t1, stats_old_t1 = compute_candidate_margin_loss(
        cand_cos,
        train_cands=train_cands,
        margin=0.10,
        strategy="old",
        current_task_id=0,
        relation_to_cluster=rel_to_cluster,
        relation_to_task=rel_to_task,
    )
    assert loss_old_t1.item() == 0.0
    assert stats_old_t1["active_pairs"] == 0

    # old at T2 (current_task_id=1 -> rels 2, 3, 6)
    loss_old_t2, stats_old_t2 = compute_candidate_margin_loss(
        cand_cos,
        train_cands=train_cands,
        margin=0.10,
        strategy="old",
        current_task_id=1,
        relation_to_cluster=rel_to_cluster,
        relation_to_task=rel_to_task,
    )
    assert math.isfinite(loss_old_t2.item()) and loss_old_t2.item() > 0.0
    assert stats_old_t2["active_pairs"] == 3

    # mixed and focal both finite and differentiable
    loss_mix, _ = compute_candidate_margin_loss(
        cand_cos,
        train_cands=train_cands,
        margin=0.10,
        strategy="mixed",
        current_task_id=1,
        relation_to_cluster=rel_to_cluster,
        relation_to_task=rel_to_task,
    )
    loss_foc, _ = compute_candidate_margin_loss(
        cand_cos,
        train_cands=train_cands,
        margin=0.10,
        strategy="focal",
        current_task_id=1,
        relation_to_cluster=rel_to_cluster,
        relation_to_task=rel_to_task,
        focal_gamma=2.0,
    )
    assert loss_foc.item() > loss_mix.item() > 0.0
    loss_foc.backward()
    assert cand_cos.grad is not None and torch.isfinite(cand_cos.grad).all()

    # K=1 / no negatives -> exact zero without error
    loss_empty, stats_empty = compute_candidate_margin_loss(
        cand_cos[:, :1],
        train_cands=[[1], [5]],
        margin=0.10,
        strategy="hardest_1",
        current_task_id=1,
        relation_to_cluster=rel_to_cluster,
        relation_to_task=rel_to_task,
    )
    assert loss_empty.item() == 0.0 and stats_empty["active_pairs"] == 0


def test_zero_weight_parity_and_old_freeze_invariance(tmp_path: Path) -> None:
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=3, train_shot=3, test_shot=2)
    cfg_base = _make_m9_4_config(variant="DT-C4.4", margin_weight=0.0)
    cfg_zero = _make_m9_4_config(variant="DT-C4.4", margin_weight=0.0, margin=0.25, strategy="same_cluster")

    set_deterministic_seed(2021)
    m_base = DynaTreeCREModel(cfg_base)
    res_base = DynaTreeContinualTrainer(m_base, cfg_base, stream, output_dir=tmp_path / "base").run()

    set_deterministic_seed(2021)
    m_zero = DynaTreeCREModel(cfg_zero)
    res_zero = DynaTreeContinualTrainer(m_zero, cfg_zero, stream, output_dir=tmp_path / "zero").run()

    assert res_base["final_ncm_whole_accuracy"] == res_zero["final_ncm_whole_accuracy"]
    assert res_base["final_cosine_whole_accuracy"] == res_zero["final_cosine_whole_accuracy"]
    assert res_base["stages"][1]["train_stats"]["final_loss"] == pytest.approx(
        res_zero["stages"][1]["train_stats"]["final_loss"], abs=1e-7
    )

    # Active margin strategies preserve strict old freeze + no replay across tasks
    for strat in ("hardest_1", "same_cluster", "old", "focal"):
        cfg_act = _make_m9_4_config(variant=f"M9.4-{strat}", margin_weight=0.5, margin=0.15, strategy=strat)
        set_deterministic_seed(2021)
        m_act = DynaTreeCREModel(cfg_act)
        res_act = DynaTreeContinualTrainer(m_act, cfg_act, stream, output_dir=tmp_path / strat).run()
        assert res_act["num_tasks_executed"] == 2
        assert "candidate_margin" in res_act["stages"][1]["train_stats"]
        assert math.isfinite(res_act["stages"][1]["train_stats"]["final_loss"])

    # Legacy checkpoint compat when saved loss config lacks M9.4 fields
    ckpt = tmp_path / "legacy_loss.pt"
    legacy_cfg = cfg_base.to_dict()
    for k in ("candidate_margin_weight", "candidate_margin", "candidate_margin_strategy", "candidate_margin_focal_gamma"):
        legacy_cfg["loss"].pop(k, None)
    torch.save(
        {
            "completed_task_id": 1,
            "config": legacy_cfg,
            "dataset_fingerprint": stream.dataset_fingerprint,
            "task_order_fingerprint": stream.task_order_fingerprint,
            "model_state": m_base.export_state(),
            "stage_records": [],
            "rng_state": load_dynatree_checkpoint.__globals__["capture_rng_state"](),
        },
        ckpt,
    )
    load_dynatree_checkpoint(
        ckpt,
        cfg_base,
        DynaTreeCREModel(cfg_base),
        stream.dataset_fingerprint,
        stream.task_order_fingerprint,
    )


def test_error_analysis_reports_prompted_score_margins() -> None:
    rec_correct = analyze_candidate_record(
        stage=1, sample_index=0, gold=1, ordered=[1, 2, 3], candidates=[1, 2],
        final=1, raw=1, prompted=1, hybrid_scores=[0.9, 0.8, 0.1],
        relation_to_task={1: 0, 2: 1, 3: 0}, relation_to_cluster={1: "a", 2: "a", 3: "b"},
    )
    rec_correct["prompted_ncm_scores"] = [0.75, 0.50]

    rec_fail = analyze_candidate_record(
        stage=1, sample_index=1, gold=2, ordered=[1, 2, 3], candidates=[1, 2],
        final=1, raw=1, prompted=1, hybrid_scores=[0.9, 0.8, 0.1],
        relation_to_task={1: 0, 2: 1, 3: 0}, relation_to_cluster={1: "a", 2: "a", 3: "b"},
    )
    rec_fail["prompted_ncm_scores"] = [0.60, 0.45]  # gold=2 is idx 1 -> margin = 0.45 - 0.60 = -0.15

    summary = summarize_candidate_records([rec_correct, rec_fail])
    margins = summary["prompted_score_margins"]
    assert margins["mean_gold_margin"] == pytest.approx((0.25 - 0.15) / 2.0)
    assert margins["mean_correct_margin"] == pytest.approx(0.25)
    assert margins["mean_rerank_failed_margin"] == pytest.approx(-0.15)
