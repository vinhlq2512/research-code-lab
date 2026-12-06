"""TDD suite for M9.6 / P: prototype aggregation, weighted support, semantic blend, and NCM shrinkage."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.dynatree_cre.benchmark import build_synthetic_task_stream
from src.dynatree_cre.checkpoint import load_dynatree_checkpoint
from src.dynatree_cre.config import ClassifierConfig, DynaTreeConfig
from src.dynatree_cre.classifier import ExpandableCosineClassifier
from src.dynatree_cre.model import DynaTreeCREModel
from src.dynatree_cre.trainer import DynaTreeContinualTrainer, set_deterministic_seed


def _make_m9_6_config(
    *,
    variant: str = "M9.6-P-TEST",
    aggregation: str = "mean",
    support_weight_tau: float = 4.0,
    use_relation_description: bool = False,
    description_weight: float = 0.25,
    ncm_aggregation: str = "inherit",
    ncm_shrinkage_alpha: float = 0.0,
    ncm_shrinkage_target: str = "cluster",
) -> DynaTreeConfig:
    return DynaTreeConfig.from_dict(
        {
            "method": {"variant": variant},
            "prototype": {
                "encoder": "synthetic_tiny",
                "max_seq_length": 32,
                "aggregation": aggregation,
                "support_weight_tau": support_weight_tau,
                "similarity_space": "t1_centered_cosine",
                "retrieval_similarity_space": "raw_cosine",
                "use_relation_description": use_relation_description,
                "description_weight": description_weight,
            },
            "prompt": {"length": 8, "use_root_prompt": True, "use_cluster_prompts": True},
            "routing": {
                "strategy": "hybrid_tree_routing",
                "inference_mode": "candidate_rerank",
                "top_k": 5,
                "hybrid_cluster_gamma": 0.25,
                "rerank_fusion_lambda": 0.5,
            },
            "classifier": {
                "ncm_aggregation": ncm_aggregation,
                "ncm_shrinkage_alpha": ncm_shrinkage_alpha,
                "ncm_shrinkage_target": ncm_shrinkage_target,
            },
            "training": {"epochs_per_task": 1, "batch_size": 4, "eval_batch_size": 8, "device": "cpu"},
            "experiment": {"experiment_id": variant, "dataset": "synthetic", "seed": 2021},
        }
    )


def test_m9_6_config_validation_and_defaults() -> None:
    cfg = _make_m9_6_config()
    assert cfg.prototype.aggregation == "mean"
    assert cfg.prototype.support_weight_tau == pytest.approx(4.0)
    assert cfg.classifier.ncm_aggregation == "inherit"
    assert cfg.classifier.ncm_shrinkage_alpha == 0.0
    assert cfg.classifier.ncm_shrinkage_target == "cluster"

    for agg in ("mean", "after_mean", "weighted_support"):
        c = _make_m9_6_config(aggregation=agg, ncm_aggregation=agg)
        rt = DynaTreeConfig.from_dict(c.to_dict())
        assert rt.prototype.aggregation == agg

    with pytest.raises(ValueError, match="aggregation"):
        _make_m9_6_config(aggregation="median")
    with pytest.raises(ValueError, match="support_weight_tau"):
        _make_m9_6_config(support_weight_tau=-1.0)
    with pytest.raises(ValueError, match="ncm_aggregation"):
        _make_m9_6_config(ncm_aggregation="invalid")
    for bad_a in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError, match="ncm_shrinkage_alpha"):
            _make_m9_6_config(ncm_shrinkage_alpha=bad_a)
    with pytest.raises(ValueError, match="ncm_shrinkage_target"):
        _make_m9_6_config(ncm_shrinkage_target="future_mean")


def test_aggregate_support_prototype_modes_and_outlier_rejection() -> None:
    from src.dynatree_cre.prototype_bank import aggregate_support_prototype

    # 3 tightly clustered shots along dim 0 (different magnitudes) + 1 outlier along dim 1
    shots = torch.tensor(
        [
            [3.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.1, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    v_before = aggregate_support_prototype(shots, aggregation="mean")
    v_after = aggregate_support_prototype(shots, aggregation="after_mean")
    v_weighted = aggregate_support_prototype(shots, aggregation="weighted_support", support_weight_tau=6.0)

    expected_after = F.normalize(shots.mean(dim=0), p=2, dim=-1, eps=1e-12)
    assert torch.allclose(v_after, expected_after, atol=1e-6)
    assert not torch.allclose(v_after, v_before, atol=1e-3)
    # Weighted support down-weights the orthogonal outlier along dim 1 -> closer to dim 0 than unweighted mean
    assert v_weighted[0].item() > v_before[0].item()
    assert abs(v_weighted[1].item()) < abs(v_before[1].item())
    for vec in (v_before, v_after, v_weighted):
        assert vec.shape == (4,) and math.isclose(float(vec.norm().item()), 1.0, rel_tol=1e-5)


def test_hierarchical_ncm_shrinkage_preserves_old_prototypes() -> None:
    clf = ExpandableCosineClassifier(rep_dim=4, config=ClassifierConfig())
    clf.expand_for_task([1], init_vectors=torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    clf.update_ncm_prototypes({1: torch.tensor([[1.0, 0.0, 0.0, 0.0]])})
    old_snapshot = clf.ncm_prototypes.detach().clone()

    # Task 2 adds rel 2 in same cluster 'c0' (raw vector [0, 1, 0, 0]) and rel 3 in singleton 'c1'
    clf.expand_for_task([2, 3], init_vectors=torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]))
    clf.update_ncm_prototypes(
        {2: torch.tensor([[0.0, 1.0, 0.0, 0.0]]), 3: torch.tensor([[0.0, 0.0, 1.0, 0.0]])},
        shrinkage_alpha=0.5,
        shrinkage_target="cluster",
        relation_to_cluster={1: "c0", 2: "c0", 3: "c1"},
    )
    # Old NCM prototype for rel 1 must stay BIT-EXACT (zero centroid drift on old!)
    assert torch.equal(clf.ncm_prototypes[0], old_snapshot[0])
    # Rel 2 shrinks toward c0 cluster mean [(1,0,0,0) + (0,1,0,0)]/2 -> positive dim 0 component!
    assert clf.ncm_prototypes[1, 0].item() > 0.2
    # Rel 3 is singleton in c1 -> unchanged unit vector [0, 0, 1, 0]
    assert torch.allclose(clf.ncm_prototypes[2], torch.tensor([0.0, 0.0, 1.0, 0.0]), atol=1e-6)


def test_m9_6_default_parity_zero_drift_and_checkpoint_compat(tmp_path: Path) -> None:
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=3, train_shot=3, test_shot=2)
    cfg_ref = _make_m9_6_config(variant="DT-C4.4")
    cfg_exp = _make_m9_6_config(variant="DT-C4.4", aggregation="mean", ncm_aggregation="inherit", ncm_shrinkage_alpha=0.0)

    set_deterministic_seed(2021)
    m_ref = DynaTreeCREModel(cfg_ref)
    res_ref = DynaTreeContinualTrainer(m_ref, cfg_ref, stream, output_dir=tmp_path / "ref").run()

    set_deterministic_seed(2021)
    m_exp = DynaTreeCREModel(cfg_exp)
    res_exp = DynaTreeContinualTrainer(m_exp, cfg_exp, stream, output_dir=tmp_path / "exp").run()

    assert res_ref["final_ncm_whole_accuracy"] == res_exp["final_ncm_whole_accuracy"]
    assert res_ref["final_cosine_whole_accuracy"] == res_exp["final_cosine_whole_accuracy"]

    # Check explicit old retrieval prototype freeze across tasks + all 4 screening variants run cleanly
    for label, kw in (
        ("after", {"aggregation": "after_mean", "ncm_aggregation": "after_mean"}),
        ("weight", {"aggregation": "weighted_support", "support_weight_tau": 4.0, "ncm_aggregation": "weighted_support"}),
        ("sem", {"use_relation_description": True, "description_weight": 0.25}),
        ("hier", {"ncm_shrinkage_alpha": 0.20, "ncm_shrinkage_target": "cluster"}),
    ):
        cfg_v = _make_m9_6_config(variant=f"M9.6-{label}", **kw)
        set_deterministic_seed(2021)
        m_v = DynaTreeCREModel(cfg_v)
        res_v = DynaTreeContinualTrainer(m_v, cfg_v, stream, output_dir=tmp_path / label).run()
        assert res_v["num_tasks_executed"] == 2
        assert m_v.memory_breakdown_bytes()["persistent_prototype_bytes"] == m_ref.memory_breakdown_bytes()["persistent_prototype_bytes"]

    # Legacy checkpoint compat without new M9.6 prototype/classifier fields
    ckpt = tmp_path / "legacy_m96.pt"
    legacy_cfg = cfg_ref.to_dict()
    legacy_cfg["prototype"].pop("support_weight_tau", None)
    for k in ("ncm_aggregation", "ncm_shrinkage_alpha", "ncm_shrinkage_target"):
        legacy_cfg["classifier"].pop(k, None)
    torch.save(
        {
            "completed_task_id": 1,
            "config": legacy_cfg,
            "dataset_fingerprint": stream.dataset_fingerprint,
            "task_order_fingerprint": stream.task_order_fingerprint,
            "model_state": m_ref.export_state(),
            "stage_records": [],
            "rng_state": load_dynatree_checkpoint.__globals__["capture_rng_state"](),
        },
        ckpt,
    )
    load_dynatree_checkpoint(
        ckpt,
        cfg_ref,
        DynaTreeCREModel(cfg_ref),
        stream.dataset_fingerprint,
        stream.task_order_fingerprint,
    )
