"""TDD suite for M9.2 / W: cluster_prompt_weight control, norm accounting, and W-V0 diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dynatree_cre.benchmark import build_synthetic_task_stream
from src.dynatree_cre.checkpoint import load_dynatree_checkpoint, save_dynatree_checkpoint
from src.dynatree_cre.config import DynaTreeConfig, PromptConfig, RoutingConfig, TreeConfig
from src.dynatree_cre.error_analysis import prompt_statistics, verify_m9_resume
from src.dynatree_cre.model import DynaTreeCREModel
from src.dynatree_cre.prompt_bank import HierarchicalPromptBank
from src.dynatree_cre.prototype_bank import RelationPrototype, l2_normalize_np
from src.dynatree_cre.router import TaskAgnosticRouter
from src.dynatree_cre.trainer import DynaTreeContinualTrainer, set_deterministic_seed
from src.dynatree_cre.tree import DynamicSemanticTree


def _proto(rel_id: int, vec: list[float], task_id: int) -> RelationPrototype:
    v = l2_normalize_np(np.asarray(vec, dtype=np.float32))
    return RelationPrototype(
        relation_id=rel_id,
        raw_prototype_vector=v,
        prototype_vector=v,
        sample_count=5,
        created_at_task=task_id,
        encoder_version="synthetic",
        representation_strategy="entity_pair",
    )


def _make_m9_2_config(
    *,
    variant: str = "M9.2-W-TEST",
    use_cluster_prompts: bool = True,
    cluster_prompt_weight: float = 1.0,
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
            "prompt": {
                "length": 8,
                "use_root_prompt": True,
                "use_cluster_prompts": use_cluster_prompts,
                "cluster_prompt_weight": cluster_prompt_weight,
            },
            "routing": {
                "strategy": "hybrid_tree_routing",
                "inference_mode": "candidate_rerank",
                "top_k": 5,
                "hybrid_cluster_gamma": 0.25,
                "rerank_fusion_lambda": 0.5,
            },
            "training": {"epochs_per_task": 1, "batch_size": 4, "eval_batch_size": 8, "device": "cpu"},
            "experiment": {"experiment_id": variant, "dataset": "synthetic", "seed": 2021},
        }
    )


def test_cluster_prompt_weight_validation_and_serialization() -> None:
    cfg = _make_m9_2_config(cluster_prompt_weight=0.25)
    assert cfg.prompt.cluster_prompt_weight == pytest.approx(0.25)
    roundtrip = DynaTreeConfig.from_dict(cfg.to_dict())
    assert roundtrip.prompt.cluster_prompt_weight == pytest.approx(0.25)

    default_cfg = _make_m9_2_config()
    assert default_cfg.prompt.cluster_prompt_weight == 1.0

    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cluster_prompt_weight"):
            _make_m9_2_config(cluster_prompt_weight=bad)


def test_cluster_prompt_weight_composition_equality_and_scaling() -> None:
    tree = DynamicSemanticTree(rep_dim=4)
    tree_cfg = TreeConfig(threshold_mode="fixed", insertion_threshold=0.8)
    tree.initialize_from_t1(
        {1: _proto(1, [1.0, 0.0, 0.0, 0.0], 0), 2: _proto(2, [0.0, 1.0, 0.0, 0.0], 0)},
        config=tree_cfg,
        task_id=0,
    )

    pbank_ref = HierarchicalPromptBank(
        prompt_length=4,
        hidden_size=8,
        config=PromptConfig(length=4, cluster_prompt_weight=1.0),
    )
    pbank_ref.synchronize_with_tree(tree, task_id=0)

    cid = tree.nodes[tree.relation_to_node[1]].parent_id
    assert cid is not None
    expected_w1 = pbank_ref.leaf_prompts["rel_001"] + pbank_ref.cluster_prompts[cid] + pbank_ref.root_prompt
    assert torch.equal(pbank_ref.get_effective_prompt(1, tree), expected_w1)

    batch_ids = torch.tensor([1, 2], dtype=torch.long)
    expected_batch_w1 = torch.stack(
        [
            expected_w1,
            pbank_ref.leaf_prompts["rel_002"]
            + pbank_ref.cluster_prompts[tree.nodes[tree.relation_to_node[2]].parent_id]
            + pbank_ref.root_prompt,
        ],
        dim=0,
    )
    assert torch.equal(pbank_ref.compose_for_relation_ids(batch_ids, tree), expected_batch_w1)

    router = TaskAgnosticRouter(RoutingConfig(strategy="hierarchical_soft", top_k=1))
    q1 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    assert torch.allclose(router.route(q1, tree, pbank_ref).composed_prompt[0], expected_w1, atol=1e-6)

    for weight in (0.0, 0.25, 0.5, 1.5):
        scaled = pbank_ref.leaf_prompts["rel_001"] + weight * pbank_ref.cluster_prompts[cid] + pbank_ref.root_prompt
        assert torch.allclose(
            pbank_ref.get_effective_prompt(1, tree, cluster_weight_override=weight), scaled, atol=1e-6
        )
        assert torch.allclose(
            pbank_ref.compose_for_relation_ids(batch_ids, tree, cluster_weight_override=weight)[0],
            scaled,
            atol=1e-6,
        )
        pbank_ref.config.cluster_prompt_weight = weight
        assert torch.allclose(router.route(q1, tree, pbank_ref).composed_prompt[0], scaled, atol=1e-6)

    # w=0.0 matches root + leaf identically across single and batch paths
    expected_w0 = pbank_ref.leaf_prompts["rel_001"] + pbank_ref.root_prompt
    assert torch.equal(pbank_ref.get_effective_prompt(1, tree, cluster_weight_override=0.0), expected_w0)
    assert torch.equal(pbank_ref.compose_for_relation_ids(batch_ids, tree, cluster_weight_override=0.0)[0], expected_w0)


def test_zero_weight_yields_zero_cluster_gradient_and_freeze_invariance(tmp_path: Path) -> None:
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=3, train_shot=3, test_shot=2)

    cfg_zero = _make_m9_2_config(variant="M9.2-W-000", cluster_prompt_weight=0.0)
    set_deterministic_seed(cfg_zero.experiment.seed)
    model_zero = DynaTreeCREModel(cfg_zero)
    metrics_zero = DynaTreeContinualTrainer(
        model_zero, cfg_zero, stream, output_dir=tmp_path / "w000", run_id="w000", collect_prompt_gradients=True
    ).run()
    assert metrics_zero["stages"][0]["train_stats"]["prompt_gradient_norms"]["cluster"]["steps_with_gradient"] == 0
    assert metrics_zero["stages"][1]["train_stats"]["prompt_gradient_norms"]["leaf"]["steps_with_gradient"] > 0

    for w in (0.25, 1.5):
        cfg_w = _make_m9_2_config(variant=f"M9.2-W-{w}", cluster_prompt_weight=w)
        set_deterministic_seed(cfg_w.experiment.seed)
        model_w = DynaTreeCREModel(cfg_w)
        out_dir = tmp_path / f"w_{w}"
        git_info = {"commit": "synthetic-m92"}
        metrics_w = DynaTreeContinualTrainer(
            model_w, cfg_w, stream, output_dir=out_dir, run_id=f"w_{w}", git_info=git_info, collect_prompt_gradients=True
        ).run()
        assert metrics_w["num_tasks_executed"] == 2
        ckpt = out_dir / "checkpoints/after_T1/state.pt"
        verify_m9_resume(ckpt, cfg_w, stream, git_info)


def test_equality_w1_full_run_and_legacy_checkpoint_resume(tmp_path: Path) -> None:
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=3, train_shot=3, test_shot=2)
    cfg_default = _make_m9_2_config(variant="DT-C4.4")
    cfg_explicit_w1 = _make_m9_2_config(variant="DT-C4.4", cluster_prompt_weight=1.0)

    set_deterministic_seed(2021)
    m_def = DynaTreeCREModel(cfg_default)
    res_def = DynaTreeContinualTrainer(m_def, cfg_default, stream, output_dir=tmp_path / "def").run()

    set_deterministic_seed(2021)
    m_w1 = DynaTreeCREModel(cfg_explicit_w1)
    res_w1 = DynaTreeContinualTrainer(m_w1, cfg_explicit_w1, stream, output_dir=tmp_path / "w1").run()

    assert res_def["final_ncm_whole_accuracy"] == res_w1["final_ncm_whole_accuracy"]
    assert res_def["final_cosine_whole_accuracy"] == res_w1["final_cosine_whole_accuracy"]

    # Simulate loading a legacy checkpoint whose saved config['prompt'] lacks cluster_prompt_weight
    ckpt_path = tmp_path / "legacy" / "state.pt"
    legacy_cfg_dict = cfg_default.to_dict()
    legacy_cfg_dict["prompt"].pop("cluster_prompt_weight", None)
    payload = {
        "completed_task_id": 1,
        "config": legacy_cfg_dict,
        "dataset_fingerprint": stream.dataset_fingerprint,
        "task_order_fingerprint": stream.task_order_fingerprint,
        "model_state": m_def.export_state(),
        "stage_records": [],
        "rng_state": save_dynatree_checkpoint.__globals__["capture_rng_state"](),
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, ckpt_path)
    reloaded = DynaTreeCREModel(cfg_default)
    load_dynatree_checkpoint(
        ckpt_path,
        cfg_default,
        reloaded,
        stream.dataset_fingerprint,
        stream.task_order_fingerprint,
    )


def test_prompt_statistics_and_wb0_param_accounting(tmp_path: Path) -> None:
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=3, train_shot=3, test_shot=2)

    cfg_wb0 = _make_m9_2_config(variant="M9.2-W-B0", use_cluster_prompts=False, cluster_prompt_weight=1.0)
    set_deterministic_seed(2021)
    m_wb0 = DynaTreeCREModel(cfg_wb0)
    DynaTreeContinualTrainer(m_wb0, cfg_wb0, stream, output_dir=tmp_path / "wb0").run()
    assert len(m_wb0.prompt_bank.cluster_prompts) == 0
    stats_wb0 = prompt_statistics(m_wb0, {})
    assert stats_wb0["cluster_norms"] == {}
    assert stats_wb0["cluster_prompt_weight"] == 1.0
    assert "norm_summary" in stats_wb0
    assert all(row["weighted_cluster_norm"] == 0.0 for row in stats_wb0["per_relation"].values())

    cfg_w25 = _make_m9_2_config(variant="M9.2-W-025", use_cluster_prompts=True, cluster_prompt_weight=0.25)
    set_deterministic_seed(2021)
    m_w25 = DynaTreeCREModel(cfg_w25)
    DynaTreeContinualTrainer(m_w25, cfg_w25, stream, output_dir=tmp_path / "w025").run()
    stats_w25 = prompt_statistics(m_w25, {})
    assert stats_w25["cluster_prompt_weight"] == pytest.approx(0.25)
    assert m_w25.memory_breakdown_bytes()["persistent_prompt_bytes"] > m_wb0.memory_breakdown_bytes()["persistent_prompt_bytes"]
    first_rel = next(iter(stats_w25["per_relation"].values()))
    assert first_rel["effective_prompt_norm"] > 0.0
    if first_rel["cluster"] is not None:
        raw_c_norm = stats_w25["cluster_norms"][first_rel["cluster"]]
        assert first_rel["weighted_cluster_norm"] == pytest.approx(0.25 * raw_c_norm)


def test_w_v0_inference_only_mismatch_diagnostic(tmp_path: Path) -> None:
    from experiments.eval_m9_2_cluster_weight_inference import evaluate_checkpoint_with_cluster_weight

    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=3, train_shot=3, test_shot=2)
    cfg = _make_m9_2_config(variant="DT-C4.4", cluster_prompt_weight=1.0)
    set_deterministic_seed(2021)
    model = DynaTreeCREModel(cfg)
    run_dir = tmp_path / "base_run"
    metrics = DynaTreeContinualTrainer(
        model, cfg, stream, output_dir=run_dir, run_id="base", git_info={"commit": "test"}
    ).run()
    ckpt = run_dir / "checkpoints/after_T2/state.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    payload["config"]["prompt"].pop("cluster_prompt_weight")
    torch.save(payload, ckpt)
    set_deterministic_seed(2021)
    fresh_model = DynaTreeCREModel(cfg)
    result_w1 = evaluate_checkpoint_with_cluster_weight(
        checkpoint_path=ckpt,
        saved_config=cfg,
        stream=stream,
        stage=1,
        cluster_weight_override=1.0,
        model=fresh_model,
    )
    assert math.isclose(result_w1["summary"]["fused_accuracy"], metrics["final_ncm_whole_accuracy"], rel_tol=0, abs_tol=1e-12)
    for weight in (0.0, 0.25):
        result = evaluate_checkpoint_with_cluster_weight(
            checkpoint_path=ckpt,
            saved_config=cfg,
            stream=stream,
            stage=1,
            cluster_weight_override=weight,
            model=fresh_model,
        )
        assert result["evaluation_role"] == "inference_only_mismatch_diagnostic"
        assert result["prompt_statistics"]["cluster_prompt_weight"] == weight
    assert cfg.prompt.cluster_prompt_weight == 1.0
    assert fresh_model.prompt_bank.config is cfg.prompt
