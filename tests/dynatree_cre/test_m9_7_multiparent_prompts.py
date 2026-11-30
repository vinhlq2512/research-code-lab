"""Tests for M9.7 / SC: Multi-Parent Soft Cluster Prompt Mixture (DAG composition)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dynatree_cre.benchmark import build_synthetic_task_stream
from src.dynatree_cre.checkpoint import load_dynatree_checkpoint, save_dynatree_checkpoint
from src.dynatree_cre.config import DynaTreeConfig, TreeConfig
from src.dynatree_cre.error_analysis import prompt_statistics
from src.dynatree_cre.model import DynaTreeCREModel
from src.dynatree_cre.prompt_bank import HierarchicalPromptBank
from src.dynatree_cre.prototype_bank import RelationPrototype, l2_normalize_np
from src.dynatree_cre.trainer import DynaTreeContinualTrainer, set_deterministic_seed
from src.dynatree_cre.tree import DynamicSemanticTree


def _make_m9_7_config(
    *,
    variant: str = "M9.7-SC",
    cluster_parent_mode: str = "hard",
    cluster_parent_top_k: int = 1,
    cluster_parent_temperature: float = 0.2,
    freeze_old_parent_mixtures: bool = True,
) -> DynaTreeConfig:
    return DynaTreeConfig.from_dict(
        {
            "experiment": {
                "experiment_id": variant,
                "dataset": "synthetic",
                "seed": 2021,
                "output_dir": "runs/test_m9_7",
            },
            "method": {"variant": variant},
            "prototype": {
                "encoder": "synthetic_tiny",
                "max_seq_length": 32,
                "similarity_space": "t1_centered_cosine",
                "retrieval_similarity_space": "raw_cosine",
            },
            "tree": {
                "threshold_mode": "fixed",
                "insertion_threshold": 0.85,
                "update_policy": "insert_or_create",
            },
            "prompt": {
                "length": 4,
                "init_strategy": "normal",
                "use_root_prompt": True,
                "use_cluster_prompts": True,
                "cluster_prompt_weight": 1.0,
                "cluster_parent_mode": cluster_parent_mode,
                "cluster_parent_top_k": cluster_parent_top_k,
                "cluster_parent_temperature": cluster_parent_temperature,
                "freeze_old_parent_mixtures": freeze_old_parent_mixtures,
                "freeze_old_root": True,
                "freeze_old_clusters": True,
                "freeze_old_leaves": True,
            },
            "routing": {
                "strategy": "hybrid_tree_routing",
                "top_k": 2,
                "inference_mode": "candidate_rerank",
                "rerank_fusion_mode": "fusion",
                "rerank_fusion_lambda": 0.5,
                "rerank_score_norm": "zscore",
                "rerank_train_cand_k": 2,
            },
            "classifier": {"init_from_prompted_prototype": True, "freeze_old_weights": True},
            "training": {
                "epochs_per_task": 2,
                "batch_size": 4,
                "eval_batch_size": 4,
                "device": "cpu",
            },
        }
    )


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


def _build_two_task_tree() -> DynamicSemanticTree:
    tree = DynamicSemanticTree(rep_dim=4)
    p0 = _proto(10, [1.0, 0.0, 0.0, 0.0], task_id=0)
    p1 = _proto(11, [0.0, 1.0, 0.0, 0.0], task_id=0)
    cfg = TreeConfig(threshold_mode="fixed", insertion_threshold=0.85)
    tree.initialize_from_t1({10: p0, 11: p1}, config=cfg, task_id=0)

    # Task 1 brings a relation close to p0 (cosine ~ 0.894) and creates a 3rd cluster
    p2 = _proto(12, [0.894, 0.447, 0.0, 0.0], task_id=1)
    tree._create_cluster_with_leaf(p2, task_id=1)
    tree.topology_history.append({"task_id": 1, "event": "create"})
    return tree


def test_m9_7_config_validation_and_checkpoint_compat(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cluster_parent_mode"):
        _make_m9_7_config(cluster_parent_mode="dense_attention")
    with pytest.raises(ValueError, match="cluster_parent_top_k"):
        _make_m9_7_config(cluster_parent_mode="top_k_semantic", cluster_parent_top_k=0)
    with pytest.raises(ValueError, match="cluster_parent_temperature"):
        _make_m9_7_config(cluster_parent_mode="top_k_semantic", cluster_parent_temperature=0.0)

    # Legacy checkpoint without cluster_parent_* fields must still load cleanly under default hard mode
    cfg_default = _make_m9_7_config()
    model = DynaTreeCREModel(cfg_default)
    ckpt_path = save_dynatree_checkpoint(
        tmp_path,
        completed_task_id=0,
        config=cfg_default,
        model=model,
        dataset_fingerprint="fp",
        task_order_fingerprint="to",
        git_info={},
        run_id="test",
    )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k in (
        "cluster_parent_mode",
        "cluster_parent_top_k",
        "cluster_parent_temperature",
        "freeze_old_parent_mixtures",
    ):
        payload["config"]["prompt"].pop(k, None)
    torch.save(payload, ckpt_path)

    model_reloaded = DynaTreeCREModel(cfg_default)
    load_dynatree_checkpoint(
        ckpt_path,
        config=cfg_default,
        model=model_reloaded,
        dataset_fingerprint="fp",
        task_order_fingerprint="to",
    )


def test_m9_7_dag_composition_sum_to_one_k_cap_and_parity() -> None:
    tree = _build_two_task_tree()
    set_deterministic_seed(2021)
    cfg_hard = _make_m9_7_config(cluster_parent_mode="hard", cluster_parent_top_k=1)
    pb_hard = HierarchicalPromptBank(4, 32, cfg_hard.prompt)
    pb_hard.synchronize_with_tree(tree, task_id=1)

    for rel_id in (10, 11, 12):
        mix = pb_hard.get_relation_parent_mixture(rel_id, tree)
        assert len(mix) == 1
        assert mix[0] == (tree.nodes[tree.relation_to_node[rel_id]].parent_id, 1.0)
        single = pb_hard.get_effective_prompt(rel_id, tree)
        cid = mix[0][0]
        expected = pb_hard.leaf_prompts[tree.relation_to_node[rel_id]] + pb_hard.cluster_prompts[cid] + pb_hard.root_prompt
        assert torch.equal(single, expected)

    batch_hard = pb_hard.compose_for_relation_ids(torch.tensor([10, 11, 12]), tree)
    for idx, rel_id in enumerate((10, 11, 12)):
        assert torch.equal(batch_hard[idx], pb_hard.get_effective_prompt(rel_id, tree))

    for mode, top_k in (("top_k_uniform", 2), ("top_k_semantic", 2), ("top_k_semantic", 3)):
        set_deterministic_seed(2021)
        cfg_sc = _make_m9_7_config(
            cluster_parent_mode=mode,
            cluster_parent_top_k=top_k,
            cluster_parent_temperature=0.2,
        )
        pb = HierarchicalPromptBank(4, 32, cfg_sc.prompt)
        pb.synchronize_with_tree(tree, task_id=1)
        for rel_id in (10, 11, 12):
            mix = pb.get_relation_parent_mixture(rel_id, tree)
            hard_cid = tree.nodes[tree.relation_to_node[rel_id]].parent_id
            assert 1 <= len(mix) <= top_k
            assert all(w >= 0.0 for _, w in mix)
            assert abs(sum(w for _, w in mix) - 1.0) < 1e-6
            assert mix[0][0] == hard_cid
            if mode == "top_k_uniform" and len(mix) == 2:
                assert abs(mix[0][1] - 0.5) < 1e-6 and abs(mix[1][1] - 0.5) < 1e-6

            expected_c = sum(w * pb.cluster_prompts[cid] for cid, w in mix)
            expected = pb.root_prompt + expected_c + pb.leaf_prompts[tree.relation_to_node[rel_id]]
            single = pb.get_effective_prompt(rel_id, tree)
            assert torch.allclose(single, expected, atol=1e-6, rtol=1e-5)

        batched = pb.compose_for_relation_ids(torch.tensor([10, 11, 12]), tree)
        for idx, rel_id in enumerate((10, 11, 12)):
            assert torch.allclose(batched[idx], pb.get_effective_prompt(rel_id, tree), atol=1e-6, rtol=1e-5)


def test_m9_7_freeze_vs_recompute_history_and_checkpoint_roundtrip() -> None:
    t0_tree = DynamicSemanticTree(rep_dim=4)
    p0 = _proto(10, [1.0, 0.0, 0.0, 0.0], task_id=0)
    p1 = _proto(11, [0.0, 1.0, 0.0, 0.0], task_id=0)
    t0_tree.initialize_from_t1({10: p0, 11: p1}, config=_make_m9_7_config().tree, task_id=0)

    # Task 1 adds a cluster very close to p0 (cosine ~ 0.96)
    t1_tree = copy.deepcopy(t0_tree)
    p2 = _proto(12, [0.96, 0.28, 0.0, 0.0], task_id=1)
    t1_tree._create_cluster_with_leaf(p2, task_id=1)

    # 1) freeze_old_parent_mixtures=True keeps Task 0 mixtures immutable when Task 1 cluster arrives
    cfg_freeze = _make_m9_7_config(cluster_parent_mode="top_k_semantic", cluster_parent_top_k=2, freeze_old_parent_mixtures=True)
    pb_freeze = HierarchicalPromptBank(4, 32, cfg_freeze.prompt)
    pb_freeze.synchronize_with_tree(t0_tree, task_id=0)
    snap_t0 = copy.deepcopy(pb_freeze.relation_parent_mixtures)
    pb_freeze.synchronize_with_tree(t1_tree, task_id=1)
    assert pb_freeze.relation_parent_mixtures[10] == snap_t0[10]
    assert pb_freeze.relation_parent_mixtures[11] == snap_t0[11]
    assert len(pb_freeze.relation_parent_mixtures[12]) == 2

    # 2) freeze_old_parent_mixtures=False (recompute ablation) updates Task 0 relation 10 to include closer new cluster
    cfg_recomp = _make_m9_7_config(cluster_parent_mode="top_k_semantic", cluster_parent_top_k=2, freeze_old_parent_mixtures=False)
    pb_recomp = HierarchicalPromptBank(4, 32, cfg_recomp.prompt)
    pb_recomp.synchronize_with_tree(t0_tree, task_id=0)
    mix_before = copy.deepcopy(pb_recomp.relation_parent_mixtures[10])
    pb_recomp.synchronize_with_tree(t1_tree, task_id=1)
    mix_after = pb_recomp.relation_parent_mixtures[10]
    assert mix_after != mix_before
    c2_id = t1_tree.nodes[t1_tree.relation_to_node[12]].parent_id
    assert any(cid == c2_id for cid, _ in mix_after)

    # Checkpoint extra_state roundtrip
    extra = pb_freeze.extra_state()
    state = pb_freeze.state_dict()
    pb_restored = HierarchicalPromptBank(4, 32, cfg_freeze.prompt)
    pb_restored.restore_from_tree_and_state(t1_tree, state, extra)
    assert pb_restored.relation_parent_mixtures == pb_freeze.relation_parent_mixtures
    assert pb_restored.relation_parent_mixture_version == pb_freeze.relation_parent_mixture_version


def test_m9_7_end_to_end_synthetic_training_and_resume_parity(tmp_path: Path) -> None:
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=3, train_shot=3, test_shot=2)
    cfg = _make_m9_7_config(
        variant="M9.7-SC-K2-SEM",
        cluster_parent_mode="top_k_semantic",
        cluster_parent_top_k=2,
        cluster_parent_temperature=0.2,
        freeze_old_parent_mixtures=True,
    )
    set_deterministic_seed(2021)
    m_full = DynaTreeCREModel(cfg)
    out_full = tmp_path / "full"
    res_full = DynaTreeContinualTrainer(m_full, cfg, stream, output_dir=out_full).run()

    t1_stats = res_full["stages"][1]["train_stats"]
    assert "parent_mixture_stats" in t1_stats
    pm = t1_stats["parent_mixture_stats"]
    assert pm["mode"] == "top_k_semantic"
    assert pm["top_k"] == 2
    assert pm["max_active_parents"] <= 2
    assert pm["mean_active_parents"] >= 1.0

    ps = prompt_statistics(m_full, t1_stats)
    assert "parent_mixture_summary" in ps
    assert ps["parent_mixture_summary"]["mode"] == "top_k_semantic"

    ckpt_t1 = out_full / "checkpoints" / "after_T1" / "state.pt"
    assert ckpt_t1.is_file()
    set_deterministic_seed(2021)
    m_resumed = DynaTreeCREModel(cfg)
    res_cont = DynaTreeContinualTrainer(m_resumed, cfg, stream, output_dir=tmp_path / "cont").run(
        resume_from=ckpt_t1
    )
    assert res_full["final_ncm_whole_accuracy"] == res_cont["final_ncm_whole_accuracy"]
    assert m_full.prompt_bank.relation_parent_mixtures == m_resumed.prompt_bank.relation_parent_mixtures
