"""TDD suite for M9.3 / I: semantic residual init, norm-matched random control, and convergence stats."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dynatree_cre.benchmark import build_synthetic_task_stream
from src.dynatree_cre.checkpoint import load_dynatree_checkpoint
from src.dynatree_cre.config import DynaTreeConfig, PromptConfig, TreeConfig
from src.dynatree_cre.model import DynaTreeCREModel
from src.dynatree_cre.prompt_bank import HierarchicalPromptBank
from src.dynatree_cre.prototype_bank import RelationPrototype, l2_normalize_np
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


def _make_m9_3_config(
    *,
    variant: str = "M9.3-I-TEST",
    init_strategy: str = "normal",
    semantic_init_eta: float = 0.01,
    epochs: int = 2,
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
                "use_cluster_prompts": True,
                "init_strategy": init_strategy,
                "semantic_init_eta": semantic_init_eta,
            },
            "routing": {
                "strategy": "hybrid_tree_routing",
                "inference_mode": "candidate_rerank",
                "top_k": 5,
                "hybrid_cluster_gamma": 0.25,
                "rerank_fusion_lambda": 0.5,
            },
            "training": {"epochs_per_task": epochs, "batch_size": 4, "eval_batch_size": 8, "device": "cpu"},
            "experiment": {"experiment_id": variant, "dataset": "synthetic", "seed": 2021},
        }
    )


def test_m9_3_config_validation_and_defaults() -> None:
    cfg = _make_m9_3_config()
    assert cfg.prompt.init_strategy == "normal"
    assert cfg.prompt.semantic_init_eta == pytest.approx(0.01)

    for strat in ("normal", "zero_leaf", "embedding_stats", "semantic_desc", "random_norm_matched"):
        c = _make_m9_3_config(init_strategy=strat, semantic_init_eta=0.05)
        rt = DynaTreeConfig.from_dict(c.to_dict())
        assert rt.prompt.init_strategy == strat
        assert rt.prompt.semantic_init_eta == pytest.approx(0.05)

    with pytest.raises(ValueError, match="init_strategy"):
        _make_m9_3_config(init_strategy="bad_init")
    for bad_eta in (0.0, -0.05, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="semantic_init_eta"):
            _make_m9_3_config(semantic_init_eta=bad_eta)


def test_semantic_desc_vs_random_norm_matched_exact_norm_and_no_leakage() -> None:
    tree = DynamicSemanticTree(rep_dim=4)
    tree_cfg = TreeConfig(threshold_mode="fixed", insertion_threshold=0.8)
    tree.initialize_from_t1(
        {1: _proto(1, [1.0, 0.0, 0.0, 0.0], 0), 2: _proto(2, [0.0, 1.0, 0.0, 0.0], 0)},
        config=tree_cfg,
        task_id=0,
    )

    eta = 0.05
    L, d = 8, 16
    target_norm = eta * math.sqrt(L * d)

    # Mock seen token embeddings [K, d] for task 0 only (rel 1 & 2)
    seen_toks_t1 = {
        1: torch.randn(3, d),
        2: torch.randn(2, d),
    }

    pb_sem = HierarchicalPromptBank(
        prompt_length=L,
        hidden_size=d,
        config=PromptConfig(length=L, init_strategy="semantic_desc", semantic_init_eta=eta),
    )
    pb_sem.synchronize_with_tree(tree, task_id=0, relation_token_embeddings=seen_toks_t1)

    pb_rnd = HierarchicalPromptBank(
        prompt_length=L,
        hidden_size=d,
        config=PromptConfig(length=L, init_strategy="random_norm_matched", semantic_init_eta=eta),
    )
    pb_rnd.synchronize_with_tree(tree, task_id=0)

    for rel_id in (1, 2):
        lid = tree.relation_to_node[rel_id]
        sem_norm = float(pb_sem.leaf_prompts[lid].norm().item())
        rnd_norm = float(pb_rnd.leaf_prompts[lid].norm().item())
        assert sem_norm == pytest.approx(target_norm, rel=1e-4)
        assert rnd_norm == pytest.approx(target_norm, rel=1e-4)
        assert sem_norm == pytest.approx(rnd_norm, rel=1e-5)

    # Identical token embeddings for two relations would collapse to same direction unless centered;
    # centering opposite vectors across T1 keeps them distinct and zero-centered.
    assert torch.allclose(
        pb_sem.leaf_prompts["rel_001"] + pb_sem.leaf_prompts["rel_002"],
        torch.zeros_like(pb_sem.leaf_prompts["rel_001"]),
        atol=1e-4,
    )

    # Causal invariance: T1 leaves remain unchanged when T2 is added!
    snap_t1 = pb_sem.leaf_prompts["rel_001"].detach().clone()
    tree.insert_task_relations({3: _proto(3, [0.0, 0.0, 1.0, 0.0], 1)}, task_id=1, config=tree_cfg)
    pb_sem.synchronize_with_tree(tree, task_id=1, relation_token_embeddings={3: torch.randn(4, d)})
    assert torch.equal(pb_sem.leaf_prompts["rel_001"].detach(), snap_t1)
    assert pb_sem.leaf_prompts["rel_003"].norm().item() == pytest.approx(target_norm, rel=1e-4)


def test_m9_3_parity_before_after_stats_and_checkpoint_compat(tmp_path: Path) -> None:
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=3, train_shot=3, test_shot=2)
    cfg_norm = _make_m9_3_config(variant="DT-C4.4", init_strategy="normal")
    set_deterministic_seed(2021)
    m_norm = DynaTreeCREModel(cfg_norm)
    res_norm = DynaTreeContinualTrainer(m_norm, cfg_norm, stream, output_dir=tmp_path / "normal").run()
    assert "leaf_init_stats" in res_norm["stages"][1]["train_stats"]

    for strat in ("zero_leaf", "embedding_stats", "semantic_desc", "random_norm_matched"):
        cfg_s = _make_m9_3_config(variant=f"M9.3-{strat}", init_strategy=strat, semantic_init_eta=0.05)
        set_deterministic_seed(2021)
        m_s = DynaTreeCREModel(cfg_s)
        res_s = DynaTreeContinualTrainer(m_s, cfg_s, stream, output_dir=tmp_path / strat).run()
        assert res_s["num_tasks_executed"] == 2
        st = res_s["stages"][1]["train_stats"]["leaf_init_stats"]
        assert st["strategy"] == strat
        assert len(res_s["stages"][1]["train_stats"]["epoch_losses"]) == 2
        if strat in ("semantic_desc", "random_norm_matched"):
            expected_norm = 0.05 * math.sqrt(cfg_s.prompt.length * m_s.hidden_size)
            assert st["mean_init_norm"] == pytest.approx(expected_norm, rel=1e-4)

    # Test resume with semantic_desc (extra_state saves seen description sum/count cleanly)
    cfg_sem = _make_m9_3_config(variant="M9.3-sem-resume", init_strategy="semantic_desc", semantic_init_eta=0.05)
    set_deterministic_seed(2021)
    m_sem = DynaTreeCREModel(cfg_sem)
    res_full = DynaTreeContinualTrainer(m_sem, cfg_sem, stream, output_dir=tmp_path / "sem_full").run()
    ckpt_t1 = tmp_path / "sem_full" / "checkpoints/after_T1/state.pt"
    set_deterministic_seed(2021)
    m_resumed = DynaTreeCREModel(cfg_sem)
    res_cont = DynaTreeContinualTrainer(m_resumed, cfg_sem, stream, output_dir=tmp_path / "sem_cont").run(resume_from=ckpt_t1)
    assert res_full["final_ncm_whole_accuracy"] == res_cont["final_ncm_whole_accuracy"]

    # Legacy checkpoint compat without semantic_init_eta
    ckpt_leg = tmp_path / "legacy_m93.pt"
    leg_cfg = cfg_norm.to_dict()
    leg_cfg["prompt"].pop("semantic_init_eta", None)
    torch.save(
        {
            "completed_task_id": 1,
            "config": leg_cfg,
            "dataset_fingerprint": stream.dataset_fingerprint,
            "task_order_fingerprint": stream.task_order_fingerprint,
            "model_state": m_norm.export_state(),
            "stage_records": [],
            "rng_state": load_dynatree_checkpoint.__globals__["capture_rng_state"](),
        },
        ckpt_leg,
    )
    load_dynatree_checkpoint(
        ckpt_leg,
        cfg_norm,
        DynaTreeCREModel(cfg_norm),
        stream.dataset_fingerprint,
        stream.task_order_fingerprint,
    )
