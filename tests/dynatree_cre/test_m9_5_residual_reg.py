"""TDD suite for M9.5 / R: leaf L2 shrinkage, parent decorrelation, and leaf prompt dropout."""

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


def _make_m9_5_config(
    *,
    variant: str = "M9.5-R-TEST",
    leaf_l2_lambda: float = 0.0,
    leaf_decorr_lambda: float = 0.0,
    leaf_decorr_target: str = "parent",
    leaf_prompt_dropout: float = 0.0,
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
                "leaf_prompt_dropout": leaf_prompt_dropout,
            },
            "routing": {
                "strategy": "hybrid_tree_routing",
                "inference_mode": "candidate_rerank",
                "top_k": 5,
                "hybrid_cluster_gamma": 0.25,
                "rerank_fusion_lambda": 0.5,
            },
            "loss": {
                "classification": True,
                "leaf_l2_lambda": leaf_l2_lambda,
                "leaf_decorr_lambda": leaf_decorr_lambda,
                "leaf_decorr_target": leaf_decorr_target,
            },
            "training": {"epochs_per_task": epochs, "batch_size": 4, "eval_batch_size": 8, "device": "cpu"},
            "experiment": {"experiment_id": variant, "dataset": "synthetic", "seed": 2021},
        }
    )


def test_m9_5_config_validation_and_defaults() -> None:
    cfg = _make_m9_5_config()
    assert cfg.loss.leaf_l2_lambda == 0.0
    assert cfg.loss.leaf_decorr_lambda == 0.0
    assert cfg.loss.leaf_decorr_target == "parent"
    assert cfg.prompt.leaf_prompt_dropout == 0.0

    for target in ("cluster", "root", "parent"):
        c = _make_m9_5_config(leaf_l2_lambda=1e-3, leaf_decorr_lambda=0.1, leaf_decorr_target=target, leaf_prompt_dropout=0.05)
        rt = DynaTreeConfig.from_dict(c.to_dict())
        assert rt.loss.leaf_decorr_target == target
        assert rt.prompt.leaf_prompt_dropout == pytest.approx(0.05)

    with pytest.raises(ValueError, match="leaf_l2_lambda"):
        _make_m9_5_config(leaf_l2_lambda=-1e-4)
    with pytest.raises(ValueError, match="leaf_decorr_lambda"):
        _make_m9_5_config(leaf_decorr_lambda=float("nan"))
    with pytest.raises(ValueError, match="leaf_decorr_target"):
        _make_m9_5_config(leaf_decorr_target="sibling")
    for bad_p in (-0.1, 1.0, float("inf")):
        with pytest.raises(ValueError, match="leaf_prompt_dropout"):
            _make_m9_5_config(leaf_prompt_dropout=bad_p)


def test_residual_reg_loss_values_freeze_and_zero_norm_safety() -> None:
    from src.dynatree_cre.losses import compute_residual_regularization_loss

    tree = DynamicSemanticTree(rep_dim=4)
    tree_cfg = TreeConfig(threshold_mode="fixed", insertion_threshold=0.8)
    tree.initialize_from_t1(
        {1: _proto(1, [1.0, 0.0, 0.0, 0.0], 0)},
        config=tree_cfg,
        task_id=0,
    )
    pbank = HierarchicalPromptBank(prompt_length=2, hidden_size=4, config=PromptConfig(length=2))
    pbank.synchronize_with_tree(tree, task_id=0)
    pbank.apply_freeze_policy(task_id=0)

    cid = tree.nodes[tree.relation_to_node[1]].parent_id
    assert cid is not None
    with torch.no_grad():
        pbank.root_prompt.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))
        pbank.cluster_prompts[cid].copy_(torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))
        # Half aligned with root, half orthogonal -> cos(leaf, root) = 1/sqrt(2), cos(leaf, cluster) = 1/sqrt(2)
        pbank.leaf_prompts["rel_001"].copy_(torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))

    reg, stats = compute_residual_regularization_loss(
        pbank,
        tree,
        current_relation_ids=[1],
        l2_lambda=1.0,
        decorr_lambda=1.0,
        decorr_target="parent",
    )
    # mean squared of [1,1,0,0; 0,0,0,0] is 2/8 = 0.25; cos^2 with root = 0.5, cluster = 0.5 -> mean = 0.5
    assert stats["l2_loss"] == pytest.approx(0.25)
    assert stats["decorr_loss"] == pytest.approx(0.50)
    assert reg.item() == pytest.approx(0.75)

    # Verify gradients only touch active leaf, NEVER root or cluster (even if requires_grad=True at T1!)
    reg.backward()
    assert pbank.leaf_prompts["rel_001"].grad is not None
    assert pbank.root_prompt.grad is None
    assert pbank.cluster_prompts[cid].grad is None

    # Zero-norm leaf must NEVER produce NaN in cosine decorrelation
    pbank.zero_grad()
    with torch.no_grad():
        pbank.leaf_prompts["rel_001"].zero_()
    reg_zero, stats_zero = compute_residual_regularization_loss(
        pbank,
        tree,
        current_relation_ids=[1],
        l2_lambda=1.0,
        decorr_lambda=1.0,
        decorr_target="parent",
    )
    assert math.isfinite(reg_zero.item())
    assert stats_zero["decorr_loss"] == 0.0


def test_leaf_prompt_dropout_train_vs_eval_and_root_cluster_preserved() -> None:
    tree = DynamicSemanticTree(rep_dim=4)
    tree_cfg = TreeConfig(threshold_mode="fixed", insertion_threshold=0.8)
    tree.initialize_from_t1({1: _proto(1, [1.0, 0.0, 0.0, 0.0], 0)}, config=tree_cfg, task_id=0)

    pbank = HierarchicalPromptBank(
        prompt_length=4,
        hidden_size=16,
        config=PromptConfig(length=4, use_root_prompt=True, use_cluster_prompts=True, leaf_prompt_dropout=0.5),
    )
    pbank.synchronize_with_tree(tree, task_id=0)
    with torch.no_grad():
        pbank.root_prompt.zero_()
        for c in pbank.cluster_prompts.values():
            c.zero_()
        pbank.leaf_prompts["rel_001"].fill_(1.0)

    rel_t = torch.tensor([1, 1], dtype=torch.long)
    pbank.eval()
    eval_out = pbank.compose_for_relation_ids(rel_t, tree)
    assert torch.equal(eval_out, torch.ones_like(eval_out))

    pbank.train()
    torch.manual_seed(0)
    train_out = pbank.compose_for_relation_ids(rel_t, tree)
    # With p=0.5 dropout on ones, surviving entries are scaled to 2.0 and dropped entries are 0.0
    assert (train_out == 0.0).any() and (train_out == 2.0).any()

    # If leaf is zero and root is ones, root is NEVER dropped out!
    with torch.no_grad():
        pbank.root_prompt.fill_(3.0)
        pbank.leaf_prompts["rel_001"].zero_()
    train_root_only = pbank.compose_for_relation_ids(rel_t, tree)
    assert torch.equal(train_root_only, torch.full_like(train_root_only, 3.0))


def test_m9_5_zero_lambda_parity_curves_and_checkpoint_compat(tmp_path: Path) -> None:
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=3, train_shot=3, test_shot=2)
    cfg_base = _make_m9_5_config(variant="DT-C4.4")
    cfg_zero = _make_m9_5_config(
        variant="DT-C4.4", leaf_l2_lambda=0.0, leaf_decorr_lambda=0.0, leaf_prompt_dropout=0.0
    )

    set_deterministic_seed(2021)
    m_base = DynaTreeCREModel(cfg_base)
    res_base = DynaTreeContinualTrainer(m_base, cfg_base, stream, output_dir=tmp_path / "base").run()

    set_deterministic_seed(2021)
    m_zero = DynaTreeCREModel(cfg_zero)
    res_zero = DynaTreeContinualTrainer(m_zero, cfg_zero, stream, output_dir=tmp_path / "zero").run()

    assert res_base["final_ncm_whole_accuracy"] == res_zero["final_ncm_whole_accuracy"]
    assert res_base["stages"][1]["train_stats"]["epoch_losses"] == res_zero["stages"][1]["train_stats"]["epoch_losses"]
    assert len(res_base["stages"][1]["train_stats"]["epoch_losses"]) == 2

    for name, kw in (
        ("l2", {"leaf_l2_lambda": 1e-2}),
        ("decorr", {"leaf_decorr_lambda": 0.1, "leaf_decorr_target": "parent"}),
        ("dropout", {"leaf_prompt_dropout": 0.10}),
    ):
        cfg_reg = _make_m9_5_config(variant=f"M9.5-{name}", **kw)
        set_deterministic_seed(2021)
        m_reg = DynaTreeCREModel(cfg_reg)
        res_reg = DynaTreeContinualTrainer(m_reg, cfg_reg, stream, output_dir=tmp_path / name).run()
        assert res_reg["num_tasks_executed"] == 2
        t2_stats = res_reg["stages"][1]["train_stats"]
        assert math.isfinite(t2_stats["final_loss"])
        assert len(t2_stats["epoch_losses"]) == 2
        if "leaf_l2_lambda" in kw or "leaf_decorr_lambda" in kw:
            assert "residual_reg" in t2_stats

    # Legacy checkpoint compatibility when prompt/loss lack M9.5 fields
    ckpt = tmp_path / "legacy_m95.pt"
    legacy_cfg = cfg_base.to_dict()
    legacy_cfg["prompt"].pop("leaf_prompt_dropout", None)
    for k in ("leaf_l2_lambda", "leaf_decorr_lambda", "leaf_decorr_target"):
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
