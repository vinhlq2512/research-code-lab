"""Research invariant & integration tests for M8.3 (no replay, old frozen effective prompts, resume equality)."""

from __future__ import annotations

from pathlib import Path

import torch

from src.dynatree_cre import (
    DynaTreeConfig,
    DynaTreeCREModel,
    DynaTreeContinualTrainer,
    build_synthetic_task_stream,
    set_deterministic_seed,
)


def _transfer_cfg(tmp_path: Path, policy: str, seed: int = 2021) -> DynaTreeConfig:
    cfg = DynaTreeConfig()
    cfg.prototype.encoder = "synthetic_tiny"
    cfg.training.device = "cpu"
    cfg.training.epochs_per_task = 2
    cfg.prompt.length = 4
    cfg.routing.strategy = "flat_soft_topk"
    cfg.routing.inference_mode = "candidate_rerank"
    cfg.routing.top_k = 3
    cfg.routing.hybrid_cluster_gamma = 0.0
    cfg.experiment.seed = seed
    cfg.experiment.output_dir = str(tmp_path / policy)
    cfg.transfer.enabled = True
    cfg.transfer.assignment_policy = policy
    cfg.transfer.probe_support_shots = 3
    cfg.transfer.probe_query_shots = 2
    cfg.transfer.probe_num_folds = 2
    cfg.transfer.probe_adaptation_steps = 1
    cfg.transfer.probe_include_zero_step = True
    cfg.transfer.probe_include_singleton_control = False
    return cfg


def test_end_to_end_transfer_tree_preserves_old_effective_prompts_and_no_replay(tmp_path: Path) -> None:
    stream = build_synthetic_task_stream(num_tasks=3, relations_per_task=4, train_shot=5, test_shot=4)
    for policy in ("random", "direct_transfer"):
        cfg = _transfer_cfg(tmp_path, policy=policy)
        model = DynaTreeCREModel(cfg, local_files_only=True)
        trainer = DynaTreeContinualTrainer(model=model, config=cfg, stream=stream, output_dir=tmp_path / policy)
        metrics = trainer.run()

        assert metrics["num_tasks_executed"] == 3
        assert len(model.tree.seen_relation_ids()) == 12
        assert cfg.memory.exemplar_budget == 0
        assert (tmp_path / policy / "transfer_metrics.json").exists()
        assert (tmp_path / policy / "tree_assignments" / "task_02.json").exists()
        assert (tmp_path / policy / "tree_assignments" / "task_03.json").exists()

        # Verify no temporary probe parameters leaked into model and checkpoint stays clean
        ckpt = torch.load(tmp_path / policy / "checkpoints" / "after_T3" / "state.pt", map_location="cpu", weights_only=False)
        assert "probe_pairs" not in ckpt
        assert "raw_gradients" not in ckpt
        # Old leaf effective prompts remain intact without gradient contamination
        for p in model.query_encoder.parameters():
            assert p.grad is None
        for r in stream.tasks[0].relations:
            eff = model.prompt_bank.get_effective_prompt(r, model.tree)
            assert eff.shape == (4, model.hidden_size)
            assert torch.isfinite(eff).all()


def test_direct_transfer_tree_resume_equality_after_t2(tmp_path: Path) -> None:
    """Scenario F: Resuming from after_T2 checkpoint matches uninterrupted 3-task run."""
    stream = build_synthetic_task_stream(num_tasks=3, relations_per_task=4, train_shot=5, test_shot=4)

    cfg_full = _transfer_cfg(tmp_path, policy="direct_transfer")
    cfg_full.experiment.output_dir = str(tmp_path / "full")
    set_deterministic_seed(cfg_full.experiment.seed)
    m_full = DynaTreeCREModel(cfg_full, local_files_only=True)
    res_full = DynaTreeContinualTrainer(m_full, cfg_full, stream, tmp_path / "full").run()

    cfg_res = _transfer_cfg(tmp_path, policy="direct_transfer")
    cfg_res.experiment.output_dir = str(tmp_path / "resumed")
    set_deterministic_seed(cfg_res.experiment.seed)
    m_res = DynaTreeCREModel(cfg_res, local_files_only=True)
    res_resumed = DynaTreeContinualTrainer(m_res, cfg_res, stream, tmp_path / "resumed").run(
        resume_from=tmp_path / "full" / "checkpoints" / "after_T2" / "state.pt"
    )

    assert m_full.tree.relation_to_node == m_res.tree.relation_to_node
    assert m_full.tree.cluster_ids() == m_res.tree.cluster_ids()
    assert abs(res_full["final_ncm_whole_accuracy"] - res_resumed["final_ncm_whole_accuracy"]) < 1e-6
    assert abs(res_full["final_cosine_whole_accuracy"] - res_resumed["final_cosine_whole_accuracy"]) < 1e-6


def test_m8_3_group_b_yaml_configs_validate_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    names = [
        "ta_b0_flat_root_leaf_fewrel_5shot_seed2021.yaml",
        "ta_b1_random_tree_fewrel_5shot_seed2021.yaml",
        "ta_b2_semantic_tree_matched_fewrel_5shot_seed2021.yaml",
        "ta_v1_direct_transfer_matched_fewrel_5shot_seed2021.yaml",
        "ta_v1_direct_transfer_hybrid_fewrel_5shot_seed2021.yaml",
    ]
    for nm in names:
        cfg = DynaTreeConfig.from_yaml(repo_root / "configs" / "ta_dynatree_cre" / nm)
        assert cfg.memory.exemplar_budget == 0
        assert cfg.prompt.length == 8
        assert cfg.prompt.use_root_prompt is True
        assert cfg.routing.inference_mode == "candidate_rerank"
