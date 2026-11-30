"""Tests for M9.8 / C: component combination, leave-one-out, and Enhanced Flat controls."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src.dynatree_cre.benchmark import build_synthetic_task_stream
from src.dynatree_cre.config import DynaTreeConfig
from src.dynatree_cre.error_analysis import collect_stage_diagnostics, prompt_statistics, summarize_candidate_records
from src.dynatree_cre.model import DynaTreeCREModel
from src.dynatree_cre.trainer import DynaTreeContinualTrainer, set_deterministic_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "dynatree_cre"

FROZEN_M9_8_CONFIGS = [
    "m9_8_c_core_fewrel_fold4_seed2021.yaml",
    "m9_8_c_core_no_sc_fewrel_fold4_seed2021.yaml",
    "m9_8_c_core_no_l2_fewrel_fold4_seed2021.yaml",
    "m9_8_c_flat_core_nat_fewrel_fold4_seed2021.yaml",
    "m9_8_c_flat_core_rm_fewrel_fold4_seed2021.yaml",
    "m9_8_c_full_fewrel_fold4_seed2021.yaml",
    "m9_8_c_full_no_sc_fewrel_fold4_seed2021.yaml",
    "m9_8_c_flat_full_rm_fewrel_fold4_seed2021.yaml",
]


def _make_m9_8_config(
    *,
    variant: str = "M9.8-C-TEST",
    use_hierarchy_prompts: bool = True,
    use_sc: bool = True,
    l2_lambda: float = 0.01,
    use_psem: bool = False,
    rerank_score_norm: str = "minmax",
    routing_strategy: str = "hybrid_tree_routing",
    hybrid_gamma: float = 0.25,
) -> DynaTreeConfig:
    return DynaTreeConfig.from_dict(
        {
            "method": {"variant": variant},
            "prototype": {
                "encoder": "synthetic_tiny",
                "max_seq_length": 32,
                "similarity_space": "t1_centered_cosine",
                "retrieval_similarity_space": "raw_cosine",
                "use_relation_description": use_psem,
                "description_weight": 0.25,
            },
            "prompt": {
                "length": 8,
                "init_strategy": "normal",
                "use_root_prompt": use_hierarchy_prompts,
                "use_cluster_prompts": use_hierarchy_prompts,
                "cluster_parent_mode": "top_k_semantic" if (use_hierarchy_prompts and use_sc) else "hard",
                "cluster_parent_top_k": 3 if (use_hierarchy_prompts and use_sc) else 1,
                "cluster_parent_temperature": 0.2,
                "freeze_old_parent_mixtures": True,
            },
            "routing": {
                "strategy": routing_strategy,
                "inference_mode": "candidate_rerank",
                "top_k": 5,
                "hybrid_cluster_gamma": hybrid_gamma,
                "rerank_fusion_mode": "fusion",
                "rerank_fusion_lambda": 0.5,
                "rerank_score_norm": rerank_score_norm,
                "rerank_train_cand_k": 4,
            },
            "loss": {"leaf_l2_lambda": l2_lambda},
            "training": {"epochs_per_task": 2, "batch_size": 4, "eval_batch_size": 8, "device": "cpu"},
            "experiment": {"experiment_id": variant, "dataset": "synthetic", "seed": 2021},
        }
    )


def test_m9_8_cli_supports_rerank_score_norm() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "experiments" / "run_dynatree_cre.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--rerank-score-norm" in proc.stdout


def test_m9_8_frozen_configs_and_paired_controls() -> None:
    loaded: dict[str, DynaTreeConfig] = {}
    for fname in FROZEN_M9_8_CONFIGS:
        p = CONFIG_DIR / fname
        assert p.is_file(), f"Missing frozen M9.8 config: {p}"
        cfg = DynaTreeConfig.from_yaml(p)
        cfg.validate()
        loaded[fname] = cfg

    core = loaded["m9_8_c_core_fewrel_fold4_seed2021.yaml"]
    core_no_sc = loaded["m9_8_c_core_no_sc_fewrel_fold4_seed2021.yaml"]
    core_no_l2 = loaded["m9_8_c_core_no_l2_fewrel_fold4_seed2021.yaml"]
    flat_core_nat = loaded["m9_8_c_flat_core_nat_fewrel_fold4_seed2021.yaml"]
    flat_core_rm = loaded["m9_8_c_flat_core_rm_fewrel_fold4_seed2021.yaml"]
    full = loaded["m9_8_c_full_fewrel_fold4_seed2021.yaml"]
    full_no_sc = loaded["m9_8_c_full_no_sc_fewrel_fold4_seed2021.yaml"]
    flat_full_rm = loaded["m9_8_c_flat_full_rm_fewrel_fold4_seed2021.yaml"]

    for cfg in loaded.values():
        assert cfg.training.epochs_per_task == 15
        assert cfg.experiment.seed == 2021
        assert cfg.routing.rerank_score_norm == "minmax"

    # C-CORE axes
    assert core.prompt.cluster_parent_mode == "top_k_semantic" and core.prompt.cluster_parent_top_k == 3
    assert core.loss.leaf_l2_lambda == pytest.approx(0.01)
    assert core.prototype.use_relation_description is False

    # LOO checks
    assert core_no_sc.prompt.cluster_parent_mode == "hard" and core_no_sc.loss.leaf_l2_lambda == pytest.approx(0.01)
    assert core_no_l2.prompt.cluster_parent_mode == "top_k_semantic" and core_no_l2.loss.leaf_l2_lambda == pytest.approx(0.0)
    assert full.prototype.use_relation_description is True and full.prototype.description_weight == pytest.approx(0.25)
    assert full_no_sc.prompt.cluster_parent_mode == "hard" and full_no_sc.prototype.use_relation_description is True

    # Enhanced Flat controls
    assert flat_core_nat.prompt.use_root_prompt is False and flat_core_nat.prompt.use_cluster_prompts is False
    assert flat_core_nat.routing.strategy == "flat_soft_topk" and flat_core_nat.routing.hybrid_cluster_gamma == pytest.approx(0.0)
    assert flat_core_nat.loss.leaf_l2_lambda == pytest.approx(0.01)

    assert flat_core_rm.prompt.use_root_prompt is False and flat_core_rm.prompt.use_cluster_prompts is False
    assert flat_core_rm.routing.strategy == "hybrid_tree_routing" and flat_core_rm.routing.hybrid_cluster_gamma == pytest.approx(0.25)
    assert flat_core_rm.loss.leaf_l2_lambda == pytest.approx(0.01)

    assert flat_full_rm.prompt.use_root_prompt is False and flat_full_rm.prompt.use_cluster_prompts is False
    assert flat_full_rm.prototype.use_relation_description is True and flat_full_rm.loss.leaf_l2_lambda == pytest.approx(0.01)


def test_m9_8_retrieval_match_control_and_combo_resume_parity(tmp_path: Path) -> None:
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=3, train_shot=3, test_shot=2)

    cfg_core = _make_m9_8_config(variant="C-CORE", use_hierarchy_prompts=True, use_sc=True, l2_lambda=0.01)
    cfg_flat_rm = _make_m9_8_config(
        variant="C-FLAT-CORE-RM",
        use_hierarchy_prompts=False,
        use_sc=False,
        l2_lambda=0.01,
        routing_strategy="hybrid_tree_routing",
        hybrid_gamma=0.25,
    )
    cfg_flat_nat = _make_m9_8_config(
        variant="C-FLAT-CORE-NAT",
        use_hierarchy_prompts=False,
        use_sc=False,
        l2_lambda=0.01,
        routing_strategy="flat_soft_topk",
        hybrid_gamma=0.0,
    )
    cfg_full = _make_m9_8_config(
        variant="C-FULL",
        use_hierarchy_prompts=True,
        use_sc=True,
        l2_lambda=0.01,
        use_psem=True,
    )

    set_deterministic_seed(2021)
    m_core = DynaTreeCREModel(cfg_core)
    res_core = DynaTreeContinualTrainer(m_core, cfg_core, stream, output_dir=tmp_path / "core").run()

    set_deterministic_seed(2021)
    m_flat_rm = DynaTreeCREModel(cfg_flat_rm)
    res_flat_rm = DynaTreeContinualTrainer(m_flat_rm, cfg_flat_rm, stream, output_dir=tmp_path / "flat_rm").run()

    set_deterministic_seed(2021)
    m_flat_nat = DynaTreeCREModel(cfg_flat_nat)
    res_flat_nat = DynaTreeContinualTrainer(m_flat_nat, cfg_flat_nat, stream, output_dir=tmp_path / "flat_nat").run()

    # Exact retrieval-matched invariant between C-CORE and C-FLAT-CORE-RM
    assert (
        res_core["stages"][1]["eval_stats"]["retrieval_old_vs_new"]["retrieval_all_top1_acc"]
        == res_flat_rm["stages"][1]["eval_stats"]["retrieval_old_vs_new"]["retrieval_all_top1_acc"]
    )
    assert (
        res_core["stages"][1]["eval_stats"]["retrieval_old_vs_new"]["retrieval_all_recall_at_5"]
        == res_flat_rm["stages"][1]["eval_stats"]["retrieval_old_vs_new"]["retrieval_all_recall_at_5"]
    )
    ps_flat = prompt_statistics(m_flat_nat, res_flat_nat["stages"][1]["train_stats"])
    assert ps_flat["root_norm"] is None
    assert ps_flat["norm_summary"]["mean_raw_cluster_norm"] == pytest.approx(0.0)
    assert res_flat_nat["stages"][1]["train_stats"]["residual_reg"]["mean_l2_loss"] > 0.0

    # C-FULL end-to-end + error analysis + checkpoint resume parity
    set_deterministic_seed(2021)
    m_full = DynaTreeCREModel(cfg_full)
    out_full = tmp_path / "full"
    res_full = DynaTreeContinualTrainer(m_full, cfg_full, stream, output_dir=out_full).run()
    assert res_full["stages"][1]["train_stats"]["parent_mixture_stats"]["mode"] == "top_k_semantic"
    assert res_full["stages"][1]["train_stats"]["residual_reg"]["mean_l2_loss"] > 0.0
    ea_full = summarize_candidate_records(collect_stage_diagnostics(m_full, stream, stage=1))
    assert ea_full["samples"] > 0

    ckpt_t1 = out_full / "checkpoints" / "after_T1" / "state.pt"
    set_deterministic_seed(2021)
    m_resumed = DynaTreeCREModel(cfg_full)
    res_cont = DynaTreeContinualTrainer(m_resumed, cfg_full, stream, output_dir=tmp_path / "full_cont").run(
        resume_from=ckpt_t1
    )
    assert res_full["final_ncm_whole_accuracy"] == res_cont["final_ncm_whole_accuracy"]
