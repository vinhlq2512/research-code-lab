#!/usr/bin/env python3
"""Entrypoint runner for DynaTree-CRE experiments (DT-C0 to DT-C4)."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dynatree_cre import (  # noqa: E402
    DynaTreeConfig,
    DynaTreeContinualTrainer,
    DynaTreeCREModel,
    load_protocol_v1_task_stream,
)


def get_git_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        info = {"commit": commit, "branch": branch}
        if patch := os.environ.get("CRE_M9_PATCH_SHA"):
            info["source_patch_sha256"] = patch
        return info
    except Exception as exc:
        return {"error": str(exc)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DynaTree-CRE MVP experiment")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu, mps, cuda, auto)")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--max-tasks", type=int, default=None, help="Limit number of tasks (smoke runs)")
    parser.add_argument(
        "--max-test-samples-per-task",
        type=int,
        default=None,
        help="Cap test samples per task (smoke runs)",
    )
    parser.add_argument("--epochs-override", type=int, default=None, help="Override epochs_per_task")
    parser.add_argument("--similarity-space", type=str, default=None)
    parser.add_argument("--retrieval-similarity-space", type=str, default=None)
    parser.add_argument("--threshold-mode", type=str, default=None)
    parser.add_argument("--insertion-threshold", type=float, default=None)
    parser.add_argument("--prompt-length", type=int, default=None)
    parser.add_argument("--routing-strategy", type=str, default=None)
    parser.add_argument("--inference-mode", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--rerank-fusion-mode", type=str, default=None)
    parser.add_argument("--rerank-fusion-lambda", type=float, default=None)
    parser.add_argument("--rerank-score-norm", type=str, default=None)
    parser.add_argument("--use-relation-description", action="store_true")
    parser.add_argument("--description-weight", type=float, default=None)
    parser.add_argument("--analytic-projection-mode", type=str, default=None)
    parser.add_argument("--analytic-projection-dim", type=int, default=None)
    parser.add_argument("--analytic-ridge-lambda", type=float, default=None)
    parser.add_argument("--use-query-adapter", action="store_true")
    parser.add_argument("--query-adapter-mode", type=str, default=None)
    parser.add_argument("--query-adapter-epochs", type=int, default=None)
    parser.add_argument("--query-adapter-lr", type=float, default=None)
    parser.add_argument("--query-adapter-drift-weight", type=float, default=None)
    parser.add_argument("--rerank-sweep", action="store_true", help="Evaluate K in {1,3,5,10} x fusion modes at end")
    parser.add_argument("--cluster-size-eta", type=float, default=None)
    parser.add_argument("--hybrid-cluster-gamma", type=float, default=None)
    parser.add_argument("--train-mode", type=str, default=None)
    parser.add_argument("--task-distribution", type=str, default=None)
    parser.add_argument("--transfer-enabled", action="store_true")
    parser.add_argument("--assignment-policy", type=str, default=None)
    parser.add_argument("--insertion-minimum-transfer", type=float, default=None)
    parser.add_argument("--probe-adaptation-steps", type=int, default=None)
    parser.add_argument("--probe-num-folds", type=int, default=None)
    parser.add_argument("--rejected-fallback-policy", type=str, default=None)
    parser.add_argument("--random-create-prob", type=float, default=None)
    parser.add_argument("--candidate-margin-weight", type=float, default=None)
    parser.add_argument("--candidate-margin", type=float, default=None)
    parser.add_argument("--candidate-margin-strategy", type=str, default=None)
    parser.add_argument("--leaf-l2-lambda", type=float, default=None)
    parser.add_argument("--leaf-decorr-lambda", type=float, default=None)
    parser.add_argument("--leaf-decorr-target", type=str, default=None)
    parser.add_argument("--leaf-prompt-dropout", type=float, default=None)
    parser.add_argument("--init-strategy", type=str, default=None)
    parser.add_argument("--semantic-init-eta", type=float, default=None)
    parser.add_argument("--cluster-parent-mode", type=str, default=None)
    parser.add_argument("--cluster-parent-top-k", type=int, default=None)
    parser.add_argument("--cluster-parent-temperature", type=float, default=None)
    parser.add_argument("--freeze-old-parent-mixtures", dest="freeze_old_parent_mixtures", action="store_true")
    parser.add_argument("--no-freeze-old-parent-mixtures", dest="freeze_old_parent_mixtures", action="store_false")
    parser.set_defaults(freeze_old_parent_mixtures=None)
    parser.add_argument("--backbone-revision", help="Pin the Hugging Face model and tokenizer revision")
    parser.add_argument("--m9-trace", action="store_true", help="Collect pre-clip prompt gradients and support accuracy")
    parser.add_argument("--m9-support-holdout", type=int, choices=range(5), help="Use one of five original support positions for development")
    parser.add_argument("--resume-from", type=str, default=None, help="Checkpoint state.pt to resume from")
    parser.add_argument("--allow-hub-download", action="store_true", help="Allow HF hub download if not cached")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    config = DynaTreeConfig.from_yaml(cfg_path)

    if args.output_dir is not None:
        config.experiment.output_dir = args.output_dir
    if args.device is not None:
        config.training.device = args.device
    if args.seed is not None:
        config.experiment.seed = int(args.seed)
    if args.epochs_override is not None:
        config.training.epochs_per_task = int(args.epochs_override)
    if args.similarity_space is not None:
        config.prototype.similarity_space = args.similarity_space
    if args.retrieval_similarity_space is not None:
        config.prototype.retrieval_similarity_space = args.retrieval_similarity_space
    if args.threshold_mode is not None:
        config.tree.threshold_mode = args.threshold_mode
    if args.insertion_threshold is not None:
        config.tree.insertion_threshold = float(args.insertion_threshold)
    if args.prompt_length is not None:
        config.prompt.length = int(args.prompt_length)
    if args.routing_strategy is not None:
        config.routing.strategy = args.routing_strategy
    if args.inference_mode is not None:
        config.routing.inference_mode = args.inference_mode
    if args.top_k is not None:
        config.routing.top_k = int(args.top_k)
    if args.rerank_fusion_mode is not None:
        config.routing.rerank_fusion_mode = args.rerank_fusion_mode
    if args.rerank_fusion_lambda is not None:
        config.routing.rerank_fusion_lambda = float(args.rerank_fusion_lambda)
    if args.rerank_score_norm is not None:
        config.routing.rerank_score_norm = args.rerank_score_norm
    if args.use_relation_description:
        config.prototype.use_relation_description = True
    if args.description_weight is not None:
        config.prototype.description_weight = float(args.description_weight)
    if args.analytic_projection_mode is not None:
        config.prototype.analytic_projection_mode = args.analytic_projection_mode
    if args.analytic_projection_dim is not None:
        config.prototype.analytic_projection_dim = int(args.analytic_projection_dim)
    if args.analytic_ridge_lambda is not None:
        config.prototype.analytic_ridge_lambda = float(args.analytic_ridge_lambda)
    if args.use_query_adapter:
        config.prototype.use_query_adapter = True
    if args.query_adapter_mode is not None:
        config.prototype.query_adapter_mode = args.query_adapter_mode
    if args.query_adapter_epochs is not None:
        config.prototype.query_adapter_epochs = int(args.query_adapter_epochs)
    if args.query_adapter_lr is not None:
        config.prototype.query_adapter_lr = float(args.query_adapter_lr)
    if args.query_adapter_drift_weight is not None:
        config.prototype.query_adapter_drift_weight = float(args.query_adapter_drift_weight)
    if args.cluster_size_eta is not None:
        config.routing.cluster_size_eta = float(args.cluster_size_eta)
    if args.hybrid_cluster_gamma is not None:
        config.routing.hybrid_cluster_gamma = float(args.hybrid_cluster_gamma)
    if args.train_mode is not None:
        config.routing.train_mode = args.train_mode
    if args.task_distribution is not None:
        config.experiment.task_distribution = args.task_distribution
    if args.transfer_enabled:
        config.transfer.enabled = True
    if args.assignment_policy is not None:
        config.transfer.assignment_policy = args.assignment_policy
    if args.insertion_minimum_transfer is not None:
        config.transfer.insertion_minimum_transfer = float(args.insertion_minimum_transfer)
    if args.probe_adaptation_steps is not None:
        config.transfer.probe_adaptation_steps = int(args.probe_adaptation_steps)
    if args.probe_num_folds is not None:
        config.transfer.probe_num_folds = int(args.probe_num_folds)
    if args.rejected_fallback_policy is not None:
        config.transfer.rejected_fallback_policy = args.rejected_fallback_policy
    if args.random_create_prob is not None:
        config.transfer.random_create_prob = float(args.random_create_prob)
    if args.candidate_margin_weight is not None:
        config.loss.candidate_margin_weight = float(args.candidate_margin_weight)
    if args.candidate_margin is not None:
        config.loss.candidate_margin = float(args.candidate_margin)
    if args.candidate_margin_strategy is not None:
        config.loss.candidate_margin_strategy = args.candidate_margin_strategy
    if args.leaf_l2_lambda is not None:
        config.loss.leaf_l2_lambda = float(args.leaf_l2_lambda)
    if args.leaf_decorr_lambda is not None:
        config.loss.leaf_decorr_lambda = float(args.leaf_decorr_lambda)
    if args.leaf_decorr_target is not None:
        config.loss.leaf_decorr_target = args.leaf_decorr_target
    if args.leaf_prompt_dropout is not None:
        config.prompt.leaf_prompt_dropout = float(args.leaf_prompt_dropout)
    if args.init_strategy is not None:
        config.prompt.init_strategy = args.init_strategy
    if args.semantic_init_eta is not None:
        config.prompt.semantic_init_eta = float(args.semantic_init_eta)
    if args.cluster_parent_mode is not None:
        config.prompt.cluster_parent_mode = args.cluster_parent_mode
    if args.cluster_parent_top_k is not None:
        config.prompt.cluster_parent_top_k = int(args.cluster_parent_top_k)
    if args.cluster_parent_temperature is not None:
        config.prompt.cluster_parent_temperature = float(args.cluster_parent_temperature)
    if args.freeze_old_parent_mixtures is not None:
        config.prompt.freeze_old_parent_mixtures = bool(args.freeze_old_parent_mixtures)
    config.validate()

    out_dir = Path(config.experiment.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    base_dir = Path(config.experiment.base_dir)
    if not base_dir.is_absolute():
        base_dir = REPO_ROOT / base_dir

    stream = load_protocol_v1_task_stream(
        base_dir=base_dir,
        split_subdir=config.experiment.split_subdir,
        task_order_strategy=config.experiment.task_order_strategy,
        task_distribution=config.experiment.task_distribution,
        seed=config.experiment.seed,
        train_shot=config.experiment.train_shot,
        test_shot=config.experiment.test_shot,
        max_seq_length=config.prototype.max_seq_length,
        max_tasks=args.max_tasks,
        max_test_samples_per_task=args.max_test_samples_per_task,
    )

    git_info = get_git_info()
    if args.backbone_revision:
        git_info["backbone_revision"] = args.backbone_revision
    if args.m9_support_holdout is not None:
        if not args.m9_trace:
            raise ValueError("--m9-support-holdout requires --m9-trace.")
        from src.dynatree_cre.error_analysis import build_support_holdout_stream

        stream = build_support_holdout_stream(stream, args.m9_support_holdout)
        git_info["support_holdout_index"] = args.m9_support_holdout

    if args.m9_trace:
        from src.dynatree_cre.error_analysis import audit_split_overlap
        from src.dynatree_cre.trainer import set_deterministic_seed

        overlap = audit_split_overlap(stream)
        if overlap["unique_marked_inputs"]:
            raise ValueError(f"M9 train/evaluation split overlap: {overlap}")
        if config.prototype.encoder != "synthetic_tiny" and not args.backbone_revision:
            raise ValueError("M9 traces require --backbone-revision.")
        if args.resume_from is not None:
            from src.dynatree_cre.error_analysis import verify_m9_resume

            path = REPO_ROOT / args.resume_from
            verify_m9_resume(path, config, stream, git_info)
        set_deterministic_seed(config.experiment.seed)

    model = DynaTreeCREModel(
        config, local_files_only=not args.allow_hub_download, backbone_revision=args.backbone_revision
    )
    run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trainer = DynaTreeContinualTrainer(
        model=model,
        config=config,
        stream=stream,
        output_dir=out_dir,
        run_id=run_id,
        git_info=git_info,
        collect_prompt_gradients=args.m9_trace,
    )

    resume_path = None
    if args.resume_from is not None:
        rp = Path(args.resume_from)
        resume_path = rp if rp.is_absolute() else REPO_ROOT / rp

    metrics = trainer.run(resume_from=resume_path)
    if args.rerank_sweep:
        trainer.evaluate_rerank_sweep()
    print(json.dumps({
        "variant": metrics["variant"],
        "dataset": metrics["dataset"],
        "num_tasks_executed": metrics["num_tasks_executed"],
        "final_cosine_whole_accuracy": round(metrics["final_cosine_whole_accuracy"], 6),
        "final_ncm_whole_accuracy": round(metrics["final_ncm_whole_accuracy"], 6),
        "final_oracle_cosine_whole_accuracy": (
            round(metrics["final_oracle_cosine_whole_accuracy"], 6)
            if metrics["final_oracle_cosine_whole_accuracy"] is not None
            else None
        ),
        "cosine_summary": metrics["cosine_summary"],
        "ncm_summary": metrics["ncm_summary"],
        "final_tree_metrics": metrics["final_tree_metrics"],
        "output_dir": str(out_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
