#!/usr/bin/env python3
"""M8.2 Smoke & Runtime Benchmark: Train T1 semantically, then probe T1 clusters -> T2 relations."""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from dataclasses import replace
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
    set_deterministic_seed,
)
from src.dynatree_cre.checkpoint import write_json  # noqa: E402
from src.dynatree_cre.transfer.probe import evaluate_task_transfer_matrix  # noqa: E402


def get_git_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        return {"commit": commit, "branch": branch}
    except Exception as exc:
        return {"error": str(exc)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run M8.2 Direct Transfer Probe Smoke (T1 -> T2)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--adaptation-steps", type=int, default=None)
    parser.add_argument(
        "--classifier-protocol",
        type=str,
        default=None,
        choices=["shared_probe", "candidate_ncm"],
    )
    parser.add_argument("--allow-hub-download", action="store_true")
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
    if args.adaptation_steps is not None:
        config.transfer.probe_adaptation_steps = int(args.adaptation_steps)
    if args.classifier_protocol is not None:
        config.transfer.probe_classifier_protocol = args.classifier_protocol
    config.validate()

    out_dir = Path(config.experiment.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    base_dir = Path(config.experiment.base_dir)
    if not base_dir.is_absolute():
        base_dir = REPO_ROOT / base_dir

    set_deterministic_seed(config.experiment.seed)
    full_stream = load_protocol_v1_task_stream(
        base_dir=base_dir,
        split_subdir=config.experiment.split_subdir,
        task_order_strategy=config.experiment.task_order_strategy,
        task_distribution=config.experiment.task_distribution,
        seed=config.experiment.seed,
        train_shot=config.experiment.train_shot,
        test_shot=config.experiment.test_shot,
        max_seq_length=config.prototype.max_seq_length,
        max_tasks=2,
    )
    t1_only = replace(full_stream, tasks=[full_stream.tasks[0]])
    t2_task = full_stream.tasks[1]

    model = DynaTreeCREModel(config, local_files_only=not args.allow_hub_download)
    run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    t1_dir = out_dir / "t1_bootstrap"
    trainer = DynaTreeContinualTrainer(
        model=model,
        config=config,
        stream=t1_only,
        output_dir=t1_dir,
        run_id=run_id,
        git_info=get_git_info(),
    )
    t_t1 = time.perf_counter()
    t1_metrics = trainer.run()
    t1_sec = float(time.perf_counter() - t_t1)

    # Extract T2 prototypes strictly from T2 train_samples (Phase B)
    trainer._phase_a_validate_task(t2_task)
    t2_protos = trainer._phase_b_build_prototypes(t2_task)

    frozen_before = model.snapshot_frozen_state()
    model.query_encoder.reset_forward_counters()
    t_probe = time.perf_counter()
    probe_dir = out_dir / "t2_probe_diagnostics"
    probe_summary = evaluate_task_transfer_matrix(
        model=model,
        task=t2_task,
        new_prototypes=t2_protos,
        transfer_cfg=config.transfer,
        max_seq_length=config.prototype.max_seq_length,
        seed=config.experiment.seed,
        output_dir=probe_dir,
    )
    probe_sec = float(time.perf_counter() - t_probe)
    model.assert_frozen_unchanged(frozen_before)

    config.save_yaml(out_dir / "resolved_config.yaml")
    write_json(
        out_dir / "manifest.json",
        {
            "run_id": run_id,
            "experiment_id": config.experiment.experiment_id,
            "dataset": config.experiment.dataset,
            "dataset_fingerprint": full_stream.dataset_fingerprint,
            "task_order_fingerprint": full_stream.task_order_fingerprint,
            "git_info": get_git_info(),
            "t1_train_eval_sec": t1_sec,
            "t2_probe_wall_sec": probe_sec,
            "probe_bert_sample_forwards": int(model.query_encoder.prompted_forward_samples),
            "t1_ncm_acc": t1_metrics["final_ncm_whole_accuracy"],
            "memory_policy": "rehearsal_free_strict_zero_test_leakage",
        },
    )
    print(
        json.dumps(
            {
                "t1_ncm_acc": round(float(t1_metrics["final_ncm_whole_accuracy"]), 4),
                "t1_train_eval_sec": round(t1_sec, 2),
                "t2_probe_wall_sec": round(probe_sec, 2),
                "probe_bert_sample_forwards": int(model.query_encoder.prompted_forward_samples),
                "probe_summary": probe_summary,
                "output_dir": str(probe_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
