#!/usr/bin/env python3
"""M8.1 CLI Diagnostic Runner: Gradient Alignment (TA-G1) & Directional Lookahead (TA-G2)."""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.protocol_v1_loader import collate_samples_for_bert  # noqa: E402
from src.dynatree_cre import (  # noqa: E402
    DynaTreeConfig,
    DynaTreeCREModel,
    load_protocol_v1_task_stream,
    set_deterministic_seed,
)
from src.dynatree_cre.checkpoint import write_json  # noqa: E402
from src.dynatree_cre.transfer.diagnostics import run_m8_1_gradient_diagnostics  # noqa: E402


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
    parser = argparse.ArgumentParser(description="Run M8.1 Gradient Affinity Diagnostic")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--task-index", type=int, default=0, help="Target task index (0-based, default 0 for T1)")
    parser.add_argument("--probe-reference-mode", type=str, default=None, choices=["init_snapshot", "warmup_snapshot"])
    parser.add_argument("--lookahead-step-mode", type=str, default=None, choices=["raw", "normalized"])
    parser.add_argument("--lookahead-eta", type=float, default=None)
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
    if args.probe_reference_mode is not None:
        config.transfer.probe_reference_mode = args.probe_reference_mode
    if args.lookahead_step_mode is not None:
        config.transfer.lookahead_step_mode = args.lookahead_step_mode
    if args.lookahead_eta is not None:
        config.transfer.lookahead_eta = float(args.lookahead_eta)
    config.validate()

    out_dir = Path(config.experiment.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    base_dir = Path(config.experiment.base_dir)
    if not base_dir.is_absolute():
        base_dir = REPO_ROOT / base_dir

    set_deterministic_seed(config.experiment.seed)
    stream = load_protocol_v1_task_stream(
        base_dir=base_dir,
        split_subdir=config.experiment.split_subdir,
        task_order_strategy=config.experiment.task_order_strategy,
        task_distribution=config.experiment.task_distribution,
        seed=config.experiment.seed,
        train_shot=config.experiment.train_shot,
        test_shot=config.experiment.test_shot,
        max_seq_length=config.prototype.max_seq_length,
        max_tasks=args.task_index + 1,
    )
    task = stream.tasks[args.task_index]

    model = DynaTreeCREModel(config, local_files_only=not args.allow_hub_download)
    # Populate raw & centered prototypes strictly from current task train samples
    by_rel: dict[int, list[torch.Tensor]] = {r: [] for r in task.relations}
    rel_names = {r: n for r, n in zip(task.relations, task.relation_names)}
    bs = config.training.eval_batch_size
    for i in range(0, len(task.train_samples), bs):
        chunk = task.train_samples[i : i + bs]
        batch = collate_samples_for_bert(
            chunk, tokenizer=model.query_encoder.tokenizer, device=model.device, max_seq_length=config.prototype.max_seq_length
        )
        q = model.encode_stationary_queries(
            batch["input_ids"], batch["attention_mask"], batch["e1_indices"], batch["e2_indices"]
        )
        for row_idx, s in enumerate(chunk):
            by_rel[s.relation_id].append(q[row_idx : row_idx + 1].cpu())
    rel_tensors = {r: torch.cat(chunks, dim=0) for r, chunks in by_rel.items()}
    model.prototype_bank.register_task_prototypes(
        relation_queries=rel_tensors, task_id=task.task_id, relation_names=rel_names
    )

    frozen_before = model.snapshot_frozen_state()
    t0 = time.perf_counter()
    diag_dir = out_dir / "gradient_diagnostics"
    report = run_m8_1_gradient_diagnostics(
        model=model,
        task=task,
        transfer_cfg=config.transfer,
        max_seq_length=config.prototype.max_seq_length,
        seed=config.experiment.seed,
        output_dir=diag_dir,
        save_figures=True,
    )
    elapsed_sec = float(time.perf_counter() - t0)
    model.assert_frozen_unchanged(frozen_before)

    config.save_yaml(out_dir / "resolved_config.yaml")
    write_json(
        out_dir / "manifest.json",
        {
            "run_id": datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "experiment_id": config.experiment.experiment_id,
            "task_id": int(task.task_id),
            "dataset": config.experiment.dataset,
            "dataset_fingerprint": stream.dataset_fingerprint,
            "task_order_fingerprint": stream.task_order_fingerprint,
            "git_info": get_git_info(),
            "runtime_sec": elapsed_sec,
            "memory_policy": "rehearsal_free_diagnostic_only_no_test_access",
        },
    )
    print(
        json.dumps(
            {
                "task_id": report.task_id,
                "probe_reference_mode": report.probe_reference_mode,
                "lookahead_step_mode": report.lookahead_step_mode,
                "runtime_sec": round(elapsed_sec, 4),
                "correlation_metrics": report.correlation_metrics,
                "output_dir": str(diag_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
