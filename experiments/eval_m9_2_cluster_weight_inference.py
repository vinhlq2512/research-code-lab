#!/usr/bin/env python3
"""M9.2 (W-V0): inference-only cluster_prompt_weight mismatch diagnostic on saved checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from experiments.diagnose_m9_candidate_reranking import load_reference_stream, read_json
from experiments.run_dynatree_cre import get_git_info
from src.dynatree_cre.benchmark import TaskStreamBundle
from src.dynatree_cre.checkpoint import file_sha256, load_dynatree_checkpoint
from src.dynatree_cre.config import DynaTreeConfig
from src.dynatree_cre.error_analysis import (
    collect_stage_diagnostics,
    prompt_statistics,
    summarize_candidate_records,
)
from src.dynatree_cre.model import DynaTreeCREModel


def evaluate_checkpoint_with_cluster_weight(
    *,
    checkpoint_path: Path,
    saved_config: DynaTreeConfig,
    stream: TaskStreamBundle,
    stage: int,
    cluster_weight_override: float,
    model: DynaTreeCREModel | None = None,
    local_files_only: bool = True,
    backbone_revision: str | None = None,
) -> dict[str, Any]:
    """Score one saved stage after overriding cluster_prompt_weight without retraining NCM prototypes."""
    eval_model = model or DynaTreeCREModel(
        saved_config, local_files_only=local_files_only, backbone_revision=backbone_revision
    )
    load_dynatree_checkpoint(
        ckpt_path=checkpoint_path,
        model=eval_model,
        config=saved_config,
        dataset_fingerprint=stream.dataset_fingerprint,
        task_order_fingerprint=stream.task_order_fingerprint,
    )
    # The prompt bank can share its config with saved_config during a sweep.
    prompt_config = eval_model.prompt_bank.config
    eval_model.prompt_bank.config = replace(prompt_config, cluster_prompt_weight=float(cluster_weight_override))
    try:
        eval_model.eval()
        records = collect_stage_diagnostics(eval_model, stream, stage)
        summary = summarize_candidate_records(records)
        p_stats = prompt_statistics(eval_model, {})
    finally:
        eval_model.prompt_bank.config = prompt_config
    return {
        "evaluation_role": "inference_only_mismatch_diagnostic",
        "note": "W-V0: stored prompted NCM prototypes and cosine head remain from training at w=1.0; use consistent retraining for candidate selection.",
        "stage": stage,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "cluster_prompt_weight_override": float(cluster_weight_override),
        "summary": summary,
        "prompt_statistics": p_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Trusted M9.0 reference run directory")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--backbone-revision", required=True)
    parser.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.25], help="Inference-only cluster weights to test")
    parser.add_argument("--stage", type=int, default=7, help="0-based stage index (default T8 = 7)")
    parser.add_argument("--allow-hub-download", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Real-data W-V0 diagnostic requires a Colab CUDA runtime.")

    run_dir = args.run_dir
    saved_config = DynaTreeConfig.from_yaml(run_dir / "resolved_config.yaml")
    manifest = read_json(run_dir / "manifest.json")
    holdout = manifest["git_info"].get("support_holdout_index")
    stream = load_reference_stream(saved_config, holdout)
    checkpoint = run_dir / "checkpoints" / f"after_T{args.stage + 1}" / "state.pt"
    model = DynaTreeCREModel(
        saved_config,
        local_files_only=not args.allow_hub_download,
        backbone_revision=args.backbone_revision,
    )
    results = [
        evaluate_checkpoint_with_cluster_weight(
            checkpoint_path=checkpoint,
            saved_config=saved_config,
            stream=stream,
            stage=args.stage,
            cluster_weight_override=w,
            model=model,
            local_files_only=not args.allow_hub_download,
            backbone_revision=args.backbone_revision,
        )
        for w in args.weights
    ]
    payload = {
        "experiment_id": "M9.2-W-V0-inference-only",
        "source_run_id": manifest["run_id"],
        "source_git_commit": manifest["git_info"].get("commit"),
        "git_commit": get_git_info()["commit"],
        "stage": args.stage,
        "results": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(args.output_json)
    print(json.dumps({"stage": args.stage, "weights": args.weights, "output": str(args.output_json)}, indent=2))


if __name__ == "__main__":
    main()
