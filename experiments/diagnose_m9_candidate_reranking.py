#!/usr/bin/env python3
"""M9.0: evaluate saved DT-C4.4 stages on Colab with the production reranker."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from experiments.run_dynatree_cre import get_git_info
from src.dynatree_cre.benchmark import load_protocol_v1_task_stream
from src.dynatree_cre.checkpoint import file_sha256
from src.dynatree_cre.config import DynaTreeConfig
from src.dynatree_cre.error_analysis import (
    CANDIDATE_FORMATS,
    audit_split_overlap,
    build_support_holdout_stream,
    collect_stage_diagnostics,
    prompt_statistics,
    summarize_candidate_records,
    verify_m9_resume,
    write_error_analysis,
)
from src.dynatree_cre.model import DynaTreeCREModel

FEWREL_2021_SHA = "105e7ede386a18ee5fae341e7d28b1d67dc039a06e1d83f73cd69a354813498e"
FEWREL_2021_ORDER_SHA = "ab4bc736aa47a016d16e488ffac55c2724b952eff38cd51a2b2b5ecd78abbc87"
REFERENCE_CONFIG = REPO_ROOT / "configs/dynatree_cre/m7_4_dt_c4_4_tree_rerank_fewrel_5shot_seed2021.yaml"
OUTPUTS = (
    "error_analysis.json", "candidate_diagnostics.jsonl.gz", "confusion_matrix.csv", "per_relation_metrics.csv",
    "per_cluster_metrics.csv", "prompt_statistics.json", "error_analysis_report.md", "reference_parity.json",
)


def load_reference_stream(
    config: DynaTreeConfig,
    holdout: int | None,
    *,
    historical_audit: bool = False,
    reference_config: Path = REFERENCE_CONFIG,
):
    """Verify the known seed-2021 benchmark before using test or support-only partitions."""
    benchmark = DynaTreeConfig.from_yaml(reference_config)
    for section in ("method", "prototype", "tree", "prompt", "routing", "classifier", "loss", "memory", "training", "transfer"):
        if getattr(config, section) != getattr(benchmark, section):
            raise ValueError(f"Reference configuration mismatch in {section} (expected {reference_config.name}).")
    expected = benchmark.experiment
    for key in ("dataset", "track", "seed", "task_distribution", "split_subdir", "task_order_strategy", "train_shot", "test_shot"):
        if getattr(config.experiment, key) != getattr(expected, key):
            raise ValueError(f"M9.0 is scoped to FewRel Track A seed 2021. Mismatch on {key}.")
    cfg = config.experiment
    stream = load_protocol_v1_task_stream(
        base_dir=REPO_ROOT / cfg.base_dir, split_subdir=cfg.split_subdir,
        seed=cfg.seed, train_shot=cfg.train_shot, test_shot=cfg.test_shot,
        task_distribution=cfg.task_distribution, task_order_strategy=cfg.task_order_strategy,
        max_seq_length=config.prototype.max_seq_length,
    )
    if (stream.dataset_fingerprint, stream.task_order_fingerprint) != (FEWREL_2021_SHA, FEWREL_2021_ORDER_SHA):
        raise ValueError("FewRel seed 2021 is incompatible with the reference fingerprints.")
    if len(stream.tasks) != 8 or len(stream.relation_to_task) != 80:
        raise ValueError("Expected 8 tasks and 80 unique relations.")
    for task in stream.tasks:
        if len(task.relations) != 10:
            raise ValueError("Expected ten relations per task.")
        for split, expected in ((task.train_samples, 5), (task.test_samples, 100)):
            if Counter(sample.relation_id for sample in split) != {rel: expected for rel in task.relations}:
                raise ValueError(f"Unexpected class counts in task {task.task_id}.")
    candidate_stream = stream if holdout is None else build_support_holdout_stream(stream, holdout)
    overlap = audit_split_overlap(candidate_stream)
    if overlap["unique_marked_inputs"] and not (historical_audit and holdout is None):
        raise ValueError(f"Support and evaluation overlap: {overlap}")
    return candidate_stream


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Trusted original run with model checkpoints")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backbone-revision", required=True)
    parser.add_argument("--reference-config", type=Path, default=REFERENCE_CONFIG, help="Expected variant YAML to validate against")
    parser.add_argument("--allow-historical-checkpoints", action="store_true", help="Permit original M7.4 checkpoint without SHA sidecar")
    parser.add_argument("--last-stage-only", action="store_true")
    parser.add_argument("--allow-hub-download", action="store_true")
    parser.add_argument("--candidate-format", choices=CANDIDATE_FORMATS, default="jsonl.gz")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Real-data diagnostic requires a Colab CUDA runtime.")
    run = args.run_dir
    if args.output_dir.resolve() == run.resolve():
        raise ValueError("Diagnostics require a separate output directory.")
    if (args.output_dir / "manifest.json").exists():
        raise FileExistsError("This diagnostic output already has a manifest. Use another output path.")
    config = DynaTreeConfig.from_yaml(run / "resolved_config.yaml")
    source = read_json(run / "manifest.json")
    saved_metrics = read_json(run / "metrics.json")
    resources = read_json(run / "resource_metrics.json")
    git_info = source["git_info"]
    holdout = git_info.get("support_holdout_index")
    historical_audit = (
        args.allow_historical_checkpoints
        and git_info.get("commit") == "04298ea266acb475837e21f6935f7f96789b8f87"
        and holdout is None
    )
    stream = load_reference_stream(
        config,
        holdout,
        historical_audit=historical_audit,
        reference_config=args.reference_config,
    )
    overlap = audit_split_overlap(stream)
    if (source["dataset_fingerprint"], source["task_order_fingerprint"]) != (
        stream.dataset_fingerprint, stream.task_order_fingerprint
    ) or saved_metrics["num_tasks_executed"] != len(stream.tasks):
        raise ValueError("Source artifact manifest, metrics and benchmark do not describe the same complete stream.")

    model = DynaTreeCREModel(
        config, local_files_only=not args.allow_hub_download, backbone_revision=args.backbone_revision
    )
    torch.cuda.reset_peak_memory_stats(model.device)
    records, statistics, parity, checkpoints = {}, {}, {}, {}
    evaluation_split = "support_holdout" if holdout is not None else "benchmark_test_diagnostic_only"
    stage_ids = [len(stream.tasks) - 1] if args.last_stage_only else range(len(stream.tasks))
    started = time.perf_counter()
    for stage in stage_ids:
        checkpoint = run / "checkpoints" / f"after_T{stage + 1}" / "state.pt"
        if checkpoint.with_suffix(".sha256").exists() or not args.allow_historical_checkpoints:
            verify_m9_resume(checkpoint, config, stream, {**git_info, "backbone_revision": args.backbone_revision})
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (
            payload["dataset_fingerprint"] != stream.dataset_fingerprint
            or payload["task_order_fingerprint"] != stream.task_order_fingerprint
            or payload["completed_task_id"] != stage
            or payload["run_id"] != source["run_id"]
            or payload["git_info"] != git_info
            or DynaTreeConfig.from_dict(payload["config"]).to_dict() != config.to_dict()
        ):
            raise ValueError(f"Incompatible source checkpoint: {checkpoint}")
        checkpoints[stage] = {"path": str(checkpoint), "sha256": file_sha256(checkpoint)}
        model.restore_state(payload["model_state"])
        records[stage] = collect_stage_diagnostics(model, stream, stage)
        stats = saved_metrics["stages"][stage]
        statistics[stage] = {"evaluation_split": evaluation_split, **prompt_statistics(model, stats["train_stats"])}
        summary = summarize_candidate_records(records[stage])
        expected = stats["eval_stats"]
        expected_rerank = expected["rerank_diagnostics"]
        equivalent = (
            summary["samples"] == expected_rerank["num_samples"]
            and summary["decomposition"]["correct"] + summary["decomposition"]["rerank_failed"] == expected_rerank["candidate_hits"]
            and math.isclose(summary["fused_accuracy"], expected["ncm_whole_accuracy"], rel_tol=0, abs_tol=1e-12)
            and all(math.isclose(value["fused_accuracy"], expected["per_task"][str(task)]["ncm_acc"], rel_tol=0, abs_tol=1e-12)
                    for task, value in summary["per_task"].items())
        )
        parity[stage] = {
            "matches_saved_aggregate": equivalent,
            "expected_fused_ncm_whole": expected["ncm_whole_accuracy"],
            "diagnostic_fused_ncm_whole": summary["fused_accuracy"],
            "expected_candidate_hits": expected_rerank["candidate_hits"],
            "diagnostic_candidate_recall": summary["oracle_candidate_accuracy"],
        }

    summaries = write_error_analysis(args.output_dir, records, statistics, candidate_format=args.candidate_format)
    outputs = tuple(
        f"candidate_diagnostics.{args.candidate_format}" if name == "candidate_diagnostics.jsonl.gz" else name
        for name in OUTPUTS
    )
    (args.output_dir / "reference_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    config_hash = hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True).encode()).hexdigest()
    valid = all(item["matches_saved_aggregate"] for item in parity.values())
    ref_resolved = args.reference_config.resolve()
    exp_label = (
        "M9.0-DT-C4.4-diagnostics"
        if ref_resolved == REFERENCE_CONFIG.resolve()
        else f"{config.experiment.experiment_id}-diagnostics"
    )
    manifest = {
        "experiment_id": exp_label,
        "milestone": "M9.0" if ref_resolved == REFERENCE_CONFIG.resolve() else config.experiment.experiment_id.split("-", 1)[0],
        "variant": config.method.variant,
        "seed": config.experiment.seed,
        "dataset": config.experiment.dataset,
        "dataset_fingerprint": stream.dataset_fingerprint,
        "task_order_fingerprint": stream.task_order_fingerprint,
        "config_fingerprint": config_hash,
        "git_commit": get_git_info()["commit"],
        "diagnostic_git_info": get_git_info(),
        "source_git_info": git_info,
        "source_run_id": source["run_id"],
        "source_checkpoints": checkpoints,
        "status": "COMPLETED" if valid else "INVALID",
        "development_or_confirmation": "development",
        "evaluation_split": evaluation_split,
        "split_overlap": overlap,
        "research_decision": "INVALID_EXPERIMENT" if overlap["unique_marked_inputs"] or not valid else "NEEDS_MORE_EVIDENCE",
        "usage": "support_development" if holdout is not None else "benchmark_diagnostic_no_tuning",
        "backbone_revision": args.backbone_revision,
        "hardware": {"gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda, "python": platform.python_version(), "torch": torch.__version__},
        "resources": {
            "diagnostic_wall_time_sec": time.perf_counter() - started,
            "diagnostic_peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(model.device),
            "source_run_resources": resources,
        },
        "metrics": {str(stage): {key: value for key, value in row.items() if not key.startswith("per_")}
                    for stage, row in summaries.items()},
        "artifact_paths": {name: str(args.output_dir / name) for name in outputs},
        "artifact_sha256": {name: file_sha256(args.output_dir / name) for name in outputs},
    }
    temporary = args.output_dir / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(args.output_dir / "manifest.json")
    print(json.dumps({"status": manifest["status"], "parity": parity}, indent=2))
    if not valid:
        raise SystemExit("Diagnostic scores differ from saved reference aggregates. See reference_parity.json.")


if __name__ == "__main__":
    main()
