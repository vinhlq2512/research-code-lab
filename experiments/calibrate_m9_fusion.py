#!/usr/bin/env python3
"""M9.1 offline scoring of a verified DT-C4.4 support-holdout cache."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import statistics
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile


@dataclass(frozen=True)
class Sample:
    stage: int
    task: int
    index: int
    gold: int
    candidates: tuple[int, ...]
    slots: tuple[int, ...]
    retrieval: tuple[float, ...]
    prompted: tuple[float, ...]
    reference_scores: tuple[float, ...]
    reference_prediction: int


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@contextmanager
def open_source(path: Path):
    """Read a single run directory or a compact Colab bundle without extracting paths."""
    if path.is_dir():
        yield lambda name: (path / name).read_bytes()
        return
    with ZipFile(path) as archive:
        manifests = [
            PurePosixPath(name) for name in archive.namelist()
            if name.endswith("diagnostics/manifest.json")
        ]
        if len(manifests) != 1 or len(set(archive.namelist())) != len(archive.namelist()):
            raise ValueError("Expected exactly one diagnostics manifest and unique ZIP paths.")
        prefix = manifests[0].parent.parent
        yield lambda name: archive.read(str(prefix / name))


def finite_scores(values, count: int) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if len(result) != count or not all(math.isfinite(value) for value in result):
        raise ValueError("Cached score count or finite-value check failed.")
    return result


def load_run(path: Path, config: dict) -> tuple[list[Sample], dict, dict, str, str]:
    with open_source(path) as read:
        manifest_bytes = read("diagnostics/manifest.json")
        manifest = json.loads(manifest_bytes)
        required = {
            "experiment_id": config["source_experiment_id"],
            "dataset": config["dataset"],
            "seed": config["seed"],
            "dataset_fingerprint": config["dataset_fingerprint"],
            "task_order_fingerprint": config["task_order_fingerprint"],
            "variant": "DT-C4.4",
            "status": "COMPLETED",
            "development_or_confirmation": "development",
            "usage": "support_development",
            "evaluation_split": "support_holdout",
        }
        for key, value in required.items():
            if manifest.get(key) != value:
                raise ValueError(f"Input must be the declared M9.0 development cache. Mismatch: {key}.")
        if manifest["split_overlap"]["unique_marked_inputs"] != 0:
            raise ValueError("The fit and evaluation partitions overlap.")
        if manifest["source_git_info"]["support_holdout_index"] != config["support_holdout_index"]:
            raise ValueError("Input support holdout index mismatch.")
        run_manifest = json.loads(read("manifest.json"))
        for key in ("dataset_fingerprint", "task_order_fingerprint"):
            if run_manifest[key] != manifest[key]:
                raise ValueError(f"Training and diagnostic manifests disagree: {key}.")
        if run_manifest["run_id"] != manifest["source_run_id"] or run_manifest["git_info"] != manifest["source_git_info"]:
            raise ValueError("Training and diagnostic run provenance disagree.")
        memory = run_manifest["memory_policy"]
        if memory["exemplar_budget"] or any(memory[key] for key in (
            "feature_replay", "generative_replay", "retain_instance_embeddings",
        )):
            raise ValueError("The source run must satisfy M=0.")
        metrics = json.loads(read("metrics.json"))
        parity_bytes = read("diagnostics/reference_parity.json")
        if sha256(parity_bytes) != manifest["artifact_sha256"]["reference_parity.json"]:
            raise ValueError("Source parity report checksum mismatch.")
        parity = json.loads(parity_bytes)
        stage_count = config["expected_stages"]
        if metrics["num_tasks_executed"] != stage_count or len(metrics["stages"]) != stage_count:
            raise ValueError("Source training stages are incomplete.")
        if set(parity) != {str(i) for i in range(stage_count)} or not all(
            item["matches_saved_aggregate"] for item in parity.values()
        ):
            raise ValueError("Source diagnostic stages failed the production parity check.")
        cache_names = set(manifest["artifact_sha256"]) & {"candidate_diagnostics.jsonl.gz", "candidate_diagnostics.jsonl"}
        if len(cache_names) != 1:
            raise ValueError("Expected a single score cache in the manifest.")
        cache_name = cache_names.pop()
        cache = read(f"diagnostics/{cache_name}")
        cache_hash = sha256(cache)
        if cache_hash != manifest["artifact_sha256"][cache_name]:
            raise ValueError("Candidate cache checksum mismatch.")

    # The reference grows classifier slots in task order, sorting IDs within each task.
    slots = {}
    task_of = {}
    for stage, item in enumerate(metrics["stages"]):
        if item["task_id"] != stage:
            raise ValueError("Source stage order is inconsistent.")
        if item["eval_stats"]["rerank_diagnostics"]["top_k"] != config["candidate_k"]:
            raise ValueError("Source candidate K mismatch.")
        for relation in sorted(item["relations"]):
            if relation in slots:
                raise ValueError("Relations must arrive in disjoint tasks.")
            slots[relation] = len(slots)
            task_of[relation] = stage

    raw_data = gzip.decompress(cache) if cache_name.endswith(".gz") else cache
    samples = []
    keys = set()
    gold_per_stage = Counter()
    for line in raw_data.splitlines():
        row = json.loads(line)
        stage, task, index = (row[key] for key in ("stage", "gold_task", "sample_index"))
        gold, candidates = row["gold_relation_id"], tuple(row["candidate_relation_ids"])
        if not 0 <= task <= stage < stage_count or task_of.get(gold) != task:
            raise ValueError("A score row contains a relation or task outside the seen stage.")
        if (stage, task, index) in keys or len(candidates) != config["candidate_k"] or len(set(candidates)) != len(candidates):
            raise ValueError("A score row has duplicate identity or invalid candidates.")
        if any(task_of.get(relation, stage_count) > stage for relation in candidates):
            raise ValueError("A candidate contains an unseen relation.")
        if row["gold_in_candidates"] != (gold in candidates):
            raise ValueError("Cached gold membership is inconsistent.")
        columns = row["retrieval_relation_ids"]
        if len(columns) != len(set(columns)) or set(columns) != {r for r, t in task_of.items() if t <= stage}:
            raise ValueError("Retrieval columns do not match seen relations.")
        retrieval = dict(zip(columns, finite_scores(row["hybrid_retrieval_scores"], len(columns)), strict=True))
        candidate_retrieval = tuple(retrieval[relation] for relation in candidates)
        if any(a < b for a, b in zip(candidate_retrieval, candidate_retrieval[1:])):
            raise ValueError("Cached candidate order does not follow retrieval scores.")
        if row["hybrid_prediction"] != candidates[0] or row["final_prediction"] not in candidates:
            raise ValueError("A cached prediction is inconsistent with the candidate set.")
        prompt_values = row["prompted_ncm_scores"]
        prompted = (0.0,) if len(candidates) == 1 and prompt_values is None else finite_scores(prompt_values, len(candidates))
        samples.append(Sample(
            stage, task, index, gold, candidates, tuple(slots[r] for r in candidates), candidate_retrieval,
            prompted, finite_scores(row["fused_ncm_scores"], len(candidates)), row["final_prediction"],
        ))
        keys.add((stage, task, index))
        gold_per_stage[stage, gold] += 1

    expected_gold = {(stage, r) for stage in range(stage_count) for r, task in task_of.items() if task <= stage}
    if set(gold_per_stage) != expected_gold or any(count != 1 for count in gold_per_stage.values()):
        raise ValueError("Expected a complete one-example-per-relation holdout at each stage.")
    if len(slots) != stage_count * config["relations_per_task"] or any(
        len(stage["relations"]) != config["relations_per_task"] for stage in metrics["stages"]
    ):
        raise ValueError("The relation counts do not match the declared support protocol.")
    hits_per_stage = Counter(sample.stage for sample in samples if sample.gold in sample.candidates)
    for stage in range(stage_count):
        if hits_per_stage[stage] != parity[str(stage)]["expected_candidate_hits"]:
            raise ValueError("Candidate hits disagree with the validated source audit.")
    return samples, manifest, metrics, cache_hash, sha256(manifest_bytes)


def log_softmax(scores: tuple[float, ...]) -> tuple[float, ...]:
    maximum = max(scores)
    shifted = tuple(value - maximum for value in scores)
    normalizer = math.log(sum(math.exp(value) for value in shifted))
    return tuple(value - normalizer for value in shifted)


def normalize(scores: tuple[float, ...], method: str, temperature: float = 1.0) -> tuple[float, ...]:
    if len(scores) <= 1 or method == "none":
        return scores
    if method == "zscore":
        center, scale = statistics.fmean(scores), statistics.pstdev(scores)
    elif method == "minmax":
        center = min(scores)
        scale = max(scores) - center
    elif method in {"temperature", "logsoftmax"}:
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive and finite.")
        scaled = tuple((value - max(scores)) / temperature for value in scores)
        return log_softmax(scaled) if method == "logsoftmax" else scaled
    elif method == "rank":
        size = len(scores)
        return tuple(
            (sum(other < value for other in scores) + (scores.count(value) - 1) / 2) / (size - 1)
            for value in scores
        )
    else:
        raise ValueError(f"Unknown normalization: {method}")
    return tuple((value - center) / scale for value in scores) if scale > 1e-6 else (0.0,) * len(scores)


def best_index(scores: tuple[float, ...], slots: tuple[int, ...]) -> int:
    return max(range(len(scores)), key=lambda i: (scores[i], -slots[i]))


def confidence(scores: tuple[float, ...]) -> float:
    logp = log_softmax(scores)
    entropy = -sum(math.exp(value) * value for value in logp)
    top, second = sorted(scores, reverse=True)[:2]
    return (math.tanh((top - second) / 2) + 1 - entropy / math.log(len(scores))) / 2


def candidate_scores(sample: Sample, variant: dict) -> tuple[float, ...]:
    weight = variant["prompted_weight"]
    if len(sample.candidates) == 1 or weight == 0:
        return sample.retrieval
    if weight == 1:
        return sample.prompted

    method = variant["method"]
    retrieval = normalize(sample.retrieval, method, variant.get("retrieval_temperature", 1.0))
    prompted = normalize(sample.prompted, method, variant.get("prompted_temperature", 1.0))
    rule = variant.get("rule")
    if rule == "agreement":
        if best_index(retrieval, sample.slots) != best_index(prompted, sample.slots):
            weight = variant["disagreement_prompted_weight"]
    elif rule:
        shift = variant["confidence_max_shift"]
        if rule == "raw":
            weight += shift * (1 - 2 * confidence(retrieval))
        elif rule == "prompted":
            weight += shift * (2 * confidence(prompted) - 1)
        elif rule == "relative":
            weight += shift * (confidence(prompted) - confidence(retrieval))
        else:
            raise ValueError(f"Unknown confidence rule: {rule}")
        weight = max(0.0, min(1.0, weight))
    return tuple((1 - weight) * raw + weight * prompt for raw, prompt in zip(retrieval, prompted, strict=True))


def make_variants(config: dict) -> list[dict]:
    variants = [{"id": "H-B0", "family": "retrieval_control", "method": "cached_order", "prompted_weight": 0.0}]
    variants.extend(
        {"id": key, "family": "fixed", "method": "zscore", "prompted_weight": weight}
        for key, weight in config["fixed_weights"].items()
    )
    variants.extend({"family": "normalization", "prompted_weight": 0.5, **item} for item in config["normalizations"])
    variants.extend(
        {"id": f"C-{rule.upper()}", "family": "confidence", "method": "zscore", "prompted_weight": 0.5,
         "rule": rule, "confidence_max_shift": config["confidence_max_shift"],
         "disagreement_prompted_weight": config["disagreement_prompted_weight"]}
        for rule in config["confidence_rules"]
    )
    ids = [variant["id"] for variant in variants]
    if len(ids) != len(set(ids)) or config["fixed_weights"].get("F05") != 0.5:
        raise ValueError("Variant IDs must be unique and F05 must reproduce the reference.")
    if not all(0 <= v["prompted_weight"] <= 1 for v in variants) or not (
        0 <= config["confidence_max_shift"] <= 0.5 and 0 <= config["disagreement_prompted_weight"] <= 1
    ):
        raise ValueError("Fusion weights are outside their valid range.")
    return variants


def predict(sample: Sample, variant: dict) -> int:
    if variant["method"] == "cached_order":
        return sample.candidates[0]
    index = best_index(candidate_scores(sample, variant), sample.slots)
    return sample.candidates[index]


def summarize(samples: list[Sample], predictions: list[int], num_stages: int):
    matrix = []
    stages = []
    for stage in range(num_stages):
        data = [(sample, pred) for sample, pred in zip(samples, predictions, strict=True) if sample.stage == stage]
        counts = Counter(sample.task for sample, _ in data)
        correct = Counter(sample.task for sample, pred in data if sample.gold == pred)
        hits = sum(sample.gold in sample.candidates for sample, _ in data)
        repairs = sum(sample.reference_prediction != sample.gold == pred for sample, pred in data)
        harms = sum(sample.reference_prediction == sample.gold != pred for sample, pred in data)
        row = [correct[task] / counts[task] for task in range(stage + 1)]
        matrix.append(row)
        stages.append({
            "stage": stage + 1,
            "samples": len(data),
            "correct": correct.total(),
            "whole_accuracy": correct.total() / len(data),
            "candidate_recall": hits / len(data),
            "conditional_accuracy": correct.total() / hits if hits else None,
            "rerank_failed": hits - correct.total(),
            "gold_absent": len(data) - hits,
            "old_accuracy": sum(correct[t] for t in range(stage)) / sum(counts[t] for t in range(stage)) if stage else None,
            "new_accuracy": row[-1],
            "repaired_vs_reference": repairs,
            "harmed_vs_reference": harms,
        })
    final = num_stages - 1
    return ({
        **stages[-1],
        "final_average_accuracy": statistics.fmean(matrix[-1]),
        "aia": statistics.fmean(statistics.fmean(row) for row in matrix),
        "forgetting": statistics.fmean(max(matrix[t][j] for t in range(j, final)) - matrix[final][j] for j in range(final)) if final else 0.0,
        "new_on_arrival": statistics.fmean(matrix[t][-1] for t in range(1, num_stages)) if final else matrix[0][0],
    }, stages, matrix)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="M9.0 support run directory or Colab ZIP")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    config = json.loads(args.config.read_bytes())
    samples, source, source_metrics, cache_hash, source_manifest_hash = load_run(args.source, config)
    variants = make_variants(config)
    reference = next(variant for variant in variants if variant["id"] == "F05")
    max_error = 0.0
    for sample in samples:
        scores = candidate_scores(sample, reference)
        max_error = max(max_error, max(abs(a - b) for a, b in zip(scores, sample.reference_scores, strict=True)))
        if sample.candidates[best_index(scores, sample.slots)] != sample.reference_prediction:
            raise ValueError(f"F05 prediction parity failed at T{sample.stage+1}, task {sample.task}, index {sample.index}.")
    if max_error > config["reference_score_atol"]:
        raise ValueError(f"F05 score parity failed: {max_error:.3g} exceeds tolerance.")

    start = time.perf_counter()
    variant_rows, stage_rows, matrix_rows = [], [], []
    predictions_by_variant = {}
    for variant in variants:
        benchmark = []
        for _ in range(config["timing_repeats"]):
            tick = time.perf_counter_ns()
            predictions = [predict(sample, variant) for sample in samples]
            benchmark.append((time.perf_counter_ns() - tick) / 1_000 / len(samples))
        predictions_by_variant[variant["id"]] = predictions
        aggregate, stages, matrix = summarize(samples, predictions, config["expected_stages"])
        variant_rows.append({
            "variant": variant["id"], "family": variant["family"], "method": variant["method"],
            **aggregate, "offline_us_per_sample": statistics.median(benchmark),
        })
        stage_rows.extend({"variant": variant["id"], **row} for row in stages)
        matrix_rows.extend(
            {"variant": variant["id"], "stage": stage + 1, "task": task + 1, "accuracy": accuracy}
            for stage, row in enumerate(matrix) for task, accuracy in enumerate(row)
        )

    if predictions_by_variant["N-TEMP-R"] != predictions_by_variant["N-LOGSOFTMAX"]:
        raise ValueError("Matched temperature and log-softmax should preserve prediction order.")
    reference_metrics = next(row for row in variant_rows if row["variant"] == "F05")
    official = source_metrics["ncm_summary"]
    for name, expected in {
        "whole_accuracy": source_metrics["final_ncm_whole_accuracy"],
        "aia": official["average_incremental_accuracy"],
        "forgetting": official["average_forgetting"],
    }.items():
        if not math.isclose(reference_metrics[name], expected, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"F05 metric parity failed: {name}.")

    target = config["selection"]
    eligible = []
    for row in variant_rows:
        gain = row["whole_accuracy"] - reference_metrics["whole_accuracy"]
        row["delta_whole_pp"] = 100 * gain
        row["eligible_for_another_dev_fold"] = (
            row["family"] != "retrieval_control"
            and gain + 1e-12 >= target["min_whole_gain"]
            and row["forgetting"] - reference_metrics["forgetting"] <= target["max_forgetting_increase"] + 1e-12
            and reference_metrics["new_on_arrival"] - row["new_on_arrival"] <= target["max_new_on_arrival_drop"] + 1e-12
        )
        if row["eligible_for_another_dev_fold"]:
            eligible.append(row)
    ranked = sorted(variant_rows, key=lambda row: (-row["correct"], -round(row["aia"], 12), round(row["forgetting"], 12)))
    shortlist_ids = [row["variant"] for row in ranked if row in eligible]
    score_elapsed = time.perf_counter() - start

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".m9-fusion-", dir=args.output_dir.parent) as temporary:
        out = Path(temporary) / "result"
        out.mkdir()
        write_csv(out / "variant_metrics.csv", ranked)
        write_csv(out / "stage_metrics.csv", stage_rows)
        write_csv(out / "performance_matrix.csv", matrix_rows)
        (out / "config.json").write_bytes(args.config.read_bytes())
        with gzip.open(out / "paired_predictions.jsonl.gz", "wt", encoding="utf-8") as handle:
            for index, sample in enumerate(samples):
                record = {
                    "stage": sample.stage + 1, "gold_task": sample.task + 1, "sample_index": sample.index,
                    "gold_relation_id": sample.gold, "candidate_relation_ids": sample.candidates,
                    "predictions": {name: values[index] for name, values in predictions_by_variant.items()},
                }
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        lines = [
            "# M9.1 — Hiệu chỉnh fusion trên fold phát triển", "",
            f"Cache M9.0 run `{source['source_run_id']}`, seed {source['seed']}. "
            f"F05 khớp {len(samples)}/{len(samples)} predictions và các metric liên tục. "
            f"Sai khác score lớn nhất {max_error:.3g}.", "",
            "| Variant | T8 đúng | Whole | Δ pp vs F05 | Conditional | AIA | F | New-on-arrival |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in ranked:
            conditional = row["conditional_accuracy"]
            conditional_cell = f"{conditional:.2%}" if conditional is not None else "—"
            lines.append(
                f"| {row['variant']} | {row['correct']}/{row['samples']} | {row['whole_accuracy']:.2%} | "
                f"{row['delta_whole_pp']:+.2f} | {conditional_cell} | {row['aia']:.2%} | "
                f"{row['forgetting']:.2%} | {row['new_on_arrival']:.2%} |"
            )
        shortlist_text = ", ".join(shortlist_ids) if shortlist_ids else "Chưa có cấu hình đạt ngưỡng."
        lines += ["", f"Shortlist cho fold phát triển tiếp theo: {shortlist_text}", "",
                  "Kết quả dùng cho phát triển. Đo thời gian là rescoring trên CPU với cache đã tải.",
                  "So sánh độ trễ end-to-end và xác nhận đa seed cần lượt riêng.", ""]
        (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
        artifacts = {path.name: sha256(path.read_bytes()) for path in sorted(out.iterdir())}
        manifest = {
            "experiment_id": config["experiment_id"], "milestone": "M9.1", "variant": "Fusion sweep",
            "status": "COMPLETED", "development_or_confirmation": "development",
            "seed": source["seed"], "dataset": source["dataset"], "evaluation_split": source["evaluation_split"],
            "support_holdout_index": config["support_holdout_index"], "dataset_fingerprint": source["dataset_fingerprint"],
            "task_order_fingerprint": source["task_order_fingerprint"], "config_fingerprint": artifacts["config.json"],
            "source_run_id": source["source_run_id"], "source_git_commit": source["git_commit"],
            "source_cache_sha256": cache_hash, "source_manifest_sha256": source_manifest_hash,
            "runner_sha256": sha256(Path(__file__).read_bytes()),
            "hardware": {"device": "cpu", "python": platform.python_version(), "platform": platform.platform()},
            "runtime": {"offline_evaluation_sec": score_elapsed, "timing_repeats": config["timing_repeats"],
                        "gpu_seconds": 0, "training_steps": 0, "persistent_model_bytes_added": 0},
            "reference_parity": {"num_rows": len(samples), "max_abs_score_difference": max_error, "matched_predictions": len(samples)},
            "variant_configs": variants, "metrics": ranked, "development_shortlist": shortlist_ids,
            "research_decision": "NEEDS_MORE_EVIDENCE", "artifact_paths": {name: name for name in artifacts},
            "artifact_sha256": artifacts,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        out.rename(args.output_dir)
    print((args.output_dir / "report.md").read_text(encoding="utf-8"))
    print("Artifacts:", args.output_dir)


if __name__ == "__main__":
    main()
