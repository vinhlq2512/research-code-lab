"""Offline diagnostics for production candidate reranking and support-only development."""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.data.protocol_v1_loader import collate_samples_for_bert
from src.dynatree_cre.benchmark import TaskStreamBundle, _compute_fingerprints

RECALL_KS = (1, 3, 5, 10)
CANDIDATE_FORMATS = ("jsonl.gz", "jsonl")
OUTCOMES = ("correct", "gold_absent", "rerank_failed")
MODEL_INPUTS = ("input_ids", "attention_mask", "e1_indices", "e2_indices")


def audit_split_overlap(stream: TaskStreamBundle) -> dict[str, int]:
    """Count exact marked-input duplicates without exposing example text."""
    fit = Counter(s.marked_text for task in stream.tasks for s in task.train_samples)
    evaluation = Counter(s.marked_text for task in stream.tasks for s in task.test_samples)
    overlap = fit.keys() & evaluation.keys()
    fit_with_labels = {(s.marked_text, s.relation_id) for task in stream.tasks for s in task.train_samples}
    return {
        "unique_marked_inputs": len(overlap),
        "fit_rows": sum(fit[text] for text in overlap),
        "evaluation_rows": sum(evaluation[text] for text in overlap),
        "same_label_evaluation_rows": sum(
            (s.marked_text, s.relation_id) in fit_with_labels for task in stream.tasks for s in task.test_samples
        ),
    }


def build_support_holdout_stream(source: TaskStreamBundle, held_out_index: int) -> TaskStreamBundle:
    """Replace the evaluation partition with one preselected original support per relation."""
    if not 0 <= held_out_index < 5:
        raise ValueError("Support holdout index must be in [0, 4].")
    tasks = []
    for task in source.tasks:
        counts = Counter(s.relation_id for s in task.train_samples)
        if counts != {rel: 5 for rel in task.relations}:
            raise ValueError("Support holdout requires exactly five support examples per relation.")
        fit, dev = [], []
        positions: Counter[int] = Counter()
        for sample in task.train_samples:
            (dev if positions[sample.relation_id] == held_out_index else fit).append(sample)
            positions[sample.relation_id] += 1
        tasks.append(replace(task, train_samples=fit, test_samples=dev))
    dataset_fp, task_order_fp = _compute_fingerprints(tasks)
    result = TaskStreamBundle(tasks, dataset_fp, task_order_fp, source.relation_to_task)
    if audit_split_overlap(result)["unique_marked_inputs"]:
        raise ValueError("Support fit and holdout partitions share marked input text.")
    return result


def analyze_candidate_record(
    *, stage: int, sample_index: int, gold: int, ordered: list[int], candidates: list[int],
    final: int | None, raw: int | None, prompted: int | None, hybrid_scores: list[float],
    relation_to_task: dict[int, int], relation_to_cluster: dict[int, str],
    recall_hits: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Attach offline labels and classify errors after production inference."""
    if len(ordered) != len(hybrid_scores) or len(set(ordered)) != len(ordered):
        raise ValueError("Retrieval score columns must have one unique seen relation each.")
    if not all(math.isfinite(score) for score in hybrid_scores):
        raise ValueError("Non-finite retrieval score.")
    if gold not in ordered or not set(candidates).issubset(ordered) or len(set(candidates)) != len(candidates):
        raise ValueError("Gold and candidate relations must be valid seen relations.")
    if (candidates and final not in candidates) or (not candidates and final is not None):
        raise ValueError("Fused prediction is outside the candidate set.")

    # Tied gold shares a score, but rank needs a total order for MRR. Production
    # membership and recall use the actual topk operator independently of this order.
    ranked = sorted(zip(ordered, hybrid_scores), key=lambda pair: (-pair[1], pair[0]))
    rank = next(index for index, (relation, _) in enumerate(ranked, start=1) if relation == gold)
    gold_score = ranked[rank - 1][1]
    gold_in = gold in candidates
    outcome = "correct" if final == gold else "rerank_failed" if gold_in else "gold_absent"
    return {
        "stage": stage,
        "sample_index": sample_index,
        "gold_relation_id": gold,
        "gold_task": relation_to_task[gold],
        "gold_cluster": relation_to_cluster.get(gold),
        "candidate_relation_ids": candidates,
        "gold_rank": rank,
        "gold_tie_count": hybrid_scores.count(gold_score),
        "gold_in_candidates": gold_in,
        "recall_hits": recall_hits if recall_hits is not None else {str(k): rank <= k for k in RECALL_KS},
        "hybrid_prediction": candidates[0] if candidates else None,
        "raw_prediction": raw,
        "prompted_prediction": prompted,
        "final_prediction": final,
        "predicted_task": relation_to_task.get(final),
        "predicted_cluster": relation_to_cluster.get(final),
        "outcome": outcome,
    }


@torch.no_grad()
def collect_stage_diagnostics(model: Any, stream: TaskStreamBundle, stage: int) -> list[dict[str, Any]]:
    """Use a stage checkpoint to score only evaluation examples from seen tasks."""
    if model.config.routing.inference_mode != "candidate_rerank":
        raise ValueError("M9 requires candidate_rerank inference.")
    if not 0 <= stage < len(stream.tasks):
        raise ValueError("Invalid diagnostic stage.")
    tasks = stream.tasks[: stage + 1]
    seen = {rel for task in tasks for rel in task.relations}
    if seen != set(model.tree.seen_relation_ids()):
        raise ValueError("Checkpoint relations do not match the requested stage.")
    cluster_by_relation = {
        rel: model.tree.nodes[model.tree.relation_to_node[rel]].parent_id for rel in seen
    }
    model.eval()
    records = []
    batch_size = model.config.training.eval_batch_size
    for task in tasks:
        for offset in range(0, len(task.test_samples), batch_size):
            chunk = task.test_samples[offset : offset + batch_size]
            data = collate_samples_for_bert(
                chunk, model.query_encoder.tokenizer, model.device, model.config.prototype.max_seq_length
            )
            out = model.forward_batch(
                **{key: data[key] for key in MODEL_INPUTS}, capture_retrieval_scores=True
            )
            details = out["rerank_details"]
            ordered = out["routing"].ordered_relation_ids
            cls_ordered = out["ordered_relation_ids"]
            hybrid = details["retrieval_scores"]
            raw = details["raw_leaf_scores"]
            candidates = details["cand_rel_ids"]
            gold_ids = torch.tensor([sample.relation_id for sample in chunk], device=model.device)
            rel_tensor = torch.tensor(ordered, device=model.device)
            hits = {
                str(k): rel_tensor[hybrid.topk(min(k, len(ordered)), dim=1).indices]
                .eq(gold_ids[:, None]).any(dim=1).tolist()
                for k in RECALL_KS
            }
            official_k = str(model.config.routing.top_k)
            if official_k in hits:
                hits[official_k] = candidates.eq(gold_ids[:, None]).any(dim=1).tolist()

            final_slots = out["ncm_logits"].argmax(dim=1).tolist()
            cosine_slots = out["logits"].argmax(dim=1).tolist()
            raw_slots = raw.argmax(dim=1).tolist()
            candidate_lists = candidates.tolist()
            hybrid_lists = hybrid.tolist()
            raw_lists = raw.tolist()
            prompt_lists = details["prompt_ncm_scores"].tolist()
            fused_lists = out["ncm_logits"].gather(
                1, torch.tensor(
                    [[model.classifier.relation_to_slot[r] for r in row] for row in candidate_lists],
                    device=model.device,
                )
            ).tolist()
            prompted_computed = candidates.size(1) > 1 and model.config.routing.rerank_fusion_mode != "retrieval_only"
            for i, (sample, candidate_ids) in enumerate(zip(chunk, candidate_lists, strict=True)):
                prompt_pred = None
                if prompted_computed:
                    prompt_pred = max(
                        zip(candidate_ids, prompt_lists[i], strict=True),
                        key=lambda pair: (pair[1], -model.classifier.relation_to_slot[pair[0]]),
                    )[0]
                elif len(candidate_ids) == 1:
                    prompt_pred = candidate_ids[0]
                record = analyze_candidate_record(
                    stage=stage, sample_index=offset + i, gold=sample.relation_id, ordered=ordered,
                    candidates=candidate_ids, final=cls_ordered[final_slots[i]], raw=ordered[raw_slots[i]],
                    prompted=prompt_pred, hybrid_scores=hybrid_lists[i],
                    relation_to_task=stream.relation_to_task, relation_to_cluster=cluster_by_relation,
                    recall_hits={k: values[i] for k, values in hits.items()},
                )
                record.update({
                    "retrieval_relation_ids": ordered,
                    "raw_retrieval_scores": raw_lists[i],
                    "hybrid_retrieval_scores": hybrid_lists[i],
                    "prompted_ncm_scores": prompt_lists[i] if prompted_computed else None,
                    "fused_ncm_scores": fused_lists[i],
                    "final_cosine_prediction": cls_ordered[cosine_slots[i]],
                })
                records.append(record)
    return records


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def summarize_candidate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate sample outcomes, candidate-oracle recall, and task/cluster confusion."""
    outcomes = Counter(row["outcome"] for row in records)
    gold_in = outcomes["correct"] + outcomes["rerank_failed"]
    total = len(records)
    prompted = [row for row in records if row["prompted_prediction"] is not None]
    within, cross, old_new, new_old = 0, 0, 0, 0
    all_margins: list[float] = []
    correct_margins: list[float] = []
    rerank_failed_margins: list[float] = []
    groups: dict[str, dict[Any, list[dict[str, Any]]]] = {
        key: defaultdict(list) for key in ("gold_task", "gold_relation_id", "gold_cluster")
    }
    for row in records:
        for key, group in groups.items():
            group[row[key]].append(row)
        p_scores = row.get("prompted_ncm_scores")
        cands = row["candidate_relation_ids"]
        if row["gold_in_candidates"] and p_scores is not None and len(cands) > 1:
            gold_pos = cands.index(row["gold_relation_id"])
            best_other = max(score for idx, score in enumerate(p_scores) if idx != gold_pos)
            margin_val = float(p_scores[gold_pos] - best_other)
            all_margins.append(margin_val)
            if row["outcome"] == "correct":
                correct_margins.append(margin_val)
            elif row["outcome"] == "rerank_failed":
                rerank_failed_margins.append(margin_val)
        if row["final_prediction"] is None or row["outcome"] == "correct":
            continue
        if row["gold_cluster"] is not None and row["predicted_cluster"] is not None:
            within += row["gold_cluster"] == row["predicted_cluster"]
            cross += row["gold_cluster"] != row["predicted_cluster"]
        old_new += row["gold_task"] < row["stage"] == row["predicted_task"]
        new_old += row["gold_task"] == row["stage"] > row["predicted_task"]

    def group_metrics(key: str) -> dict[Any, dict[str, Any]]:
        return {
            group: {
                "samples": len(rows),
                "fused_accuracy": sum(r["outcome"] == "correct" for r in rows) / len(rows),
                "candidate_recall": sum(r["gold_in_candidates"] for r in rows) / len(rows),
                "cluster_accuracy": (
                    sum(r["gold_cluster"] == r["predicted_cluster"] for r in rows) / len(rows)
                    if all(r["gold_cluster"] is not None for r in rows) else None
                ),
            }
            for group, rows in groups[key].items()
        }

    return {
        "samples": total,
        "decomposition": {key: outcomes[key] for key in OUTCOMES},
        "fused_accuracy": _rate(outcomes["correct"], total),
        "oracle_candidate_accuracy": _rate(gold_in, total),
        "conditional_fused_accuracy": _rate(outcomes["correct"], gold_in),
        "rerank_share_of_errors": _rate(outcomes["rerank_failed"], total - outcomes["correct"]),
        "recall_at_k": {str(k): _rate(sum(r["recall_hits"][str(k)] for r in records), total) for k in RECALL_KS},
        "mrr": _rate(sum(1 / r["gold_rank"] for r in records), total),
        "gold_rank_distribution": dict(Counter(r["gold_rank"] for r in records)),
        "raw_prompted_agreement": _rate(sum(r["raw_prediction"] == r["prompted_prediction"] for r in prompted), len(prompted)),
        "raw_correct_to_prompted_incorrect": sum(
            r["raw_prediction"] == r["gold_relation_id"] != r["prompted_prediction"] for r in prompted
        ),
        "raw_incorrect_to_prompted_correct": sum(
            r["raw_prediction"] != r["gold_relation_id"] == r["prompted_prediction"] for r in prompted
        ),
        "prompted_accuracy": _rate(sum(r["prompted_prediction"] == r["gold_relation_id"] for r in prompted), len(prompted)),
        "prompted_score_margins": {
            "num_samples": len(all_margins),
            "mean_gold_margin": _rate(sum(all_margins), len(all_margins)),
            "mean_correct_margin": _rate(sum(correct_margins), len(correct_margins)),
            "mean_rerank_failed_margin": _rate(sum(rerank_failed_margins), len(rerank_failed_margins)),
        },
        "confusion": {"within_cluster": within, "cross_cluster": cross, "old_to_new": old_new, "new_to_old": new_old},
        "per_task": group_metrics("gold_task"),
        "per_relation": group_metrics("gold_relation_id"),
        "per_cluster": group_metrics("gold_cluster"),
    }


@torch.no_grad()
def prompt_statistics(model: Any, train_stats: dict[str, Any]) -> dict[str, Any]:
    """Read checkpoint component/effective norms and the optional pre-clip gradient summary."""
    bank = model.prompt_bank
    root = bank.root_prompt
    c_weight = float(getattr(bank.config, "cluster_prompt_weight", 1.0))
    use_clusters = bool(getattr(bank.config, "use_cluster_prompts", True))
    cluster_norms = {key: value.norm().item() for key, value in bank.cluster_prompts.items()}
    leaves: dict[int, dict[str, Any]] = {}
    for rel, lid in model.tree.relation_to_node.items():
        leaf = bank.leaf_prompts[lid]
        cid = model.tree.nodes[lid].parent_id
        cluster = bank.get_cluster_prompt_for_relation(rel, model.tree) if use_clusters else None
        effective = bank.get_effective_prompt(rel, model.tree)
        weighted_c_norm = float(c_weight * cluster.norm().item()) if cluster is not None else 0.0
        leaves[rel] = {
            "cluster": cid,
            "leaf_norm": leaf.norm().item(),
            "weighted_cluster_norm": weighted_c_norm,
            "effective_prompt_norm": effective.norm().item(),
            "leaf_root_cosine": F.cosine_similarity(leaf.flatten(), root.flatten(), dim=0).item() if root is not None else None,
            "leaf_cluster_cosine": F.cosine_similarity(leaf.flatten(), cluster.flatten(), dim=0).item() if cluster is not None else None,
            "root_cluster_cosine": F.cosine_similarity(root.flatten(), cluster.flatten(), dim=0).item() if root is not None and cluster is not None else None,
            "effective_root_cosine": F.cosine_similarity(effective.flatten(), root.flatten(), dim=0).item() if root is not None else None,
            "effective_leaf_cosine": F.cosine_similarity(effective.flatten(), leaf.flatten(), dim=0).item(),
        }
    n_rels = max(1, len(leaves))
    mean_leaf_norm = sum(row["leaf_norm"] for row in leaves.values()) / n_rels if leaves else 0.0
    mean_weighted_cluster_norm = sum(row["weighted_cluster_norm"] for row in leaves.values()) / n_rels if leaves else 0.0
    mean_effective_norm = sum(row["effective_prompt_norm"] for row in leaves.values()) / n_rels if leaves else 0.0
    mean_raw_cluster_norm = sum(cluster_norms.values()) / len(cluster_norms) if cluster_norms else 0.0
    buffer = io.BytesIO()
    torch.save(model.export_state(), buffer)
    memory = model.memory_breakdown_bytes()
    raw_anchor = model.prototype_bank.t1_raw_anchor_mean
    raw_anchor_bytes = raw_anchor.nbytes if raw_anchor is not None else 0
    tree_vector_bytes = sum(node.prototype.nbytes for node in model.tree.nodes.values() if node.prototype is not None)
    return {
        "root_norm": root.norm().item() if root is not None else None,
        "use_cluster_prompts": use_clusters,
        "cluster_prompt_weight": c_weight,
        "norm_summary": {
            "mean_leaf_norm": mean_leaf_norm,
            "mean_raw_cluster_norm": mean_raw_cluster_norm,
            "mean_weighted_cluster_norm": mean_weighted_cluster_norm,
            "mean_effective_prompt_norm": mean_effective_norm,
            "weighted_cluster_to_leaf_ratio": (mean_weighted_cluster_norm / mean_leaf_norm) if mean_leaf_norm > 1e-12 else 0.0,
        },
        "method_state_bytes": {
            **memory,
            "t1_raw_anchor_bytes": raw_anchor_bytes,
            "tree_prototype_vector_bytes": tree_vector_bytes,
            "total_retained_numeric_bytes": memory["total_persistent_state_bytes"] + raw_anchor_bytes + tree_vector_bytes,
            "serialized_method_state_with_metadata_bytes": buffer.tell(),
        },
        "cluster_norms": cluster_norms,
        "parent_mixture_summary": bank.parent_mixture_stats(model.tree),
        "per_relation": leaves,
        "gradient_norms": train_stats.get("prompt_gradient_norms"),
        "postfit_current_support_accuracy": train_stats.get("postfit_current_support_accuracy"),
    }


def write_error_analysis(
    output_dir: Path,
    stages: dict[int, list[dict[str, Any]]],
    prompt_stats: dict[int, dict[str, Any]],
    *,
    candidate_format: str = "jsonl.gz",
) -> dict[int, dict[str, Any]]:
    """Write versioned score rows, stage summaries and a report without example text."""
    if candidate_format not in CANDIDATE_FORMATS:
        raise ValueError(f"Unsupported candidate format: {candidate_format}")
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {stage: summarize_candidate_records(rows) for stage, rows in stages.items()}
    open_records = gzip.open if candidate_format == "jsonl.gz" else open
    with open_records(output_dir / f"candidate_diagnostics.{candidate_format}", "wt", encoding="utf-8") as handle:
        for rows in stages.values():
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    for stage, summary in summaries.items():
        stat = prompt_stats.get(stage, {})
        if stat.get("evaluation_split") == "support_holdout":
            fit_acc = stat.get("postfit_current_support_accuracy")
            heldout_acc = summary["per_task"].get(stage, {}).get("fused_accuracy")
            summary["current_task_support_gap"] = {
                "fit_accuracy": fit_acc,
                "heldout_accuracy": heldout_acc,
                "accuracy_difference": fit_acc - heldout_acc if fit_acc is not None and heldout_acc is not None else None,
            }
    for name, key in (("error_analysis", summaries), ("prompt_statistics", prompt_stats)):
        (output_dir / f"{name}.json").write_text(json.dumps(key, indent=2, allow_nan=False), encoding="utf-8")
    csv_rows = {
        "confusion_matrix": (
            ("stage", "gold_relation_id", "predicted_relation_id", "count"),
            [(stage, gold, pred, count) for stage, rows in stages.items()
             for (gold, pred), count in Counter((r["gold_relation_id"], r["final_prediction"]) for r in rows).items()],
        ),
    }
    for dimension in ("relation", "cluster"):
        csv_rows[f"per_{dimension}_metrics"] = (
            ("stage", dimension, "samples", "fused_accuracy", "candidate_recall", "cluster_accuracy"),
            [(stage, group, *row.values()) for stage, summary in summaries.items()
             for group, row in summary[f"per_{dimension}"].items()],
        )
    for name, (headers, rows) in csv_rows.items():
        with (output_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(rows)
    report = [
        "# M9.0 — Phân tích lỗi candidate reranking", "",
        "Stage và task trong JSON bắt đầu từ 0. Candidate oracle là tỷ lệ có gold trong Top-K.",
        "MRR xếp điểm hybrid giảm dần và dùng relation ID tăng dần khi đồng điểm.", "",
        "| Stage | Số mẫu | Đúng | Thiếu gold | Rerank sai | Candidate recall | Conditional accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stage, summary in summaries.items():
        counts = summary["decomposition"]
        recall = summary["oracle_candidate_accuracy"]
        accuracy = summary["conditional_fused_accuracy"]
        recall_cell = f"{recall:.2%}" if recall is not None else "—"
        accuracy_cell = f"{accuracy:.2%}" if accuracy is not None else "—"
        report.append(
            f"| T{stage + 1} | {summary['samples']} | {counts['correct']} | {counts['gold_absent']} | "
            f"{counts['rerank_failed']} | {recall_cell} | {accuracy_cell} |"
        )
    (output_dir / "error_analysis_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summaries


def verify_m9_resume(path: Path, config: Any, stream: TaskStreamBundle, git_info: dict[str, Any]) -> None:
    """Validate a trusted M9 checkpoint before resuming its exact run."""
    from src.dynatree_cre.checkpoint import file_sha256

    marker = path.with_suffix(".sha256")
    if not path.is_file() or not marker.is_file() or marker.read_text(encoding="ascii").strip() != file_sha256(path):
        raise ValueError(f"Missing or invalid checkpoint checksum: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected_git = payload["git_info"]
    for key in ("commit", "source_patch_sha256", "backbone_revision", "support_holdout_index"):
        if expected_git.get(key) != git_info.get(key):
            raise ValueError(f"M9 resume provenance mismatch for {key}.")
    if not git_info.get("commit"):
        raise ValueError("M9 resume requires a Git commit.")
    if (payload["dataset_fingerprint"], payload["task_order_fingerprint"]) != (
        stream.dataset_fingerprint, stream.task_order_fingerprint
    ):
        raise ValueError("M9 resume stream fingerprint mismatch.")
    if payload["config"] != config.to_dict():
        raise ValueError("M9 resume requires the same resolved configuration.")
    stage = payload["completed_task_id"]
    if not 0 <= stage < len(stream.tasks) or len(payload.get("stage_records", [])) != stage + 1:
        raise ValueError("M9 resume checkpoint has incomplete stage records.")
