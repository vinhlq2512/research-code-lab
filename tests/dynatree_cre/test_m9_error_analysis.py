"""Public diagnostic and synthetic DT-C4.4 regression tests."""

import gzip
import json

import pytest
import torch

from src.data.protocol_v1_loader import collate_samples_for_bert
from src.dynatree_cre.benchmark import build_synthetic_task_stream
from src.dynatree_cre.config import DynaTreeConfig
from src.dynatree_cre.error_analysis import (
    analyze_candidate_record,
    audit_split_overlap,
    build_support_holdout_stream,
    collect_stage_diagnostics,
    summarize_candidate_records,
    verify_m9_resume,
    write_error_analysis,
)
from src.dynatree_cre.model import DynaTreeCREModel
from src.dynatree_cre.trainer import DynaTreeContinualTrainer, set_deterministic_seed


def row(gold, candidates, fused, scores, raw=1, prompted=2):
    return analyze_candidate_record(
        stage=1, sample_index=0, gold=gold, ordered=[1, 2, 3],
        candidates=candidates, final=fused, raw=raw, prompted=prompted, hybrid_scores=scores,
        relation_to_task={1: 0, 2: 1, 3: 0}, relation_to_cluster={1: "a", 2: "a", 3: "b"},
    )


def test_error_categories_ranks_and_cluster_confusion():
    records = [
        row(1, [1, 2], 1, [0.9, 0.8, 0.1]),
        row(2, [1, 3], 3, [0.9, 0.1, 0.8], prompted=3),
        row(2, [1, 2], 1, [0.9, 0.8, 0.1]),
    ]
    summary = summarize_candidate_records(records)
    assert summary["decomposition"] == {"correct": 1, "gold_absent": 1, "rerank_failed": 1}
    assert summary["oracle_candidate_accuracy"] == pytest.approx(2 / 3)
    assert summary["conditional_fused_accuracy"] == 0.5
    assert summary["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 2) / 3)
    assert summary["confusion"]["within_cluster"] == 1
    assert summary["confusion"]["cross_cluster"] == 1
    assert summary["confusion"]["new_to_old"] == 2
    assert summary["raw_correct_to_prompted_incorrect"] == 1
    assert summary["raw_incorrect_to_prompted_correct"] == 1


def test_ties_empty_and_out_of_candidate_predictions():
    tied = row(1, [2], 2, [0.9, 0.9, 0.1], prompted=2)
    assert tied["gold_rank"] == 1
    assert tied["gold_tie_count"] == 2
    assert tied["outcome"] == "gold_absent"
    empty = row(1, [], None, [0.9, 0.8, 0.1], prompted=None)
    assert empty["outcome"] == "gold_absent"
    assert summarize_candidate_records([empty])["conditional_fused_accuracy"] is None
    assert summarize_candidate_records([])["fused_accuracy"] is None
    with pytest.raises(ValueError, match="outside"):
        row(1, [2], 1, [0.9, 0.9, 0.1])


def test_support_holdout_uses_only_original_support():
    source = build_synthetic_task_stream(num_tasks=2, relations_per_task=2, train_shot=5, test_shot=3)
    dev = build_support_holdout_stream(source, held_out_index=4)
    assert dev.dataset_fingerprint != source.dataset_fingerprint
    assert audit_split_overlap(dev)["unique_marked_inputs"] == 0
    assert dev.task_order_fingerprint == source.task_order_fingerprint
    for old, split in zip(source.tasks, dev.tasks):
        assert len(split.train_samples) == 8
        assert len(split.test_samples) == 2
        assert all(s in old.train_samples and s not in old.test_samples for s in split.test_samples)
        assert all(s not in split.train_samples for s in split.test_samples)
        assert len(old.train_samples) == 10


def make_config():
    return DynaTreeConfig.from_dict({
        "method": {"variant": "DT-C4.4"},
        "prototype": {
            "encoder": "synthetic_tiny", "max_seq_length": 32,
            "similarity_space": "t1_centered_cosine", "retrieval_similarity_space": "raw_cosine",
        },
        "prompt": {"length": 8, "use_root_prompt": True, "use_cluster_prompts": True},
        "routing": {
            "strategy": "hybrid_tree_routing", "inference_mode": "candidate_rerank",
            "top_k": 5, "hybrid_cluster_gamma": 0.25, "rerank_fusion_lambda": 0.5,
        },
        "training": {"epochs_per_task": 1, "batch_size": 4, "eval_batch_size": 8, "device": "cpu"},
        "experiment": {"experiment_id": "DT-C4.4-synthetic", "dataset": "synthetic"},
    })


def test_diagnostics_use_production_predictions_and_resume(tmp_path):
    config = make_config()
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=3, train_shot=2, test_shot=2)
    set_deterministic_seed(config.experiment.seed)
    model = DynaTreeCREModel(config)
    path = tmp_path / "uninterrupted"
    git_info = {"commit": "synthetic-test"}
    metrics = DynaTreeContinualTrainer(
        model, config, stream, output_dir=path, run_id="original", git_info=git_info, collect_prompt_gradients=True
    ).run()

    batch = collate_samples_for_bert(
        stream.tasks[1].test_samples, model.query_encoder.tokenizer, model.device, 32
    )
    batch = {k: v for k, v in batch.items() if k not in ("labels", "task_ids")}
    model.eval()
    baseline = model.forward_batch(**batch)
    traced = model.forward_batch(**batch, capture_retrieval_scores=True)
    for key in ["logits", "ncm_logits"]:
        assert torch.equal(baseline[key], traced[key])
    assert torch.equal(baseline["routing"].selected_relation_ids, traced["routing"].selected_relation_ids)
    assert "retrieval_scores" not in baseline["rerank_details"]
    assert traced["rerank_details"]["retrieval_scores"].shape == (6, 6)

    records = collect_stage_diagnostics(model, stream, 1)
    summary = summarize_candidate_records(records)
    assert summary["fused_accuracy"] == metrics["final_ncm_whole_accuracy"]
    assert summary["oracle_candidate_accuracy"] == metrics["stages"][1]["eval_stats"]["rerank_diagnostics"]["candidate_recall_at_k"]
    assert set(summary["per_task"]) == {0, 1}
    assert sum(summary["decomposition"].values()) == 12
    assert all(len(r["candidate_relation_ids"]) == 5 for r in records)
    assert all(r["gold_task"] <= 1 for r in records)
    gradient = metrics["stages"][1]["train_stats"]["prompt_gradient_norms"]
    assert gradient["root"]["steps_with_gradient"] == 0
    assert gradient["leaf"]["steps_with_gradient"] > 0

    checkpoint = path / "checkpoints/after_T1/state.pt"
    verify_m9_resume(checkpoint, config, stream, git_info)
    with pytest.raises(ValueError, match="provenance mismatch"):
        verify_m9_resume(checkpoint, config, stream, {"commit": "other"})
    set_deterministic_seed(config.experiment.seed)
    restarted = DynaTreeCREModel(config)
    DynaTreeContinualTrainer(
        restarted, config, stream, output_dir=tmp_path / "resumed", run_id="restart",
        git_info=git_info, collect_prompt_gradients=True
    ).run(resume_from=checkpoint)
    assert records == collect_stage_diagnostics(restarted, stream, 1)
    assert json.loads((tmp_path / "resumed" / "manifest.json").read_text())["run_id"] == "original"
    full_resources = json.loads((path / "resource_metrics.json").read_text())
    resumed_resources = json.loads((tmp_path / "resumed" / "resource_metrics.json").read_text())
    assert resumed_resources["total_bert_sample_forward_passes"] == full_resources["total_bert_sample_forward_passes"]
    checkpoint.with_suffix(".sha256").write_text("corrupt\n")
    with pytest.raises(ValueError, match="checksum"):
        verify_m9_resume(checkpoint, config, stream, git_info)
    diag_dir = tmp_path / "diagnostics"
    write_error_analysis(diag_dir, {1: records}, {1: {"leaf_gradient": gradient["leaf"]}})
    with gzip.open(diag_dir / "candidate_diagnostics.jsonl.gz", "rt") as handle:
        saved_rows = [json.loads(line) for line in handle]
    assert len(saved_rows) == 12
    assert all("text" not in key for key in saved_rows[0])
    for name in ("error_analysis.json", "confusion_matrix.csv", "per_relation_metrics.csv",
                 "per_cluster_metrics.csv", "prompt_statistics.json", "error_analysis_report.md"):
        assert (diag_dir / name).is_file()
    write_error_analysis(diag_dir, {1: records}, {}, candidate_format="jsonl")
    assert len((diag_dir / "candidate_diagnostics.jsonl").read_text().splitlines()) == 12
