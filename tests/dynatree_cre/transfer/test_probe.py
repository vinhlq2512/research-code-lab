"""TDD tests for M8.2 Direct Cluster Prompt Transfer Probing (Gate 2)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dynatree_cre import (
    DynaTreeConfig,
    DynaTreeCREModel,
    DynaTreeContinualTrainer,
    build_synthetic_task_stream,
)
from src.dynatree_cre.transfer.episode_builder import build_current_task_episode_folds
from src.dynatree_cre.transfer.probe import (
    DirectTransferProbe,
    evaluate_task_transfer_matrix,
)
from src.dynatree_cre.transfer.types import ProbeClassifierContext


def _tiny_config(tmp_path: Path, steps: int = 2) -> DynaTreeConfig:
    cfg = DynaTreeConfig()
    cfg.prototype.encoder = "synthetic_tiny"
    cfg.training.device = "cpu"
    cfg.training.epochs_per_task = 2
    cfg.prompt.length = 4
    cfg.routing.strategy = "hybrid_tree_routing"
    cfg.routing.inference_mode = "candidate_rerank"
    cfg.routing.hybrid_cluster_gamma = 0.25
    cfg.experiment.seed = 2021
    cfg.experiment.output_dir = str(tmp_path / "run")
    cfg.transfer.enabled = True
    cfg.transfer.probe_support_shots = 3
    cfg.transfer.probe_query_shots = 2
    cfg.transfer.probe_num_folds = 3
    cfg.transfer.probe_adaptation_steps = steps
    cfg.transfer.probe_include_zero_step = True
    cfg.transfer.probe_include_singleton_control = True
    return cfg


def test_episode_folds_preserve_strict_disjointness_across_all_folds() -> None:
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=4, train_shot=5, test_shot=4)
    folds = build_current_task_episode_folds(
        stream.tasks[1], support_shots=3, query_shots=2, num_folds=3, seed=2021
    )
    assert len(folds) == 3
    query_signatures = []
    for f in folds:
        q_sigs = []
        for r in f.relation_ids:
            assert len(f.support_by_rel[r]) == 3
            assert len(f.query_by_rel[r]) == 2
            assert set(map(id, f.support_by_rel[r])).isdisjoint(set(map(id, f.query_by_rel[r])))
            q_sigs.append(tuple(s.marked_text for s in f.query_by_rel[r]))
        query_signatures.append(tuple(q_sigs))
    # Multiple folds should evaluate distinct rotated query subsets
    assert len(set(query_signatures)) == 3


def test_probe_rejects_single_class_context(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path)
    model = DynaTreeCREModel(cfg, local_files_only=True)
    stream = build_synthetic_task_stream(num_tasks=1, relations_per_task=2, train_shot=5, test_shot=4)
    fold = build_current_task_episode_folds(stream.tasks[0], 3, 2, 1, seed=2021)[0]
    probe = DirectTransferProbe(model=model)
    r = fold.relation_ids[0]
    ctx = ProbeClassifierContext(
        target_relation_id=r,
        candidate_relation_ids=[r],  # Invalid single class!
        rel_to_slot={r: 0},
        support_by_rel={r: fold.support_by_rel[r]},
        init_leaf_prompt=torch.zeros(4, model.hidden_size),
    )
    with pytest.raises(ValueError, match=">= 2"):
        probe.evaluate(
            relation_support=fold.support_by_rel[r],
            relation_query=fold.query_by_rel[r],
            source_cluster_prompt=torch.zeros(4, model.hidden_size),
            root_prompt=model.prompt_bank.root_prompt.detach(),
            classifier_context=ctx,
            config=cfg.transfer,
            source_cluster_id="cluster_000",
            fold_id=0,
        )


def test_probe_detects_positive_and_negative_transfer_and_isolates_frozen_state(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path, steps=2)
    model = DynaTreeCREModel(cfg, local_files_only=True)
    stream = build_synthetic_task_stream(num_tasks=1, relations_per_task=4, train_shot=5, test_shot=4)
    task0 = stream.tasks[0]
    fold = build_current_task_episode_folds(task0, 3, 2, 1, seed=2021)[0]

    target_r = fold.relation_ids[0]
    neg_r = fold.relation_ids[1]
    root_p = model.prompt_bank.root_prompt.detach().clone()

    # Construct a controlled synthetic encoder forward where adding a helpful cluster prompt (+P_good)
    # pushes target_r representations cleanly closer to a positive margin than baseline or harmful prompt!
    good_cluster = torch.full((4, model.hidden_size), 0.25, dtype=torch.float32)

    # (1) Real model invariance + identical initialization + optimizer isolation + runtime reporting
    probe_real = DirectTransferProbe(model=model)
    snapshot_before = model.snapshot_frozen_state()
    opt = torch.optim.AdamW(model.prompt_bank.trainable_parameters(), lr=1e-3)
    opt_state_before = opt.state_dict()
    param_names_before = [n for n, _ in model.named_parameters()]

    ctx = ProbeClassifierContext(
        target_relation_id=target_r,
        candidate_relation_ids=list(fold.relation_ids),
        rel_to_slot={r: idx for idx, r in enumerate(fold.relation_ids)},
        support_by_rel=fold.support_by_rel,
        init_leaf_prompt=torch.zeros(4, model.hidden_size),
        init_cluster_prompt=torch.zeros(4, model.hidden_size),
        leaf_lr=float(cfg.transfer.probe_lr),
        scale=float(cfg.transfer.classifier_scale),
        max_seq_length=cfg.prototype.max_seq_length,
        seed=cfg.experiment.seed,
    )
    res_real = probe_real.evaluate(
        relation_support=fold.support_by_rel[target_r],
        relation_query=fold.query_by_rel[target_r],
        source_cluster_prompt=good_cluster,
        root_prompt=root_p,
        classifier_context=ctx,
        config=cfg.transfer,
        source_cluster_id="cluster_000",
        fold_id=0,
    )
    assert res_real.valid
    assert math.isclose(
        res_real.absolute_transfer,
        res_real.baseline_loss - res_real.inherited_loss,
        rel_tol=1e-6,
        abs_tol=1e-6,
    )
    assert res_real.zero_step_absolute_transfer is not None
    assert res_real.singleton_loss is not None
    assert res_real.runtime_ms > 0.0
    assert res_real.bert_forward_samples > 0
    assert res_real.bert_backward_calls > 0
    model.assert_frozen_unchanged(snapshot_before)
    assert [n for n, _ in model.named_parameters()] == param_names_before
    assert opt.state_dict() == opt_state_before
    for _, p in model.named_parameters():
        assert p.grad is None

    # (2) Controlled synthetic sign test proving negative transfer gives T_abs < 0 and positive gives T_abs > 0
    class _SignTestProbeModel:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.hidden_size = 4
            self.rep_dim = 4
            self.query_encoder = self
            self.tokenizer = model.query_encoder.tokenizer

        def eval(self) -> None:
            return None

        def forward_prompted(self, input_ids, attention_mask, e1_indices, e2_indices, prompt_embeds):
            # Feature 0 represents target axis when tok hash matches target_r, else negative class axis
            target_tok_id = int(self.tokenizer([f"rel{target_r}"])["input_ids"][0, 1].item())
            is_tgt = (input_ids == target_tok_id).any(dim=1).float()  # [B]
            p_mean = prompt_embeds.mean(dim=(1, 2))  # [B]
            # Without helpful prompt (p_mean=0), target sits partly ambiguous with dim 2;
            # positive cluster (+1.5) concentrates target onto dim 0 (better separation -> lower loss -> T_abs > 0);
            # harmful cluster (-10.0) flips/pushes target toward negative class dim 1 (higher loss -> T_abs < 0).
            f0 = is_tgt * (0.3 + 2.0 * torch.clamp(p_mean, min=0.0) - torch.clamp(-p_mean, min=0.0)) + (1.0 - is_tgt) * (-1.0)
            f1 = (1.0 - is_tgt) * 2.0 + is_tgt * torch.where(p_mean < -5.0, torch.full_like(p_mean, 4.0), torch.zeros_like(p_mean))
            f2 = is_tgt * torch.where(p_mean < 0.5, torch.full_like(p_mean, 1.5), torch.full_like(p_mean, 0.1))
            f3 = torch.zeros_like(p_mean)
            return torch.stack([f0, f1, f2, f3], dim=-1)

    sign_probe = DirectTransferProbe(model=_SignTestProbeModel())
    cfg_zero = _tiny_config(tmp_path, steps=0)
    cfg_zero.transfer.probe_include_singleton_control = False
    ctx_sign = ProbeClassifierContext(
        target_relation_id=target_r,
        candidate_relation_ids=[target_r, neg_r],
        rel_to_slot={target_r: 0, neg_r: 1},
        support_by_rel={target_r: fold.support_by_rel[target_r], neg_r: fold.support_by_rel[neg_r]},
        init_leaf_prompt=torch.zeros(4, 4),
        scale=10.0,
        max_seq_length=cfg.prototype.max_seq_length,
    )
    pos_res = sign_probe.evaluate(
        relation_support=fold.support_by_rel[target_r],
        relation_query=fold.query_by_rel[target_r],
        source_cluster_prompt=torch.full((4, 4), 1.5),
        root_prompt=torch.zeros(4, 4),
        classifier_context=ctx_sign,
        config=cfg_zero.transfer,
        source_cluster_id="pos_cluster",
        fold_id=0,
    )
    neg_res = sign_probe.evaluate(
        relation_support=fold.support_by_rel[target_r],
        relation_query=fold.query_by_rel[target_r],
        source_cluster_prompt=torch.full((4, 4), -10.0),
        root_prompt=torch.zeros(4, 4),
        classifier_context=ctx_sign,
        config=cfg_zero.transfer,
        source_cluster_id="neg_cluster",
        fold_id=0,
    )
    assert pos_res.absolute_transfer > 0.0
    assert neg_res.absolute_transfer < 0.0


def test_evaluate_task_transfer_matrix_after_t1_smoke_and_no_leakage(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path, steps=2)
    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=4, train_shot=5, test_shot=4)
    # Train ONLY T1 cleanly, then run DirectTransferProbe for T2 relations over T1 frozen clusters
    from dataclasses import replace

    t1_only = replace(stream, tasks=[stream.tasks[0]])
    model = DynaTreeCREModel(cfg, local_files_only=True)
    trainer = DynaTreeContinualTrainer(model=model, config=cfg, stream=t1_only, output_dir=tmp_path / "t1_run")
    trainer.run()

    # Register T2 prototypes from T2 train_samples (strictly Phase B) so raw/centered cosine comparators exist
    t2 = stream.tasks[1]
    t2_protos = trainer._phase_b_build_prototypes(t2)
    frozen_before = model.snapshot_frozen_state()

    out_dir = tmp_path / "probe_t2"
    summary = evaluate_task_transfer_matrix(
        model=model,
        task=t2,
        new_prototypes=t2_protos,
        transfer_cfg=cfg.transfer,
        max_seq_length=cfg.prototype.max_seq_length,
        seed=cfg.experiment.seed,
        output_dir=out_dir,
    )
    model.assert_frozen_unchanged(frozen_before)
    assert summary["num_clusters"] == len(model.tree.cluster_ids())
    assert summary["num_relations"] == len(t2.relations)
    assert (out_dir / "probe_matrix.csv").exists()
    assert (out_dir / "probe_results.json").exists()
    assert (out_dir / "probe_summary.json").exists()


def test_m8_2_probe_yaml_config_loads_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    cfg = DynaTreeConfig.from_yaml(
        repo_root / "configs/ta_dynatree_cre/ta_v1_probe_smoke_fewrel_t1_t2_seed2021.yaml"
    )
    assert cfg.transfer.enabled is True
    assert cfg.transfer.probe_support_shots == 3
    assert cfg.transfer.probe_query_shots == 2
    assert cfg.transfer.probe_num_folds == 3
    assert cfg.transfer.probe_adaptation_steps == 3
    assert cfg.transfer.retain_historical_pairs is False

