"""TDD tests U17 (buffer release), U18 (checkpoint/resume), and I01 (3-task CPU pipeline)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.dynatree_cre.jclr.data_track_b import build_synthetic_track_b_stream
from src.dynatree_cre.jclr.trainer import JCLRConfig, JCLRTrainer


def test_i01_u17_u18_tiny_3task_pipeline_resume_and_controls(tmp_path: Path) -> None:
    stream = build_synthetic_track_b_stream(num_tasks=3, rels_per_task=2, train_per_rel=6, val_per_rel=2, test_per_rel=3)

    # Verify C0..C9 all run cleanly end-to-end on tiny 3-task CPU fixture
    results = {}
    for variant, replay_mode, gamma, head_type in (
        ("C0", "none", 0.0, "cosine"),
        ("C1", "independent_marginal", 0.0, "cosine"),
        ("C2", "independent_marginal", 0.1, "cosine"),
        ("C3", "paired_conditional", 0.0, "cosine"),
        ("C4", "paired_conditional", 0.1, "cosine"),
        ("C5", "shuffled_within_class", 0.1, "cosine"),
        ("C6", "shuffled_within_class", 0.0, "cosine"),
        ("C7", "independent_diag", 0.1, "cosine"),
        ("C8", "analytic_ridge", 0.0, "linear"),
        ("C9", "task_pooled_independent", 0.1, "cosine"),
    ):
        cfg = JCLRConfig(
            variant=variant,
            backbone="synthetic_tiny",
            pq=8,
            pz=8,
            prompt_length=4,
            max_seq_len=32,
            replay_mode=replay_mode,
            gamma=gamma,
            head_type=head_type,
            epochs_prompt=2,
            epochs_align=3,
            batch_size=4,
            eval_batch_size=8,
            samples_per_old_class=6,
            seed=2021,
            device="cpu",
        )
        out_dir = tmp_path / variant
        trainer = JCLRTrainer(cfg, stream, output_dir=out_dir)
        res = trainer.run()
        results[variant] = res
        assert len(res["metrics_summary"]["accuracy_matrix"]) == 3
        assert res["metrics_summary"]["accuracy_matrix"][0][2] is None
        assert res["transient_buffers_cleared"] is True
        assert trainer.last_extracted_pairs is None  # U17 buffer cleanup
        assert "seed_manifest" in res
        assert res["stages"][0]["dev_conditional"]["val_post_align"] is True
        assert 0.0 <= res["stages"][0]["dev_conditional"]["val_cil_acc"] <= 1.0
        assert "projection_diag" in res["stages"][0]["dev_conditional"]
        assert set(res["stages"][-1]["eval_stats"]["protocol_macros"].keys()) == {
            "wave_compatible_raw",
            "clean_marked_test",
            "entity_pair_overlap_diagnostic",
        }

        # Verify byte accounting reported cleanly
        assert "memory_bytes" in res
        assert "allocated_bytes" in res["memory_bytes"]

    # U18: Checkpoint resume at after_T1 matches uninterrupted C4 exactly
    ckpt_t1 = tmp_path / "C4" / "checkpoints" / "after_T1" / "state.pt"
    assert ckpt_t1.is_file() and ckpt_t1.with_suffix(".sha256").is_file()

    cfg_c4 = JCLRConfig(
        variant="C4",
        backbone="synthetic_tiny",
        pq=8,
        pz=8,
        prompt_length=4,
        max_seq_len=32,
        replay_mode="paired_conditional",
        gamma=0.1,
        epochs_prompt=2,
        epochs_align=3,
        batch_size=4,
        eval_batch_size=8,
        samples_per_old_class=6,
        seed=2021,
        device="cpu",
    )
    trainer_res = JCLRTrainer(cfg_c4, stream, output_dir=tmp_path / "C4_resumed")
    res_cont = trainer_res.run(resume_from=ckpt_t1)
    assert res_cont["metrics_summary"]["final_macro"] == pytest.approx(results["C4"]["metrics_summary"]["final_macro"])
    assert res_cont["metrics_summary"]["aia"] == pytest.approx(results["C4"]["metrics_summary"]["aia"])
    assert trainer_res.bank.seen_class_ids() == [0, 1, 2, 3, 4, 5]

    # Verify relation-level query routing (relation_max / relation_logsumexp) + C8 analytic_ridge + js_temperature
    for gran, rmode, htype, tau in (
        ("relation_logsumexp", "paired_conditional", "cosine", 3.0),
        ("relation_max", "analytic_ridge", "linear", 1.0),
    ):
        rcfg = JCLRConfig(
            variant=f"REL_{gran}_{rmode}",
            backbone="synthetic_tiny",
            pq=8,
            pz=8,
            prompt_length=4,
            max_seq_len=32,
            replay_mode=rmode,
            gamma=0.5 if rmode != "analytic_ridge" else 0.0,
            js_temperature=tau,
            router_granularity=gran,
            head_type=htype,
            epochs_prompt=2,
            epochs_align=3,
            batch_size=4,
            eval_batch_size=8,
            samples_per_old_class=6,
            seed=2021,
            device="cpu",
        )
        rtrainer = JCLRTrainer(rcfg, stream, output_dir=tmp_path / rcfg.variant)
        rres = rtrainer.run()
        assert len(rres["metrics_summary"]["accuracy_matrix"]) == 3
        assert len(rtrainer.model.router.seen_ids) == 6
        assert rtrainer.model.get_route_ids() == [0, 1, 2]

    # Verify precision="fp16" safely degrades to non-AMP on CPU AND keep_last_checkpoint prunes old task ckpts
    keep_dir = tmp_path / "KEEP_LAST"
    kcfg = JCLRConfig(
        variant="KEEP_LAST",
        backbone="synthetic_tiny",
        pq=8,
        pz=8,
        prompt_length=4,
        max_seq_len=32,
        replay_mode="independent_marginal",
        router_granularity="relation_logsumexp",
        precision="fp16",
        keep_last_checkpoint=True,
        epochs_prompt=2,
        epochs_align=2,
        batch_size=4,
        eval_batch_size=8,
        samples_per_old_class=4,
        seed=2021,
        device="cpu",
    )
    ktrainer = JCLRTrainer(kcfg, stream, output_dir=keep_dir)
    assert ktrainer.model.extractor.use_amp is False
    ktrainer.run()
    assert not (keep_dir / "checkpoints" / "after_T1").exists()
    assert not (keep_dir / "checkpoints" / "after_T2").exists()
    assert (keep_dir / "checkpoints" / "after_T3" / "state.pt").is_file()
    assert (keep_dir / "checkpoints" / "after_T3" / "state.sha256").is_file()


def test_router_fix_balance_mlp_reinit_and_resume(tmp_path: Path) -> None:
    stream = build_synthetic_track_b_stream(num_tasks=3, rels_per_task=2, train_per_rel=6, val_per_rel=2, test_per_rel=3)
    with pytest.raises(ValueError, match="analytic_ridge"):
        JCLRConfig(replay_mode="analytic_ridge", router_hidden_dim=16).validate()
    with pytest.raises(ValueError, match="router_dropout"):
        JCLRConfig(router_dropout=1.0).validate()
    with pytest.raises(ValueError, match="align_lr_schedule"):
        JCLRConfig(align_lr_schedule="step").validate()
    with pytest.raises(ValueError, match="ce_label_smoothing"):
        JCLRConfig(ce_label_smoothing=-0.1).validate()

    cfg = JCLRConfig(
        variant="ROUTER_FIX_C4",
        backbone="synthetic_tiny",
        pq=8,
        pz=8,
        projection_mode="orthonormal_random",
        prompt_length=4,
        max_seq_len=32,
        replay_mode="paired_conditional",
        router_granularity="relation_logsumexp",
        router_scale=20.0,
        router_hidden_dim=16,
        router_dropout=0.25,
        align_lr_schedule="cosine",
        ce_label_smoothing=0.05,
        balance_align_classes=True,
        reinit_router_on_align=True,
        align_batch_size=8,
        gamma=0.5,
        js_temperature=3.0,
        epochs_prompt=2,
        epochs_align=3,
        batch_size=4,
        eval_batch_size=8,
        samples_per_old_class=10,
        seed=2021,
        device="cpu",
    )
    out_dir = tmp_path / "ROUTER_FIX_C4"
    trainer = JCLRTrainer(cfg, stream, output_dir=out_dir)
    bal = trainer._balanced_current_indices(torch.tensor([2, 2, 3]), target_n=5)
    assert bal.numel() == 10
    res = trainer.run()
    assert len(res["metrics_summary"]["accuracy_matrix"]) == 3
    assert trainer.model.router.hidden_dim == 16
    assert trainer.model.router.feat_dim == 16
    assert trainer.model.router.dropout == pytest.approx(0.25)

    ckpt_t1 = out_dir / "checkpoints" / "after_T1" / "state.pt"
    trainer_res = JCLRTrainer(cfg, stream, output_dir=tmp_path / "ROUTER_FIX_RESUMED")
    res_cont = trainer_res.run(resume_from=ckpt_t1)
    assert trainer_res.model.router.dropout == pytest.approx(0.25)
    assert res_cont["metrics_summary"]["final_macro"] == pytest.approx(res["metrics_summary"]["final_macro"])
    assert res_cont["metrics_summary"]["aia"] == pytest.approx(res["metrics_summary"]["aia"])
