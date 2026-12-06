"""TDD tests U13, U14, U15: gradient scope, paired extraction determinism, and CIL mask."""

from __future__ import annotations

import pytest
import torch

from src.dynatree_cre.jclr.data_track_b import build_synthetic_track_b_stream
from src.dynatree_cre.jclr.losses import RoutingClassifierAlignmentLoss, build_route_incidence_matrix
from src.dynatree_cre.jclr.model import JCLRConfig, JCLRModel


def _make_tiny_jclr_config(*, replay_mode: str = "paired_conditional", gamma: float = 0.1) -> JCLRConfig:
    return JCLRConfig(
        backbone="synthetic_tiny",
        pq=8,
        pz=8,
        prompt_length=4,
        max_seq_len=32,
        replay_mode=replay_mode,
        gamma=gamma,
        epochs_prompt=2,
        epochs_align=3,
        batch_size=4,
        eval_batch_size=8,
        samples_per_old_class=6,
        device="cpu",
    )


def test_u13_u14_u15_gradient_scope_extraction_and_cil_mask() -> None:
    cfg = _make_tiny_jclr_config()
    model = JCLRModel(cfg)
    stream = build_synthetic_track_b_stream(num_tasks=2, rels_per_task=2, train_per_rel=4, val_per_rel=2, test_per_rel=2)

    stream.set_active_task(0)
    t0_train = stream.get_train_split(0)
    model.expand_for_task(task_id=0, class_ids=t0_classes(t0_train))

    # Snapshots before training: BERT encoder must NEVER change
    bert_before = {k: v.detach().clone() for k, v in model.extractor.query_encoder.encoder.state_dict().items()}

    # 1) Real prompted step updates active task prompt (0), leaves frozen encoder untouched
    model.zero_grad()
    batch = model.extractor.collate(t0_train[:4], max_seq_len=cfg.max_seq_len, device="cpu")
    p_tok = model.prompt_pool.get_prompt_for_route(0).unsqueeze(0).expand(batch["input_ids"].size(0), -1, -1)
    z_real = model.extractor.encode_prompted(batch, p_tok)
    cls_logits = model.classifier(z_real)
    loss_real = torch.nn.functional.cross_entropy(cls_logits, batch["labels"])
    loss_real.backward()
    assert model.prompt_pool.route_prompts["0"].grad is not None
    assert float(model.prompt_pool.route_prompts["0"].grad.abs().sum()) > 0.0
    for k, v in model.extractor.query_encoder.encoder.state_dict().items():
        assert torch.equal(bert_before[k], v.detach())

    # Fit T1 projection once (resizing router & classifier to pq, pz)
    if not model.projection.frozen:
        q_real = model.extractor.encode_query(batch)
        model.fit_t1_projection(q_real, z_real.detach())

    # 2) Synthetic-only step updates ONLY router & classifier heads, NEVER prompt or encoder
    a_syn = torch.randn(6, cfg.pq)
    b_syn = torch.randn(6, cfg.pz)
    y_syn = torch.tensor([0, 1, 0, 1, 0, 1])
    r_syn = torch.zeros(6, dtype=torch.long)
    p0_before = model.prompt_pool.route_prompts["0"].detach().clone()

    loss_fn = RoutingClassifierAlignmentLoss(alpha=1.0, beta=1.0, gamma=cfg.gamma)
    A = build_route_incidence_matrix([0, 1], [0], {0: 0, 1: 0})
    model.zero_grad()
    out_syn = loss_fn(model.classifier(b_syn), model.router(a_syn), y_syn, r_syn, A)
    out_syn.total_loss.backward()
    assert model.prompt_pool.route_prompts["0"].grad is None
    assert model.router.current_weights.grad is not None
    assert model.classifier.current_weights.grad is not None
    assert torch.equal(model.prompt_pool.route_prompts["0"].detach(), p0_before)

    # 3) U14: Paired extraction determinism & zero dropout
    pairs1 = model.extractor.extract_paired(
        t0_train, route_id=0, prompt_pool=model.prompt_pool, max_seq_len=cfg.max_seq_len, batch_size=2, device="cpu"
    )
    pairs2 = model.extractor.extract_paired(
        t0_train, route_id=0, prompt_pool=model.prompt_pool, max_seq_len=cfg.max_seq_len, batch_size=4, device="cpu"
    )
    assert torch.allclose(pairs1.q, pairs2.q, atol=1e-6)
    assert torch.allclose(pairs1.z, pairs2.z, atol=1e-6)
    assert torch.equal(pairs1.y, pairs2.y)

    # 4) U15: Primary CIL predict spans ALL seen classes without oracle mask/task_id
    stream.set_active_task(1)
    model.expand_for_task(task_id=1, class_ids=[2, 3])
    # Force high logit on old class 0 even when true sample belongs to task 1; primary must pick 0 (not mask to [2,3])
    with torch.no_grad():
        model.classifier.old_weights.zero_()
        model.classifier.current_weights.zero_()
        # Set slot 0 (old class 0) directional bias via strong weight matching feature direction
        b_probe = torch.ones(1, cfg.pz)
        model.classifier.old_weights[0].fill_(10.0)
        logits_all = model.classifier(b_probe)
        assert logits_all.shape == (1, 4)
        assert int(logits_all.argmax(dim=-1).item()) == 0
    # Unseen class query must fail in classifier map
    with pytest.raises(KeyError):
        model.classifier.class_ids_to_slots(torch.tensor([99]))
    # Primary eval does not accept task_id in forward predict
    pred_out = model.predict_cil(batch)
    assert pred_out["logits_z"].shape[1] == 4


def t0_classes(samples):
    return sorted({int(s.class_idx) for s in samples})
