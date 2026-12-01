"""TDD tests U09, U10, U11: route incidence matrix, additive CE null theorem, and coupled JS."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.dynatree_cre.jclr.losses import RoutingClassifierAlignmentLoss, build_route_incidence_matrix


def test_u11_route_incidence_and_t1_zero_js() -> None:
    class_to_route = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2}
    A = build_route_incidence_matrix(
        seen_class_ids=[0, 1, 2, 3, 4],
        seen_route_ids=[0, 1, 2],
        class_to_route=class_to_route,
    )
    assert A.shape == (3, 5)
    assert torch.allclose(A.sum(dim=0), torch.ones(5))

    # T1 single-route invariance: single route => p_r == 1 and p_group == 1 => JS == 0 identically
    A_t1 = build_route_incidence_matrix(seen_class_ids=[0, 1, 2], seen_route_ids=[0], class_to_route={0: 0, 1: 0, 2: 0})
    loss_fn = RoutingClassifierAlignmentLoss(alpha=1.0, beta=1.0, gamma=0.5)
    out_t1 = loss_fn(
        logits_z=torch.randn(8, 3),
        logits_q=torch.randn(8, 1),
        y=torch.randint(0, 3, (8,)),
        routes=torch.zeros(8, dtype=torch.long),
        incidence_matrix=A_t1,
    )
    assert float(out_t1.js_loss) == 0.0


def test_u09_no_coupling_theorem_full_batch_ce_invariance() -> None:
    torch.manual_seed(17)
    n, pq, pz, c_num, r_num = 64, 4, 6, 4, 2
    a = torch.randn(n, pq)
    b = torch.randn(n, pz)
    y = torch.arange(c_num).repeat_interleave(n // c_num)
    routes = y // 2

    # Permute b strictly within class (matching C6 vs C3 null)
    b_shuf = b.clone()
    for cid in range(c_num):
        idx = (y == cid).nonzero(as_tuple=True)[0]
        perm = idx[torch.randperm(idx.numel())]
        b_shuf[idx] = b[perm]

    gq = nn.Linear(pq, r_num)
    gz = nn.Linear(pz, c_num)
    A = build_route_incidence_matrix([0, 1, 2, 3], [0, 1], {0: 0, 1: 0, 2: 1, 3: 1})

    loss_null = RoutingClassifierAlignmentLoss(alpha=1.0, beta=1.0, gamma=0.0)
    out1 = loss_null(gz(b), gq(a), y, routes, A)
    out1.total_loss.backward()
    grad_q1 = gq.weight.grad.clone()
    grad_z1 = gz.weight.grad.clone()

    gq.zero_grad()
    gz.zero_grad()
    out2 = loss_null(gz(b_shuf), gq(a), y, routes, A)
    out2.total_loss.backward()
    assert torch.allclose(out1.total_loss, out2.total_loss, atol=1e-6)
    assert torch.allclose(grad_q1, gq.weight.grad, atol=1e-6)
    assert torch.allclose(grad_z1, gz.weight.grad, atol=1e-6)


def test_u10_coupled_js_behavior_and_pairing_sensitivity() -> None:
    A = build_route_incidence_matrix([0, 1, 2, 3], [0, 1], {0: 0, 1: 0, 2: 1, 3: 1})
    loss_fn = RoutingClassifierAlignmentLoss(alpha=0.0, beta=0.0, gamma=1.0)

    # Identical induced route posteriors give zero JS
    logits_q_same = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    logits_z_same = torch.tensor([[2.0, -50.0, 0.0, -50.0], [0.0, -50.0, 2.0, -50.0]])
    out_zero = loss_fn(logits_z_same, logits_q_same, torch.tensor([0, 2]), torch.tensor([0, 1]), A)
    assert float(out_zero.js_loss) < 1e-6

    # Within-class multimodal case where paired (a, b) agree on which route-subcluster mode each sample is in,
    # whereas within-class shuffle breaks sample-level posterior agreement and strictly increases JS!
    logits_q = torch.tensor([[5.0, 0.0], [0.0, 5.0]], requires_grad=True)
    logits_z_paired = torch.tensor([[5.0, -50.0, 0.0, -50.0], [0.0, -50.0, 5.0, -50.0]], requires_grad=True)
    logits_z_shuf = logits_z_paired[[1, 0]].detach().clone().requires_grad_(True)
    y = torch.tensor([0, 0])
    routes = torch.tensor([0, 0])

    out_paired = loss_fn(logits_z_paired, logits_q, y, routes, A)
    out_shuf = loss_fn(logits_z_shuf, logits_q.detach().clone().requires_grad_(True), y, routes, A)
    assert float(out_paired.js_loss.detach().item()) < 1e-5
    assert float(out_shuf.js_loss.detach().item()) > 0.3
    out_shuf.total_loss.backward()
    assert torch.isfinite(logits_z_shuf.grad).all()
