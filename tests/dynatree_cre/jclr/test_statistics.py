"""TDD tests U03-U06, U12, U17: joint statistics, shrinkage, PSD coherency, projection, and memory bank."""

from __future__ import annotations

import pytest
import torch

from src.dynatree_cre.jclr.memory import StatisticalMemoryBank
from src.dynatree_cre.jclr.projection import FrozenProjection
from src.dynatree_cre.jclr.statistics import JointStatsEstimator


def test_u03_small_sample_edges_and_rejection() -> None:
    est = JointStatsEstimator(shrinkage=0.1, eps=1e-5, n1_prior_var=0.05)

    # N=0 and non-finite inputs rejected
    with pytest.raises(ValueError):
        est.fit_class(class_id=0, route_id=0, a=torch.empty(0, 4), b=torch.empty(0, 6))
    with pytest.raises(ValueError):
        est.fit_class(class_id=0, route_id=0, a=torch.tensor([[float("nan"), 1.0]]), b=torch.tensor([[0.0, 1.0]]))
    with pytest.raises(ValueError):
        est.fit_class(class_id=0, route_id=0, a=torch.tensor([[float("inf"), 1.0]]), b=torch.tensor([[0.0, 1.0]]))

    # N=1 fallback yields finite PD moments & coherent Schur complement
    a1 = torch.tensor([[1.0, -2.0, 0.5]])
    b1 = torch.tensor([[0.3, -0.4, 1.2, 0.0]])
    st1 = est.fit_class(class_id=1, route_id=0, a=a1, b=b1)
    assert st1.n_samples == 1
    assert torch.isfinite(st1.la).all() and torch.isfinite(st1.lr).all()
    assert st1.k_aa_eff.shape == (3, 3) and st1.b_reg.shape == (4, 3) and st1.r_eff.shape == (4, 4)
    torch.linalg.cholesky(st1.k_aa_eff.double())
    torch.linalg.cholesky(st1.r_eff.double())

    # N=2 and identical features (zero empirical variance) stay finite and PD
    a_dup = torch.ones(4, 3) * 2.0
    b_dup = torch.ones(4, 5) * -1.5
    st_dup = est.fit_class(class_id=2, route_id=0, a=a_dup, b=b_dup)
    torch.linalg.cholesky(st_dup.k_aa_eff.double())
    torch.linalg.cholesky(st_dup.r_eff.double())

    # N < d (high-dimensional regime e.g. N=10, pq+pz=32) stays PD
    g = torch.Generator().manual_seed(7)
    a_small = torch.randn(10, 16, generator=g)
    b_small = torch.randn(10, 16, generator=g)
    st_small = est.fit_class(class_id=3, route_id=0, a=a_small, b=b_small)
    assert st_small.cond_post >= 1.0
    torch.linalg.cholesky(st_small.k_eff.double())


def test_u04_u05_u06_unequal_dims_streaming_and_psd_coherency() -> None:
    g = torch.Generator().manual_seed(42)
    pq, pz, n = 5, 9, 120
    a = torch.randn(n, pq, generator=g)
    w_true = torch.randn(pq, pz, generator=g) * 0.7
    b = a @ w_true + 0.3 * torch.randn(n, pz, generator=g)

    est = JointStatsEstimator(shrinkage=0.15, eps=1e-5)
    st_batch = est.fit_class(class_id=4, route_id=1, a=a, b=b)
    assert st_batch.mu_a.shape == (pq,)
    assert st_batch.mu_b.shape == (pz,)
    assert st_batch.k_ab_eff.shape == (pq, pz)
    assert st_batch.b_reg.shape == (pz, pq)
    assert st_batch.r_eff.shape == (pz, pz)

    # U05: Streaming chunked Welford matches batch within float32 tolerance, order-invariant
    acc = est.new_streaming_accumulator(pq=pq, pz=pz)
    for chunk_sz in (7, 29, 41, 43):
        pass
    perm = torch.randperm(n, generator=g)
    a_perm, b_perm = a[perm], b[perm]
    idx = 0
    for sz in (13, 27, 1, 39, 40):
        acc.update(a_perm[idx : idx + sz], b_perm[idx : idx + sz])
        idx += sz
    st_stream = est.finalize_streaming(class_id=4, route_id=1, accumulator=acc)
    assert torch.allclose(st_batch.mu_a, st_stream.mu_a, atol=1e-5)
    assert torch.allclose(st_batch.mu_b, st_stream.mu_b, atol=1e-5)
    assert torch.allclose(st_batch.k_eff, st_stream.k_eff, atol=1e-4)

    # U06: Reconstructed marginal K_bb_eff == B K_aa_eff B^T + R_eff & cross-block K_ab_eff == K_aa_eff B^T
    k_bb_recon = st_batch.b_reg @ st_batch.k_aa_eff @ st_batch.b_reg.T + st_batch.r_eff
    assert torch.allclose(st_batch.k_bb_eff, k_bb_recon, atol=1e-5)
    assert torch.allclose(st_batch.k_ab_eff, st_batch.k_aa_eff @ st_batch.b_reg.T, atol=1e-5)


def test_u12_u17_frozen_projection_and_memory_bank_compliance() -> None:
    g = torch.Generator().manual_seed(11)
    q = torch.randn(40, 24, generator=g)
    z = torch.randn(40, 32, generator=g)

    proj = FrozenProjection(dq=24, dz=32, pq=8, pz=10, mode="fixed_t1_pca", seed=2021)
    proj.fit_t1(q, z)
    fp1 = proj.fingerprint
    a1 = proj.transform_q(q[:5])
    b1 = proj.transform_z(z[:5])
    assert a1.shape == (5, 8) and b1.shape == (5, 10)

    # Refit forbidden after freezing on T1
    with pytest.raises(RuntimeError, match="frozen"):
        proj.fit_t1(q, z)

    # Reload preserves fingerprint & outputs identically
    proj_rt = FrozenProjection.from_state_dict(proj.state_dict())
    assert proj_rt.fingerprint == fp1
    assert torch.allclose(a1, proj_rt.transform_q(q[:5]))
    assert torch.allclose(b1, proj_rt.transform_z(z[:5]))

    # Memory bank schema guard, forbidden overwrites, byte accounting, no instance payload
    est = JointStatsEstimator(shrinkage=0.1)
    st = est.fit_class(class_id=0, route_id=0, a=proj.transform_q(q), b=proj.transform_z(z))
    bank = StatisticalMemoryBank(projection_fingerprint=fp1, extraction_policy="assigned_route_frozen")
    bank.insert(st)
    with pytest.raises(ValueError, match="already exist"):
        bank.insert(st)

    # Mismatched projection ID rejected
    bad_proj_bank = StatisticalMemoryBank(projection_fingerprint="wrong_fp", extraction_policy="assigned_route_frozen")
    with pytest.raises(ValueError, match="fingerprint"):
        bad_proj_bank.load_state_dict(bank.state_dict())

    acct = bank.byte_accounting()
    assert acct["allocated_bytes"] > 0
    assert acct["information_bearing_bytes"] > 0
    assert acct["diagonal_info_bytes"] > 0 and acct["diagonal_info_bytes"] < acct["information_bearing_bytes"]
    assert acct["task_pooled_info_bytes"] > 0

    diag = proj.diagnose(q, z)
    assert 0.0 < diag["explained_variance_ratio_q"] <= 1.0
    assert 0.0 < diag["explained_variance_ratio_z"] <= 1.0
    assert diag["reconstruction_mse_q"] >= 0.0 and diag["effective_rank_q"] >= 1.0
    raw_state = bank.state_dict()
    assert "samples" not in raw_state and "features" not in raw_state

    # Asymmetric branch mode: identity on router q (dq), fixed_t1_pca on classifier z (pz)
    asym = FrozenProjection(dq=24, dz=32, pq=24, pz=10, mode="fixed_t1_pca", seed=2021, q_mode="identity", z_mode="fixed_t1_pca")
    asym.fit_t1(q, z)
    assert torch.allclose(asym.uq, torch.eye(24))
    assert asym.transform_q(q[:3]).shape == (3, 24)
    assert asym.transform_z(z[:3]).shape == (3, 10)
    asym_rt = FrozenProjection.from_state_dict(asym.state_dict())
    assert asym_rt.fingerprint == asym.fingerprint and asym_rt.q_mode == "identity" and asym_rt.z_mode == "fixed_t1_pca"
