"""TDD tests U01, U02, U07, U08: bivariate Gaussian, conditionals, independent & shuffled controls."""

from __future__ import annotations

import pytest
import torch

from src.dynatree_cre.jclr.memory import StatisticalMemoryBank
from src.dynatree_cre.jclr.sampler import ConditionalLatentSampler
from src.dynatree_cre.jclr.statistics import JointStatsEstimator


def _fit_synthetic_pair_bank(rho: float, n_fit: int = 20000) -> tuple[StatisticalMemoryBank, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(123 if rho >= 0 else 456)
    pq, pz = 2, 3
    eps_q = torch.randn(n_fit, pq, generator=g)
    eps_z = torch.randn(n_fit, pz, generator=g)
    # Construct correlated b = rho * A a + sqrt(1 - rho^2) eps_z
    mix = torch.tensor([[1.0, 0.2, -0.3], [0.0, 0.8, 0.5]])  # [2, 3]
    a = eps_q + torch.tensor([1.0, -0.5])
    b = rho * ((a - torch.tensor([1.0, -0.5])) @ mix) + ((1.0 - rho**2) ** 0.5) * eps_z + torch.tensor([-0.2, 0.4, 0.8])

    est = JointStatsEstimator(shrinkage=0.0, eps=1e-6)
    st = est.fit_class(class_id=0, route_id=0, a=a, b=b)
    bank = StatisticalMemoryBank(projection_fingerprint="test_fp", extraction_policy="assigned_route_frozen")
    bank.insert(st)
    return bank, a, b


@pytest.mark.parametrize("rho", [0.85, -0.80])
def test_u01_bivariate_gaussian_moments_and_sign(rho: float) -> None:
    bank, _, _ = _fit_synthetic_pair_bank(rho=rho)
    st = bank.get(0)
    sampler = ConditionalLatentSampler(bank)
    gen = torch.Generator().manual_seed(2021)
    batch = sampler.sample(class_ids=[0], n_per_class=50000, mode="paired_conditional", generator=gen)

    w_draw = torch.cat([batch.a, batch.b], dim=-1).double()
    emp_mean = w_draw.mean(dim=0)
    centered = w_draw - emp_mean
    emp_cov = (centered.T @ centered) / (w_draw.size(0) - 1)
    target_mean = torch.cat([st.mu_a, st.mu_b]).double()
    target_cov = st.k_eff.double()

    assert torch.allclose(emp_mean, target_mean, atol=0.03)
    assert torch.allclose(emp_cov, target_cov, atol=0.04)
    # Negative/positive correlation sign preserved in cross-block (0, 2+0)
    assert float(emp_cov[0, 2]) * rho > 0.0


def test_u02_conditional_moments_exactness() -> None:
    bank, _, _ = _fit_synthetic_pair_bank(rho=0.80)
    st = bank.get(0)
    sampler = ConditionalLatentSampler(bank)
    gen = torch.Generator().manual_seed(99)

    fixed_a = torch.tensor([[2.2, -1.3]]).expand(50000, -1).clone()
    b_cond = sampler.sample_conditional_b(class_id=0, a=fixed_a, generator=gen).double()
    expected_mean = (st.mu_b + (fixed_a[0] - st.mu_a) @ st.b_reg.T).double()
    assert torch.allclose(b_cond.mean(dim=0), expected_mean, atol=0.03)
    diff = b_cond - b_cond.mean(dim=0)
    emp_r = (diff.T @ diff) / (b_cond.size(0) - 1)
    assert torch.allclose(emp_r, st.r_eff.double(), atol=0.04)


def test_u07_u08_independent_and_shuffled_controls_preserve_marginals() -> None:
    bank, _, _ = _fit_synthetic_pair_bank(rho=0.85)
    st = bank.get(0)
    # Add a second class with negative correlation
    bank2, _, _ = _fit_synthetic_pair_bank(rho=-0.75)
    st2 = bank2.get(0)
    from dataclasses import replace
    bank.insert(replace(st2, class_id=1, route_id=1))

    sampler = ConditionalLatentSampler(bank)

    # U07: Independent control has zero cross-covariance & matches effective Kaa_eff, Kbb_eff
    gen_ind = torch.Generator().manual_seed(77)
    ind_batch = sampler.sample(class_ids=[0], n_per_class=50000, mode="independent_marginal", generator=gen_ind)
    ca = ind_batch.a.double() - ind_batch.a.double().mean(dim=0)
    cb = ind_batch.b.double() - ind_batch.b.double().mean(dim=0)
    emp_kab = (ca.T @ cb) / (ca.size(0) - 1)
    emp_kaa = (ca.T @ ca) / (ca.size(0) - 1)
    emp_kbb = (cb.T @ cb) / (cb.size(0) - 1)
    assert torch.allclose(emp_kab, torch.zeros_like(emp_kab), atol=0.03)
    assert torch.allclose(emp_kaa, st.k_aa_eff.double(), atol=0.04)
    assert torch.allclose(emp_kbb, st.k_bb_eff.double(), atol=0.04)

    # U08: Within-class shuffle preserves EXACT draw multiset of (a, b) per class, breaks cross-cov
    gen_p = torch.Generator().manual_seed(555)
    paired_2 = sampler.sample(class_ids=[0, 1], n_per_class=2000, mode="paired_conditional", generator=gen_p)
    gen_s = torch.Generator().manual_seed(555)
    shuf_2 = sampler.sample(
        class_ids=[0, 1],
        n_per_class=2000,
        mode="shuffled_within_class",
        generator=gen_s,
        shuffle_generator=torch.Generator().manual_seed(888),
    )
    assert torch.equal(paired_2.a, shuf_2.a)
    assert torch.equal(paired_2.y, shuf_2.y)
    for cid in (0, 1):
        m = paired_2.y == cid
        # Sorted rows match identically -> exact multiset preservation within class
        p_sorted = torch.sort(paired_2.b[m], dim=0).values
        s_sorted = torch.sort(shuf_2.b[m], dim=0).values
        assert torch.allclose(p_sorted, s_sorted)
        # Pairing destroyed
        ca_s = shuf_2.a[m].double() - shuf_2.a[m].double().mean(dim=0)
        cb_s = shuf_2.b[m].double() - shuf_2.b[m].double().mean(dim=0)
        kab_s = (ca_s.T @ cb_s) / (ca_s.size(0) - 1)
        assert float(kab_s.abs().max()) < 0.1


def test_c7_c9_diagonal_and_task_pooled_controls() -> None:
    from dataclasses import replace

    bank, _, _ = _fit_synthetic_pair_bank(rho=0.75)
    st0 = bank.get(0)
    # Add second class on same route_id=0 for task-pooled check
    bank2, _, _ = _fit_synthetic_pair_bank(rho=-0.50)
    st1 = replace(bank2.get(0), class_id=1, route_id=0)
    bank.insert(st1)
    sampler = ConditionalLatentSampler(bank)

    # C7 diagonal control: cross-cov = 0 and empirical diagonal variances match Kaa/Kbb diagonals
    diag_batch = sampler.sample(class_ids=[0], n_per_class=40000, mode="independent_diag", generator=torch.Generator().manual_seed(11))
    assert torch.allclose(diag_batch.a.double().var(dim=0, unbiased=True), torch.diagonal(st0.k_aa_eff.double()), atol=0.04)
    assert torch.allclose(diag_batch.b.double().var(dim=0, unbiased=True), torch.diagonal(st0.k_bb_eff.double()), atol=0.04)

    # C9 task-pooled independent control: uses pooled covariance across classes in route 0
    pooled_batch = sampler.sample(class_ids=[0, 1], n_per_class=2000, mode="task_pooled_independent", generator=torch.Generator().manual_seed(12))
    assert pooled_batch.a.shape == (4000, st0.pq)
    assert pooled_batch.b.shape == (4000, st0.pz)
