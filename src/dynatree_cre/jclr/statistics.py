"""Coherent joint (a, b) shrinkage covariance & Schur-complement statistical estimator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.covariance import LedoitWolf


def _ensure_pd(mat: torch.Tensor, min_floor: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor, float, bool]:
    """Ensure symmetric PD matrix via Cholesky jitter retry or eigendecomposition floor."""
    d = mat.size(0)
    sym = 0.5 * (mat + mat.T)
    eye = torch.eye(d, dtype=sym.dtype, device=sym.device)
    mean_diag = max(float(torch.diagonal(sym).mean().item()), float(min_floor))
    for k in range(6):
        jitter = 0.0 if k == 0 else float(min_floor) * (10.0 ** (k - 1)) * max(1.0, mean_diag)
        cand = sym if k == 0 else sym + jitter * eye
        try:
            chol = torch.linalg.cholesky(cand)
            corr_norm = float(torch.linalg.norm(cand - sym).item())
            return cand, chol, corr_norm, k > 0
        except RuntimeError:
            continue

    evals, evecs = torch.linalg.eigh(sym)
    clamped = evals.clamp(min=float(min_floor))
    cand = (evecs * clamped.unsqueeze(0)) @ evecs.T
    cand = 0.5 * (cand + cand.T)
    chol = torch.linalg.cholesky(cand)
    corr_norm = float(torch.linalg.norm(cand - sym).item())
    return cand, chol, corr_norm, True


class StreamingPairAccumulator:
    """Exact float64 pairwise Chan/Pebay covariance accumulator over chunks."""

    def __init__(self, pq: int, pz: int) -> None:
        self.pq = int(pq)
        self.pz = int(pz)
        self.dim = self.pq + self.pz
        self.n_samples: int = 0
        self.mean = torch.zeros(self.dim, dtype=torch.float64)
        self.m2 = torch.zeros(self.dim, self.dim, dtype=torch.float64)

    def update(self, a: torch.Tensor, b: torch.Tensor) -> None:
        if a.ndim != 2 or b.ndim != 2 or a.size(0) != b.size(0):
            raise ValueError("Expected aligned 2D chunks a [N, pq], b [N, pz].")
        if a.size(1) != self.pq or b.size(1) != self.pz:
            raise ValueError(f"Shape mismatch: expected ({self.pq}, {self.pz}), got ({a.size(1)}, {b.size(1)}).")
        n_b = int(a.size(0))
        if n_b == 0:
            return
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError("Non-finite values in streaming chunk.")
        w_b = torch.cat([a.detach().cpu().double(), b.detach().cpu().double()], dim=-1)
        mean_b = w_b.mean(dim=0)
        cb = w_b - mean_b
        m2_b = cb.T @ cb

        if self.n_samples == 0:
            self.n_samples = n_b
            self.mean = mean_b
            self.m2 = m2_b
            return

        n_a = self.n_samples
        n_tot = n_a + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (float(n_b) / float(n_tot))
        self.m2 = self.m2 + m2_b + torch.outer(delta, delta) * (float(n_a * n_b) / float(n_tot))
        self.n_samples = n_tot

    def finalize_sample_moments(self) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.n_samples <= 0:
            raise ValueError("Cannot finalize empty accumulator (N=0).")
        if self.n_samples == 1:
            s = torch.zeros(self.dim, self.dim, dtype=torch.float64)
        else:
            s = self.m2 / float(self.n_samples - 1)
            s = 0.5 * (s + s.T)
        return self.n_samples, self.mean[: self.pq], self.mean[self.pq :], s


@dataclass(frozen=True)
class JointClassStats:
    """CPU-persisted per-relation statistical summary for conditional or marginal sampling."""

    class_id: int
    route_id: int
    n_samples: int
    pq: int
    pz: int
    mu_a: torch.Tensor
    mu_b: torch.Tensor
    k_aa_eff: torch.Tensor
    k_ab_eff: torch.Tensor
    k_bb_eff: torch.Tensor
    k_eff: torch.Tensor
    b_reg: torch.Tensor
    r_eff: torch.Tensor
    la: torch.Tensor
    lr: torch.Tensor
    l_bb: torch.Tensor
    shrinkage_used: float
    psd_correction_norm: float
    used_psd_fallback: bool
    cond_pre: float
    cond_post: float
    extraction_policy: str = "assigned_route_frozen"
    prompt_version: int = 1

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "class_id": int(self.class_id),
            "route_id": int(self.route_id),
            "n_samples": int(self.n_samples),
            "pq": int(self.pq),
            "pz": int(self.pz),
            "mu_a": self.mu_a.detach().cpu().float(),
            "mu_b": self.mu_b.detach().cpu().float(),
            "k_aa_eff": self.k_aa_eff.detach().cpu().float(),
            "k_ab_eff": self.k_ab_eff.detach().cpu().float(),
            "k_bb_eff": self.k_bb_eff.detach().cpu().float(),
            "k_eff": self.k_eff.detach().cpu().float(),
            "b_reg": self.b_reg.detach().cpu().float(),
            "r_eff": self.r_eff.detach().cpu().float(),
            "la": self.la.detach().cpu().float(),
            "lr": self.lr.detach().cpu().float(),
            "l_bb": self.l_bb.detach().cpu().float(),
            "shrinkage_used": float(self.shrinkage_used),
            "psd_correction_norm": float(self.psd_correction_norm),
            "used_psd_fallback": bool(self.used_psd_fallback),
            "cond_pre": float(self.cond_pre),
            "cond_post": float(self.cond_post),
            "extraction_policy": str(self.extraction_policy),
            "prompt_version": int(self.prompt_version),
        }

    @classmethod
    def from_state_dict(cls, d: dict[str, Any]) -> JointClassStats:
        return cls(
            class_id=int(d["class_id"]),
            route_id=int(d["route_id"]),
            n_samples=int(d["n_samples"]),
            pq=int(d["pq"]),
            pz=int(d["pz"]),
            mu_a=d["mu_a"].detach().cpu().float(),
            mu_b=d["mu_b"].detach().cpu().float(),
            k_aa_eff=d["k_aa_eff"].detach().cpu().float(),
            k_ab_eff=d["k_ab_eff"].detach().cpu().float(),
            k_bb_eff=d["k_bb_eff"].detach().cpu().float(),
            k_eff=d["k_eff"].detach().cpu().float(),
            b_reg=d["b_reg"].detach().cpu().float(),
            r_eff=d["r_eff"].detach().cpu().float(),
            la=d["la"].detach().cpu().float(),
            lr=d["lr"].detach().cpu().float(),
            l_bb=d["l_bb"].detach().cpu().float(),
            shrinkage_used=float(d["shrinkage_used"]),
            psd_correction_norm=float(d["psd_correction_norm"]),
            used_psd_fallback=bool(d["used_psd_fallback"]),
            cond_pre=float(d["cond_pre"]),
            cond_post=float(d["cond_post"]),
            extraction_policy=str(d.get("extraction_policy", "assigned_route_frozen")),
            prompt_version=int(d.get("prompt_version", 1)),
        )


class JointStatsEstimator:
    """Fits coherent regularized joint Gaussian moments & Schur conditionals for (a, b)."""

    def __init__(
        self,
        estimator: str = "joint_shrinkage",
        shrinkage: float = 0.1,
        eps: float = 1e-6,
        n1_prior_var: float = 1e-2,
    ) -> None:
        if estimator not in ("joint_shrinkage", "ledoit_wolf"):
            raise ValueError(f"Unsupported estimator: {estimator}")
        if not (0.0 <= float(shrinkage) <= 1.0):
            raise ValueError("shrinkage must be in [0.0, 1.0].")
        if float(eps) < 0.0 or float(n1_prior_var) <= 0.0:
            raise ValueError("eps must be >= 0 and n1_prior_var > 0.")
        self.estimator = estimator
        self.shrinkage = float(shrinkage)
        self.eps = float(eps)
        self.n1_prior_var = float(n1_prior_var)

    @staticmethod
    def new_streaming_accumulator(pq: int, pz: int) -> StreamingPairAccumulator:
        return StreamingPairAccumulator(pq=pq, pz=pz)

    def _from_sample_moments(
        self,
        *,
        class_id: int,
        route_id: int,
        n_samples: int,
        mu_a: torch.Tensor,
        mu_b: torch.Tensor,
        s_mat: torch.Tensor,
        shrinkage_val: float,
        extraction_policy: str,
        prompt_version: int,
    ) -> JointClassStats:
        pq, pz = int(mu_a.numel()), int(mu_b.numel())
        p = pq + pz
        eye = torch.eye(p, dtype=torch.float64)

        evals_pre = torch.linalg.eigvalsh(s_mat).clamp(min=1e-12)
        cond_pre = float((evals_pre[-1] / evals_pre[0]).item()) if n_samples > 1 else 1.0

        if n_samples == 1:
            tau = self.n1_prior_var
            lam = 1.0
        else:
            tau = max(float(torch.trace(s_mat).item()) / float(p), self.eps)
            lam = shrinkage_val

        k_raw = (1.0 - lam) * s_mat + lam * tau * eye + self.eps * eye
        k_raw = 0.5 * (k_raw + k_raw.T)

        k_pd, _, corr_k, fb_k = _ensure_pd(k_raw, min_floor=max(self.eps, 1e-6))
        k_aa = k_pd[:pq, :pq]
        k_ab = k_pd[:pq, pq:]
        k_bb = k_pd[pq:, pq:]

        k_aa_eff, la, corr_a, fb_a = _ensure_pd(k_aa, min_floor=max(self.eps, 1e-6))
        # Solve Kaa_eff X = Kab => B = X^T in [pz, pq]
        b_reg = torch.linalg.solve(k_aa_eff, k_ab).T
        k_ab_eff = k_aa_eff @ b_reg.T

        r_raw = 0.5 * ((k_bb - b_reg @ k_ab_eff) + (k_bb - b_reg @ k_ab_eff).T)
        r_eff, lr, corr_r, fb_r = _ensure_pd(r_raw, min_floor=max(self.eps, 1e-6))

        # Explicit coherent marginal reconstruction so Kbb_eff = B Kaa_eff B^T + R_eff
        k_bb_eff = b_reg @ k_aa_eff @ b_reg.T + r_eff
        k_bb_eff, l_bb, corr_bb, fb_bb = _ensure_pd(0.5 * (k_bb_eff + k_bb_eff.T), min_floor=max(self.eps, 1e-6))

        k_eff = torch.empty((p, p), dtype=torch.float64)
        k_eff[:pq, :pq] = k_aa_eff
        k_eff[:pq, pq:] = k_ab_eff
        k_eff[pq:, :pq] = k_ab_eff.T
        k_eff[pq:, pq:] = k_bb_eff
        k_eff = 0.5 * (k_eff + k_eff.T)

        evals_post = torch.linalg.eigvalsh(k_eff).clamp(min=1e-12)
        cond_post = float((evals_post[-1] / evals_post[0]).item())
        total_corr = corr_k + corr_a + corr_r + corr_bb
        used_fb = bool(fb_k or fb_a or fb_r or fb_bb)

        return JointClassStats(
            class_id=int(class_id),
            route_id=int(route_id),
            n_samples=int(n_samples),
            pq=pq,
            pz=pz,
            mu_a=mu_a.float(),
            mu_b=mu_b.float(),
            k_aa_eff=k_aa_eff.float(),
            k_ab_eff=k_ab_eff.float(),
            k_bb_eff=k_bb_eff.float(),
            k_eff=k_eff.float(),
            b_reg=b_reg.float(),
            r_eff=r_eff.float(),
            la=la.float(),
            lr=lr.float(),
            l_bb=l_bb.float(),
            shrinkage_used=float(lam),
            psd_correction_norm=float(total_corr),
            used_psd_fallback=used_fb,
            cond_pre=cond_pre,
            cond_post=cond_post,
            extraction_policy=extraction_policy,
            prompt_version=prompt_version,
        )

    def fit_class(
        self,
        class_id: int,
        route_id: int,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        extraction_policy: str = "assigned_route_frozen",
        prompt_version: int = 1,
    ) -> JointClassStats:
        if a.ndim != 2 or b.ndim != 2 or a.size(0) != b.size(0):
            raise ValueError("Expected paired 2D tensors a [N, pq], b [N, pz].")
        n_samples = int(a.size(0))
        if n_samples == 0:
            raise ValueError("Cannot fit joint stats with N=0 samples.")
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError("Non-finite values detected in (a, b).")

        acc = self.new_streaming_accumulator(pq=a.size(1), pz=b.size(1))
        acc.update(a, b)
        n, mu_a, mu_b, s_mat = acc.finalize_sample_moments()

        lam = self.shrinkage
        if self.estimator == "ledoit_wolf" and n > 2:
            w_np = torch.cat([a.detach().cpu().double(), b.detach().cpu().double()], dim=-1).numpy()
            lw = LedoitWolf(assume_centered=False).fit(w_np)
            lam = float(np.clip(lw.shrinkage_, 0.0, 1.0))

        return self._from_sample_moments(
            class_id=class_id,
            route_id=route_id,
            n_samples=n,
            mu_a=mu_a,
            mu_b=mu_b,
            s_mat=s_mat,
            shrinkage_val=lam,
            extraction_policy=extraction_policy,
            prompt_version=prompt_version,
        )

    def finalize_streaming(
        self,
        class_id: int,
        route_id: int,
        accumulator: StreamingPairAccumulator,
        *,
        extraction_policy: str = "assigned_route_frozen",
        prompt_version: int = 1,
    ) -> JointClassStats:
        if self.estimator == "ledoit_wolf":
            raise ValueError("ledoit_wolf requires fit_class on full current-task paired matrix.")
        n, mu_a, mu_b, s_mat = accumulator.finalize_sample_moments()
        return self._from_sample_moments(
            class_id=class_id,
            route_id=route_id,
            n_samples=n,
            mu_a=mu_a,
            mu_b=mu_b,
            s_mat=s_mat,
            shrinkage_val=self.shrinkage,
            extraction_policy=extraction_policy,
            prompt_version=prompt_version,
        )
