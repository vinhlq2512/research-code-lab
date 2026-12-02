"""Frozen global projections (T1 PCA or seeded orthonormal) for paired (q, z) compression."""

from __future__ import annotations

import hashlib
from typing import Any

import torch


def _canonicalize_svd_columns(u: torch.Tensor) -> torch.Tensor:
    """Fix column signs deterministically by largest-magnitude coordinate."""
    idx = u.abs().argmax(dim=0, keepdim=True)
    signs = torch.where(torch.gather(u, 0, idx) >= 0.0, 1.0, -1.0)
    return u * signs


def _build_static_matrix(d: int, p: int, mode: str, gen: torch.Generator) -> torch.Tensor | None:
    if mode == "identity":
        if p != d:
            raise ValueError(f"identity projection requires projected dim p={p} == input dim d={d}.")
        return torch.eye(d, dtype=torch.float32)
    if mode == "orthonormal_random":
        g = torch.randn(d, p, generator=gen, dtype=torch.float64)
        q_mat, _ = torch.linalg.qr(g, mode="reduced")
        return q_mat.float()
    return None


class FrozenProjection:
    """Immutable linear projections a = U_q^T (q - m_{q0}), b = U_z^T (z - m_{z0})."""

    VALID_MODES = ("fixed_t1_pca", "orthonormal_random", "identity")

    def __init__(
        self,
        dq: int,
        dz: int,
        pq: int,
        pz: int,
        mode: str = "fixed_t1_pca",
        seed: int = 2021,
        *,
        q_mode: str | None = None,
        z_mode: str | None = None,
    ) -> None:
        qm = mode if q_mode is None else str(q_mode)
        zm = mode if z_mode is None else str(z_mode)
        if mode not in self.VALID_MODES or qm not in self.VALID_MODES or zm not in self.VALID_MODES:
            raise ValueError(f"Unsupported projection mode: mode={mode}, q_mode={qm}, z_mode={zm}")
        if pq <= 0 or pz <= 0 or pq > dq or pz > dz:
            raise ValueError(f"Invalid projection dims pq={pq}/{dq}, pz={pz}/{dz}")

        self.dq = int(dq)
        self.dz = int(dz)
        self.pq = int(pq)
        self.pz = int(pz)
        self.mode = f"{qm}+{zm}" if qm != zm else qm
        self.q_mode = qm
        self.z_mode = zm
        self.seed = int(seed)
        self.frozen: bool = False
        self.mq0 = torch.zeros(self.dq, dtype=torch.float32)
        self.mz0 = torch.zeros(self.dz, dtype=torch.float32)
        self.uq = torch.empty(self.dq, self.pq, dtype=torch.float32)
        self.uz = torch.empty(self.dz, self.pz, dtype=torch.float32)
        self._fingerprint: str = ""

        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        static_uq = _build_static_matrix(self.dq, self.pq, self.q_mode, gen)
        static_uz = _build_static_matrix(self.dz, self.pz, self.z_mode, gen)
        if static_uq is not None:
            self.uq = static_uq
        if static_uz is not None:
            self.uz = static_uz
        if (static_uq is not None) and (static_uz is not None):
            self.frozen = True
            self._fingerprint = self._compute_fingerprint()

    def _compute_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(f"{self.mode}:{self.dq}:{self.dz}:{self.pq}:{self.pz}:{self.seed}".encode("ascii"))
        for t in (self.mq0, self.mz0, self.uq, self.uz):
            h.update(t.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    @property
    def fingerprint(self) -> str:
        if not self.frozen:
            raise RuntimeError("Projection has not been fitted/frozen yet.")
        return self._fingerprint

    @torch.no_grad()
    def fit_t1(self, q: torch.Tensor, z: torch.Tensor) -> None:
        """Fit T1 PCA projection and global offsets strictly once, then freeze permanently."""
        if self.frozen:
            raise RuntimeError("Projection is already frozen and cannot be refitted.")
        if q.ndim != 2 or z.ndim != 2 or q.size(0) != z.size(0):
            raise ValueError("Expected paired 2D tensors q [N, dq] and z [N, dz].")
        if q.size(1) != self.dq or z.size(1) != self.dz or q.size(0) < 2:
            raise ValueError("Invalid feature shapes or insufficient samples (<2) for PCA fit.")
        if not (torch.isfinite(q).all() and torch.isfinite(z).all()):
            raise ValueError("Non-finite features supplied to FrozenProjection.fit_t1.")

        qf = q.detach().cpu().double()
        zf = z.detach().cpu().double()
        if self.q_mode == "fixed_t1_pca":
            mq = qf.mean(dim=0)
            _, _, vq_t = torch.linalg.svd(qf - mq, full_matrices=(qf.size(0) < self.pq))
            self.mq0 = mq.float()
            self.uq = _canonicalize_svd_columns(vq_t[: self.pq].T).float()
        if self.z_mode == "fixed_t1_pca":
            mz = zf.mean(dim=0)
            _, _, vz_t = torch.linalg.svd(zf - mz, full_matrices=(zf.size(0) < self.pz))
            self.mz0 = mz.float()
            self.uz = _canonicalize_svd_columns(vz_t[: self.pz].T).float()
        self.frozen = True
        self._fingerprint = self._compute_fingerprint()

    def transform_q(self, q: torch.Tensor) -> torch.Tensor:
        if not self.frozen:
            raise RuntimeError("Projection must be frozen before transform_q.")
        mq = self.mq0.to(device=q.device, dtype=q.dtype)
        uq = self.uq.to(device=q.device, dtype=q.dtype)
        return (q - mq) @ uq

    def transform_z(self, z: torch.Tensor) -> torch.Tensor:
        if not self.frozen:
            raise RuntimeError("Projection must be frozen before transform_z.")
        mz = self.mz0.to(device=z.device, dtype=z.dtype)
        uz = self.uz.to(device=z.device, dtype=z.dtype)
        return (z - mz) @ uz

    @torch.no_grad()
    def diagnose(self, q: torch.Tensor, z: torch.Tensor) -> dict[str, float]:
        """Measure projection variance retention, reconstruction MSE, and effective rank."""
        if not self.frozen:
            raise RuntimeError("Projection must be frozen before diagnose.")
        qf = q.detach().cpu().double() - self.mq0.double()
        zf = z.detach().cpu().double() - self.mz0.double()
        uq = self.uq.double()
        uz = self.uz.double()
        a = qf @ uq
        b = zf @ uz
        q_hat = a @ uq.T
        z_hat = b @ uz.T

        def _metrics(orig: torch.Tensor, rec: torch.Tensor, proj: torch.Tensor) -> tuple[float, float, float]:
            tot_var = float((orig ** 2).sum().item())
            rec_var = float((rec ** 2).sum().item())
            evr = float(min(1.0, rec_var / max(tot_var, 1e-12)))
            mse = float(((orig - rec) ** 2).mean().item())
            if proj.size(0) >= 2:
                sv = torch.linalg.svdvals(proj - proj.mean(dim=0))
                p = (sv ** 2) / (sv ** 2).sum().clamp_min(1e-12)
                p = p[p > 1e-12]
                erank = float(torch.exp(-(p * p.log()).sum()).item())
            else:
                erank = 1.0
            return evr, mse, erank

        evr_q, mse_q, rank_q = _metrics(qf, q_hat, a)
        evr_z, mse_z, rank_z = _metrics(zf, z_hat, b)
        return {
            "explained_variance_ratio_q": evr_q,
            "explained_variance_ratio_z": evr_z,
            "reconstruction_mse_q": mse_q,
            "reconstruction_mse_z": mse_z,
            "effective_rank_q": rank_q,
            "effective_rank_z": rank_z,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "dq": self.dq,
            "dz": self.dz,
            "pq": self.pq,
            "pz": self.pz,
            "mode": self.mode,
            "q_mode": self.q_mode,
            "z_mode": self.z_mode,
            "seed": self.seed,
            "frozen": self.frozen,
            "mq0": self.mq0.clone(),
            "mz0": self.mz0.clone(),
            "uq": self.uq.clone(),
            "uz": self.uz.clone(),
            "fingerprint": self._fingerprint,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> FrozenProjection:
        obj = cls.__new__(cls)
        obj.dq = int(state["dq"])
        obj.dz = int(state["dz"])
        obj.pq = int(state["pq"])
        obj.pz = int(state["pz"])
        obj.mode = str(state["mode"])
        obj.q_mode = str(state.get("q_mode", obj.mode))
        obj.z_mode = str(state.get("z_mode", obj.mode))
        obj.seed = int(state["seed"])
        obj.frozen = bool(state["frozen"])
        obj.mq0 = state["mq0"].detach().cpu().float().clone()
        obj.mz0 = state["mz0"].detach().cpu().float().clone()
        obj.uq = state["uq"].detach().cpu().float().clone()
        obj.uz = state["uz"].detach().cpu().float().clone()
        obj._fingerprint = str(state["fingerprint"])
        if obj.frozen and obj._compute_fingerprint() != obj._fingerprint:
            raise ValueError("FrozenProjection fingerprint integrity check failed on reload.")
        return obj
