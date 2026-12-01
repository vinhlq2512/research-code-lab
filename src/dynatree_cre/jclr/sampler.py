"""Conditional, independent-marginal, and within-class-shuffled latent samplers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from src.dynatree_cre.jclr.memory import StatisticalMemoryBank


@dataclass
class LatentReplayBatch:
    a: torch.Tensor
    b: torch.Tensor
    y: torch.Tensor
    routes: torch.Tensor


class ConditionalLatentSampler:
    """Samples (a, b, y, route) on CPU from saved per-class statistical summaries."""

    MODES = ("paired_conditional", "independent_marginal", "shuffled_within_class")

    def __init__(self, bank: StatisticalMemoryBank) -> None:
        self.bank = bank

    @torch.no_grad()
    def sample_conditional_b(
        self,
        class_id: int,
        a: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw b | a ~ N(mu_b + B(a - mu_a), R_eff) for given [B, pq] query codes."""
        st = self.bank.get(class_id)
        eps_b = torch.randn((a.size(0), st.pz), generator=generator, dtype=torch.float32)
        centered_a = a.detach().cpu().float() - st.mu_a.unsqueeze(0)
        return st.mu_b.unsqueeze(0) + centered_a @ st.b_reg.T + eps_b @ st.lr.T

    @torch.no_grad()
    def sample(
        self,
        class_ids: Sequence[int],
        n_per_class: int,
        mode: str = "paired_conditional",
        generator: torch.Generator | None = None,
        shuffle_generator: torch.Generator | None = None,
    ) -> LatentReplayBatch:
        if mode not in self.MODES:
            raise ValueError(f"Unsupported sampler mode '{mode}'; choose from {self.MODES}.")
        if n_per_class <= 0 or not class_ids:
            raise ValueError("class_ids must be non-empty and n_per_class > 0.")

        a_parts: list[torch.Tensor] = []
        b_parts: list[torch.Tensor] = []
        y_parts: list[torch.Tensor] = []
        r_parts: list[torch.Tensor] = []

        for raw_cid in class_ids:
            cid = int(raw_cid)
            st = self.bank.get(cid)
            eps_a = torch.randn((n_per_class, st.pq), generator=generator, dtype=torch.float32)
            eps_b = torch.randn((n_per_class, st.pz), generator=generator, dtype=torch.float32)

            a_c = st.mu_a.unsqueeze(0) + eps_a @ st.la.T
            if mode == "independent_marginal":
                b_c = st.mu_b.unsqueeze(0) + eps_b @ st.l_bb.T
            else:
                b_c = st.mu_b.unsqueeze(0) + (a_c - st.mu_a.unsqueeze(0)) @ st.b_reg.T + eps_b @ st.lr.T
                if mode == "shuffled_within_class":
                    perm = torch.randperm(n_per_class, generator=shuffle_generator)
                    b_c = b_c[perm]

            a_parts.append(a_c)
            b_parts.append(b_c)
            y_parts.append(torch.full((n_per_class,), cid, dtype=torch.long))
            r_parts.append(torch.full((n_per_class,), int(st.route_id), dtype=torch.long))

        return LatentReplayBatch(
            a=torch.cat(a_parts, dim=0),
            b=torch.cat(b_parts, dim=0),
            y=torch.cat(y_parts, dim=0),
            routes=torch.cat(r_parts, dim=0),
        )
