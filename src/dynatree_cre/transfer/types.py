"""Shared dataclasses and types for M8 Transfer-Aware DynaTree-CRE."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.data.protocol_v1_loader import ProtocolV1Sample


@dataclass
class EpisodeSplit:
    """Disjoint deterministic support/query split from current-task training samples."""

    task_id: int
    fold_id: int
    relation_ids: list[int]
    support_by_rel: dict[int, list[ProtocolV1Sample]]
    query_by_rel: dict[int, list[ProtocolV1Sample]]

    def support_all(self) -> list[ProtocolV1Sample]:
        items: list[ProtocolV1Sample] = []
        for rel_id in self.relation_ids:
            items.extend(self.support_by_rel[rel_id])
        return items

    def query_all(self) -> list[ProtocolV1Sample]:
        items: list[ProtocolV1Sample] = []
        for rel_id in self.relation_ids:
            items.extend(self.query_by_rel[rel_id])
        return items


@dataclass
class GradientExtractionResult:
    """Per-relation gradients on temporary P^probe plus validity and norm metadata."""

    relation_ids: list[int]
    relation_names: list[str]
    gradients: dict[int, np.ndarray]  # relation_id -> flat float32 gradient vector
    gradient_tensors: dict[int, Any]  # relation_id -> torch.Tensor [L, d] on CPU
    grad_norms: dict[int, float]
    valid_flags: dict[int, bool]
    invalid_reasons: dict[int, str]
    support_losses: dict[int, float]
    probe_reference_mode: str
    probe_shape: tuple[int, int]


@dataclass
class GradientAffinityReport:
    """Complete M8.1 symmetric alignment, directional lookahead, and semantic correlation report."""

    task_id: int
    relation_ids: list[int]
    relation_names: list[str]
    raw_cosine_matrix: np.ndarray
    centered_cosine_matrix: np.ndarray
    gradient_cosine_matrix: np.ndarray
    directional_transfer_matrix: np.ndarray
    asymmetry_matrix: np.ndarray
    grad_norms: dict[int, float]
    valid_flags: dict[int, bool]
    invalid_reasons: dict[int, str]
    correlation_metrics: dict[str, Any] = field(default_factory=dict)
    conflict_pairs: dict[str, Any] = field(default_factory=dict)
    probe_reference_mode: str = "init_snapshot"
    lookahead_step_mode: str = "raw"
    lookahead_eta: float = 0.05
