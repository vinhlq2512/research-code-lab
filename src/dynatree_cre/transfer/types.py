"""Shared dataclasses and types for M8 Transfer-Aware DynaTree-CRE."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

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


@dataclass
class ProbeClassifierContext:
    """Controlled multiclass reference context built strictly from fold support samples."""

    target_relation_id: int
    candidate_relation_ids: list[int]  # target + fixed current-task negatives (size >= 2)
    rel_to_slot: dict[int, int]
    support_by_rel: dict[int, list[ProtocolV1Sample]]
    init_leaf_prompt: torch.Tensor  # [L, hidden_size], identical across Condition A/B/C
    init_cluster_prompt: torch.Tensor | None = None  # [L, hidden_size], used only for Condition C singleton control
    leaf_lr: float = 5.0e-3
    scale: float = 20.0
    max_seq_length: int = 128
    seed: int = 2021


@dataclass
class TransferProbeResult:
    """Exact per-fold outcome comparing Condition A (Root+Leaf) vs Condition B (Root+Cluster+Leaf)."""

    source_cluster_id: str
    target_relation_id: int
    fold_id: int
    baseline_loss: float
    inherited_loss: float
    absolute_transfer: float
    relative_transfer: float
    baseline_accuracy: float
    inherited_accuracy: float
    adaptation_steps: int
    runtime_ms: float
    valid: bool
    failure_reason: str = ""
    zero_step_baseline_loss: float | None = None
    zero_step_inherited_loss: float | None = None
    zero_step_absolute_transfer: float | None = None
    singleton_loss: float | None = None
    singleton_accuracy: float | None = None
    singleton_absolute_transfer: float | None = None
    bert_forward_samples: int = 0
    bert_backward_calls: int = 0


@dataclass
class AggregatedTransferPair:
    """Mean and fold variance across local folds for a directed pair (C -> r)."""

    source_cluster_id: str
    target_relation_id: int
    target_relation_name: str
    num_valid_folds: int
    num_total_folds: int
    mean_baseline_loss: float
    mean_inherited_loss: float
    mean_absolute_transfer: float
    std_absolute_transfer: float
    mean_relative_transfer: float
    std_relative_transfer: float
    mean_baseline_accuracy: float
    mean_inherited_accuracy: float
    mean_zero_step_absolute_transfer: float | None
    mean_singleton_absolute_transfer: float | None
    total_runtime_ms: float
    valid: bool
    fold_results: list[TransferProbeResult] = field(default_factory=list)


@dataclass
class NodeAssignment:
    """Single new-relation placement decision produced by a TreeAssignmentPolicy."""

    relation_id: int
    action: str  # "insert_existing_cluster" | "create_cluster" | "create_grouped_cluster"
    target_cluster_id: str | None = None
    group_key: str | None = None
    transfer_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskAssignmentSummary:
    """Complete per-task assignment output, decisions, and transfer metrics."""

    task_id: int
    policy_name: str
    assignments: list[NodeAssignment]
    decisions: list[dict[str, Any]]
    metrics: dict[str, Any] = field(default_factory=dict)
    probe_pairs_raw: list[dict[str, Any]] = field(default_factory=list)
