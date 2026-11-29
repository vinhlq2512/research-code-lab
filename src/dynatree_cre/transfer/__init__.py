"""M8 Transfer-Aware DynaTree-CRE modules (Gradient Affinity, Probing, Tree Assignment, MLP)."""

from src.dynatree_cre.transfer.assignment_policy import (
    DirectTransferAssignmentPolicy,
    RandomAssignmentPolicy,
    SemanticAssignmentPolicy,
    TreeAssignmentPolicy,
    build_assignment_policy,
    decide_single_relation_transfer_assignment,
)
from src.dynatree_cre.transfer.probe import DirectTransferProbe, evaluate_task_transfer_matrix
from src.dynatree_cre.transfer.types import (
    AggregatedTransferPair,
    EpisodeSplit,
    GradientAffinityReport,
    GradientExtractionResult,
    NodeAssignment,
    ProbeClassifierContext,
    TaskAssignmentSummary,
    TransferProbeResult,
)

__all__ = [
    "EpisodeSplit",
    "GradientExtractionResult",
    "GradientAffinityReport",
    "ProbeClassifierContext",
    "TransferProbeResult",
    "AggregatedTransferPair",
    "NodeAssignment",
    "TaskAssignmentSummary",
    "DirectTransferProbe",
    "evaluate_task_transfer_matrix",
    "TreeAssignmentPolicy",
    "SemanticAssignmentPolicy",
    "RandomAssignmentPolicy",
    "DirectTransferAssignmentPolicy",
    "decide_single_relation_transfer_assignment",
    "build_assignment_policy",
]
