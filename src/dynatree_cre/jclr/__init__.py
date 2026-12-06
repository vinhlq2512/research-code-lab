"""JCLR-CRE package exports."""

from src.dynatree_cre.jclr.data_track_b import (
    EVAL_PROTOCOLS,
    TACRED_TEST_PROTOCOLS,
    GuardedTrackBStream,
    TrackBSample,
    build_seed_manifest,
    build_synthetic_track_b_stream,
    derive_seed,
    load_track_b_stream,
)
from src.dynatree_cre.jclr.losses import LossOutput, RoutingClassifierAlignmentLoss, build_route_incidence_matrix
from src.dynatree_cre.jclr.memory import StatisticalMemoryBank
from src.dynatree_cre.jclr.metrics import JCLRMetricsTracker, compute_classification_calibration
from src.dynatree_cre.jclr.model import JCLRConfig, JCLRModel, RepresentationExtractor
from src.dynatree_cre.jclr.projection import FrozenProjection
from src.dynatree_cre.jclr.sampler import ConditionalLatentSampler, LatentReplayBatch
from src.dynatree_cre.jclr.statistics import JointClassStats, JointStatsEstimator, StreamingPairAccumulator
from src.dynatree_cre.jclr.trainer import JCLRTrainer

__all__ = [
    "ConditionalLatentSampler",
    "EVAL_PROTOCOLS",
    "FrozenProjection",
    "GuardedTrackBStream",
    "JCLRConfig",
    "JCLRMetricsTracker",
    "JCLRModel",
    "JCLRTrainer",
    "JointClassStats",
    "JointStatsEstimator",
    "LatentReplayBatch",
    "LossOutput",
    "RepresentationExtractor",
    "RoutingClassifierAlignmentLoss",
    "StatisticalMemoryBank",
    "StreamingPairAccumulator",
    "TACRED_TEST_PROTOCOLS",
    "TrackBSample",
    "build_route_incidence_matrix",
    "build_seed_manifest",
    "build_synthetic_track_b_stream",
    "compute_classification_calibration",
    "derive_seed",
    "load_track_b_stream",
]
