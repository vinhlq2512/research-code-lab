"""JCLR-CRE package exports."""

from src.dynatree_cre.jclr.data_track_b import GuardedTrackBStream, TrackBSample, build_synthetic_track_b_stream, load_track_b_stream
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
    "TrackBSample",
    "build_route_incidence_matrix",
    "build_synthetic_track_b_stream",
    "compute_classification_calibration",
    "load_track_b_stream",
]
