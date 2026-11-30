"""Configuration dataclasses and research-invariant validation for DynaTree-CRE."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class MethodConfig:
    name: str = "dynatree_cre"
    variant: str = "DT-C4"


@dataclass
class PrototypeConfig:
    encoder: str = "bert-base-uncased"
    freeze_encoder: bool = True
    representation_strategy: str = "entity_pair"  # entity_pair | cls | mean_pool
    normalization: str = "l2"
    aggregation: str = "mean"  # mean | after_mean | weighted_support
    support_weight_tau: float = 4.0
    similarity_space: str = "t1_centered_cosine"  # t1_centered_cosine | incremental_centered_cosine | raw_cosine
    retrieval_similarity_space: str | None = None  # None -> defaults to similarity_space; or raw_cosine | t1_centered_cosine | incremental_centered_cosine
    use_relation_description: bool = False
    description_weight: float = 0.25
    use_analytic_retrieval: bool = False
    analytic_projection_mode: str = "random_relu"  # identity | random_relu
    analytic_projection_dim: int = 4096
    analytic_projection_seed: int = 2021
    analytic_ridge_lambda: float = 10.0
    use_query_adapter: bool = False
    query_adapter_mode: str = "t1_frozen"  # t1_frozen | continual_anchor_preserved
    query_adapter_hidden_dim: int = 256
    query_adapter_residual_scale: float = 0.5
    query_adapter_epochs: int = 20
    query_adapter_lr: float = 1.0e-3
    query_adapter_temperature: float = 0.1
    query_adapter_drift_weight: float = 5.0
    max_seq_length: int = 128


@dataclass
class TreeConfig:
    max_depth: int = 2
    initial_clustering: str = "agglomerative"
    linkage: str = "average"
    distance_metric: str = "cosine"
    threshold_mode: str = "t1_quantile"  # t1_quantile | fixed
    t1_quantile: float = 0.70
    insertion_threshold: float = 0.75
    update_policy: str = "insert_or_create"
    cluster_weighting: str = "equal_relation"  # equal_relation | sample_count
    allow_split: bool = False
    allow_merge: bool = False
    allow_reparenting: bool = False


@dataclass
class PromptConfig:
    length: int = 8  # Matches P0-P4 token budget (L=10 configurable)
    composition: str = "residual_addition"
    init_strategy: str = "normal"  # normal | embedding_stats | zero_leaf | semantic_desc | random_norm_matched
    semantic_init_eta: float = 0.01
    use_root_prompt: bool = True
    use_cluster_prompts: bool = True
    cluster_prompt_weight: float = 1.0
    cluster_parent_mode: str = "hard"  # hard | top_k_uniform | top_k_semantic
    cluster_parent_top_k: int = 1
    cluster_parent_temperature: float = 0.2
    freeze_old_parent_mixtures: bool = True
    leaf_prompt_dropout: float = 0.0
    freeze_old_root: bool = True
    freeze_old_clusters: bool = True
    freeze_old_leaves: bool = True


@dataclass
class RoutingConfig:
    strategy: str = "hierarchical_soft"  # none | flat_hard | flat_soft_topk | dense_soft | hierarchical_soft | size_corrected_hierarchical | hybrid_tree_routing | oracle_route
    train_mode: str = "inference_consistent"  # inference_consistent | dense_soft | warmup_target_assist
    warmup_epochs: int = 0
    top_k: int = 3
    cluster_temperature: float = 0.2
    relation_temperature: float = 0.2
    cluster_size_eta: float = 0.0
    hybrid_cluster_gamma: float = 0.0
    inference_mode: str = "soft_mix"  # soft_mix | candidate_rerank
    rerank_fusion_mode: str = "fusion"  # retrieval_only | prompted_only | fusion
    rerank_fusion_lambda: float = 0.5
    rerank_score_norm: str = "zscore"  # zscore | minmax | none
    rerank_forward_chunk_size: int = 128
    rerank_train_cand_k: int = 4
    use_task_id: bool = False
    use_gold_relation: bool = False


@dataclass
class ClassifierConfig:
    type: str = "expandable_cosine"
    scale: float = 20.0
    init_from_prompted_prototype: bool = True
    freeze_old_weights: bool = True
    also_evaluate_ncm: bool = True
    ncm_aggregation: str = "inherit"  # inherit | mean | after_mean | weighted_support
    ncm_shrinkage_alpha: float = 0.0
    ncm_shrinkage_target: str = "cluster"  # cluster | learned_weight


@dataclass
class MemoryConfig:
    exemplar_budget: int = 0
    feature_replay: bool = False
    generative_replay: bool = False
    retain_instance_embeddings: bool = False


@dataclass
class LossConfig:
    classification: bool = True
    contrastive: bool = False
    routing_distillation: bool = False
    structure_preservation: bool = False
    parameter_regularization: bool = False
    candidate_margin_weight: float = 0.0
    candidate_margin: float = 0.10
    candidate_margin_strategy: str = "hardest_1"  # hardest_1 | top_2 | same_cluster | old | mixed | focal
    candidate_margin_focal_gamma: float = 2.0
    leaf_l2_lambda: float = 0.0
    leaf_decorr_lambda: float = 0.0
    leaf_decorr_target: str = "parent"  # cluster | root | parent


@dataclass
class TrainingConfig:
    epochs_per_task: int = 15
    batch_size: int = 16
    eval_batch_size: int = 64
    learning_rate: float = 5.0e-3
    classifier_lr: float = 5.0e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    gradient_clip_norm: float = 1.0
    device: str = "auto"


@dataclass
class ExperimentConfig:
    experiment_id: str = "DT-C4"
    dataset: str = "fewrel"
    track: str = "A"
    task_distribution: str = "standard_random"  # standard_random | semantic_homogeneous | cross_task_dispersed
    base_dir: str = "data/protocol_v1/fewrel"
    split_subdir: str = "CFRLdata_10_100_10_5"
    task_order_strategy: str = "conpl_seed_shuffle"
    train_shot: int = 5
    test_shot: int = 100
    seed: int = 2021
    output_dir: str = "runs/dynatree_cre/dt_c4/fewrel_5shot/seed_2021"


@dataclass
class TransferConfig:
    enabled: bool = False
    gradient_diagnostic_enabled: bool = False
    probe_reference_mode: str = "init_snapshot"  # init_snapshot | warmup_snapshot
    probe_warmup_epochs: int = 3
    probe_warmup_lr: float = 5.0e-3
    lookahead_eta: float = 0.05
    lookahead_step_mode: str = "raw"  # raw | normalized
    gradient_support_shots: int = 3
    gradient_query_shots: int = 2
    zero_grad_threshold: float = 1.0e-10
    classifier_scale: float = 20.0
    # M8.2 Direct cluster transfer probe
    probe_support_shots: int = 3
    probe_query_shots: int = 2
    probe_num_folds: int = 3
    probe_adaptation_steps: int = 3
    probe_optimizer: str = "adamw"  # adamw | sgd
    probe_lr: float = 5.0e-3
    probe_weight_decay: float = 0.0
    probe_target: str = "absolute_loss_improvement"  # absolute_loss_improvement | relative_loss_improvement
    probe_classifier_protocol: str = "shared_probe"  # shared_probe | candidate_ncm
    probe_include_zero_step: bool = True
    probe_include_singleton_control: bool = True
    # Future M8.3-M8.5 defaults
    assignment_policy: str = "semantic"  # semantic | random | direct_transfer | mlp_transfer
    insertion_minimum_transfer: float = 0.0
    use_margin_gate: bool = False
    margin_gate_delta: float = 0.0
    neutral_band_delta: float = 0.01
    rejected_fallback_policy: str = "singleton"  # singleton | semantic_group
    random_create_prob: float = 0.20
    random_t1_num_clusters: int = 4
    retain_historical_pairs: bool = False


@dataclass
class DynaTreeConfig:
    method: MethodConfig = field(default_factory=MethodConfig)
    prototype: PrototypeConfig = field(default_factory=PrototypeConfig)
    tree: TreeConfig = field(default_factory=TreeConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    transfer: TransferConfig = field(default_factory=TransferConfig)

    def validate(self) -> None:
        """Enforce strict DynaTree-CRE scientific and MVP invariants."""
        if not self.prototype.freeze_encoder:
            raise ValueError("DynaTree-CRE requires prototype.freeze_encoder=True.")
        if self.prototype.representation_strategy not in ("entity_pair", "cls", "mean_pool"):
            raise ValueError(f"Unsupported representation_strategy: {self.prototype.representation_strategy}")
        if self.prototype.aggregation not in ("mean", "after_mean", "weighted_support"):
            raise ValueError(f"Unsupported prototype.aggregation: {self.prototype.aggregation}")
        if not (math.isfinite(float(self.prototype.support_weight_tau)) and float(self.prototype.support_weight_tau) >= 0.0):
            raise ValueError("prototype.support_weight_tau must be finite and >= 0.0.")
        if self.classifier.ncm_aggregation not in ("inherit", "mean", "after_mean", "weighted_support"):
            raise ValueError(f"Unsupported classifier.ncm_aggregation: {self.classifier.ncm_aggregation}")
        if not (math.isfinite(float(self.classifier.ncm_shrinkage_alpha)) and 0.0 <= float(self.classifier.ncm_shrinkage_alpha) < 1.0):
            raise ValueError("classifier.ncm_shrinkage_alpha must be finite and in [0.0, 1.0).")
        if self.classifier.ncm_shrinkage_target not in ("cluster", "learned_weight"):
            raise ValueError(f"Unsupported classifier.ncm_shrinkage_target: {self.classifier.ncm_shrinkage_target}")
        if self.prototype.similarity_space not in (
            "t1_centered_cosine",
            "incremental_centered_cosine",
            "raw_cosine",
        ):
            raise ValueError(f"Unsupported similarity_space: {self.prototype.similarity_space}")
        if self.prototype.retrieval_similarity_space is not None and self.prototype.retrieval_similarity_space not in (
            "t1_centered_cosine",
            "incremental_centered_cosine",
            "raw_cosine",
        ):
            raise ValueError(
                f"Unsupported retrieval_similarity_space: {self.prototype.retrieval_similarity_space}"
            )

        if self.prototype.analytic_projection_mode not in ("identity", "random_relu"):
            raise ValueError(
                f"Unsupported analytic_projection_mode: {self.prototype.analytic_projection_mode}"
            )
        if self.prototype.query_adapter_mode not in ("t1_frozen", "continual_anchor_preserved"):
            raise ValueError(
                f"Unsupported query_adapter_mode: {self.prototype.query_adapter_mode}"
            )
        if not (0.0 <= float(self.prototype.description_weight) < 1.0):
            raise ValueError("prototype.description_weight must be in [0.0, 1.0).")

        if self.tree.distance_metric == "cosine" and self.tree.linkage == "ward":
            raise ValueError("Ward linkage is mathematically invalid with cosine distance.")
        if self.tree.max_depth != 2:
            raise ValueError(f"MVP requires tree.max_depth == 2, got {self.tree.max_depth}.")
        if self.tree.allow_split or self.tree.allow_merge or self.tree.allow_reparenting:
            raise ValueError("Split/merge/reparenting are out of MVP scope (M7 only).")
        if self.tree.cluster_weighting not in ("equal_relation", "sample_count"):
            raise ValueError(f"Unsupported cluster_weighting: {self.tree.cluster_weighting}")

        if self.prompt.init_strategy not in (
            "normal",
            "embedding_stats",
            "zero_leaf",
            "semantic_desc",
            "random_norm_matched",
        ):
            raise ValueError(f"Unsupported prompt.init_strategy: {self.prompt.init_strategy}")
        if not (math.isfinite(float(self.prompt.semantic_init_eta)) and float(self.prompt.semantic_init_eta) > 0.0):
            raise ValueError("prompt.semantic_init_eta must be finite and > 0.0.")
        if not (math.isfinite(float(self.prompt.cluster_prompt_weight)) and float(self.prompt.cluster_prompt_weight) >= 0.0):
            raise ValueError("prompt.cluster_prompt_weight must be finite and >= 0.0.")
        if self.prompt.cluster_parent_mode not in ("hard", "top_k_uniform", "top_k_semantic"):
            raise ValueError(f"Unsupported prompt.cluster_parent_mode: {self.prompt.cluster_parent_mode}")
        if int(self.prompt.cluster_parent_top_k) < 1:
            raise ValueError("prompt.cluster_parent_top_k must be >= 1.")
        if not (
            math.isfinite(float(self.prompt.cluster_parent_temperature))
            and float(self.prompt.cluster_parent_temperature) > 0.0
        ):
            raise ValueError("prompt.cluster_parent_temperature must be finite and > 0.0.")
        if not (math.isfinite(float(self.prompt.leaf_prompt_dropout)) and 0.0 <= float(self.prompt.leaf_prompt_dropout) < 1.0):
            raise ValueError("prompt.leaf_prompt_dropout must be finite and in [0.0, 1.0).")

        if not (math.isfinite(float(self.loss.candidate_margin_weight)) and float(self.loss.candidate_margin_weight) >= 0.0):
            raise ValueError("loss.candidate_margin_weight must be finite and >= 0.0.")
        if not (math.isfinite(float(self.loss.candidate_margin)) and float(self.loss.candidate_margin) >= 0.0):
            raise ValueError("loss.candidate_margin must be finite and >= 0.0.")
        if self.loss.candidate_margin_strategy not in (
            "hardest_1",
            "top_2",
            "same_cluster",
            "old",
            "mixed",
            "focal",
        ):
            raise ValueError(f"Unsupported loss.candidate_margin_strategy: {self.loss.candidate_margin_strategy}")
        if not (
            math.isfinite(float(self.loss.candidate_margin_focal_gamma))
            and float(self.loss.candidate_margin_focal_gamma) >= 0.0
        ):
            raise ValueError("loss.candidate_margin_focal_gamma must be finite and >= 0.0.")
        if not (math.isfinite(float(self.loss.leaf_l2_lambda)) and float(self.loss.leaf_l2_lambda) >= 0.0):
            raise ValueError("loss.leaf_l2_lambda must be finite and >= 0.0.")
        if not (math.isfinite(float(self.loss.leaf_decorr_lambda)) and float(self.loss.leaf_decorr_lambda) >= 0.0):
            raise ValueError("loss.leaf_decorr_lambda must be finite and >= 0.0.")
        if self.loss.leaf_decorr_target not in ("cluster", "root", "parent"):
            raise ValueError(f"Unsupported loss.leaf_decorr_target: {self.loss.leaf_decorr_target}")

        if self.memory.exemplar_budget != 0:
            raise ValueError("Strict rehearsal-free MVP requires memory.exemplar_budget == 0.")
        if self.memory.feature_replay or self.memory.generative_replay or self.memory.retain_instance_embeddings:
            raise ValueError("Feature replay, generative replay, and instance caching are forbidden.")

        if self.routing.use_task_id and self.method.variant != "ORACLE_DIAGNOSTIC":
            raise ValueError("Task ID at inference is forbidden outside ORACLE_DIAGNOSTIC.")
        if self.routing.use_gold_relation and self.method.variant != "ORACLE_DIAGNOSTIC":
            raise ValueError("Gold relation routing at inference is forbidden outside ORACLE_DIAGNOSTIC.")
        if self.routing.strategy not in (
            "none",
            "flat_hard",
            "flat_soft_topk",
            "dense_soft",
            "hierarchical_soft",
            "size_corrected_hierarchical",
            "hybrid_tree_routing",
            "analytic_retrieval",
            "hybrid_analytic_tree",
            "oracle_route",
        ):
            raise ValueError(f"Unsupported routing.strategy: {self.routing.strategy}")
        if self.routing.train_mode not in ("inference_consistent", "dense_soft", "warmup_target_assist"):
            raise ValueError(f"Unsupported routing.train_mode: {self.routing.train_mode}")
        if self.routing.top_k < 1:
            raise ValueError("routing.top_k must be >= 1.")
        if self.routing.inference_mode not in ("soft_mix", "candidate_rerank"):
            raise ValueError(f"Unsupported routing.inference_mode: {self.routing.inference_mode}")
        if self.routing.rerank_fusion_mode not in ("retrieval_only", "prompted_only", "fusion"):
            raise ValueError(f"Unsupported routing.rerank_fusion_mode: {self.routing.rerank_fusion_mode}")
        if not (0.0 <= float(self.routing.rerank_fusion_lambda) <= 1.0):
            raise ValueError("routing.rerank_fusion_lambda must be in [0.0, 1.0].")
        if self.routing.rerank_score_norm not in ("zscore", "minmax", "none"):
            raise ValueError(f"Unsupported routing.rerank_score_norm: {self.routing.rerank_score_norm}")

        if self.transfer.probe_reference_mode not in ("init_snapshot", "warmup_snapshot"):
            raise ValueError(
                f"Unsupported transfer.probe_reference_mode: {self.transfer.probe_reference_mode}"
            )
        if self.transfer.lookahead_step_mode not in ("raw", "normalized"):
            raise ValueError(
                f"Unsupported transfer.lookahead_step_mode: {self.transfer.lookahead_step_mode}"
            )
        if self.transfer.assignment_policy not in (
            "semantic",
            "random",
            "direct_transfer",
            "mlp_transfer",
        ):
            raise ValueError(
                f"Unsupported transfer.assignment_policy: {self.transfer.assignment_policy}"
            )
        if self.transfer.retain_historical_pairs:
            raise ValueError(
                "Main TA-DynaTree-CRE forbids retaining historical transfer pairs (rehearsal-free invariant)."
            )
        if self.transfer.gradient_support_shots < 1 or self.transfer.gradient_query_shots < 1:
            raise ValueError("transfer gradient support/query shots must be >= 1.")
        if float(self.transfer.zero_grad_threshold) <= 0.0:
            raise ValueError("transfer.zero_grad_threshold must be > 0.")
        if self.transfer.probe_support_shots < 1 or self.transfer.probe_query_shots < 1 or self.transfer.probe_num_folds < 1:
            raise ValueError("transfer probe shots and num_folds must be >= 1.")
        if self.transfer.probe_adaptation_steps < 0:
            raise ValueError("transfer.probe_adaptation_steps must be >= 0.")
        if self.transfer.probe_optimizer not in ("adamw", "sgd"):
            raise ValueError(f"Unsupported transfer.probe_optimizer: {self.transfer.probe_optimizer}")
        if self.transfer.probe_target not in ("absolute_loss_improvement", "relative_loss_improvement"):
            raise ValueError(f"Unsupported transfer.probe_target: {self.transfer.probe_target}")
        if self.transfer.probe_classifier_protocol not in ("shared_probe", "candidate_ncm"):
            raise ValueError(
                f"Unsupported transfer.probe_classifier_protocol: {self.transfer.probe_classifier_protocol}"
            )
        if self.transfer.rejected_fallback_policy not in ("singleton", "semantic_group"):
            raise ValueError(
                f"Unsupported transfer.rejected_fallback_policy: {self.transfer.rejected_fallback_policy}"
            )
        if not (0.0 <= float(self.transfer.random_create_prob) <= 1.0):
            raise ValueError("transfer.random_create_prob must be in [0.0, 1.0].")
        if int(self.transfer.random_t1_num_clusters) < 1:
            raise ValueError("transfer.random_t1_num_clusters must be >= 1.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DynaTreeConfig:
        cfg = cls(
            method=MethodConfig(**raw.get("method", {})),
            prototype=PrototypeConfig(**raw.get("prototype", {})),
            tree=TreeConfig(**raw.get("tree", {})),
            prompt=PromptConfig(**raw.get("prompt", {})),
            routing=RoutingConfig(**raw.get("routing", {})),
            classifier=ClassifierConfig(**raw.get("classifier", {})),
            memory=MemoryConfig(**raw.get("memory", {})),
            loss=LossConfig(**raw.get("loss", {})),
            training=TrainingConfig(**raw.get("training", {})),
            experiment=ExperimentConfig(**raw.get("experiment", {})),
            transfer=TransferConfig(**raw.get("transfer", {})),
        )
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> DynaTreeConfig:
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    def save_yaml(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)
