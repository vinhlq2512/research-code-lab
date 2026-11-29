"""M8.3 Tree Assignment Policies (Semantic, Random, and Direct Transfer)."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from src.data.protocol_v1_loader import ProtocolV1Task
from src.dynatree_cre.config import DynaTreeConfig
from src.dynatree_cre.prototype_bank import RelationPrototype
from src.dynatree_cre.transfer.probe import evaluate_task_transfer_matrix
from src.dynatree_cre.transfer.types import NodeAssignment, TaskAssignmentSummary


def decide_single_relation_transfer_assignment(
    relation_id: int,
    candidate_scores: list[tuple[str, float, bool]],
    minimum_transfer: float = 0.0,
    use_margin_gate: bool = False,
    margin_gate_delta: float = 0.0,
) -> NodeAssignment:
    """Apply M8.3 Part 10.3 insertion rule for one relation.

    - Never picks a cluster when all valid candidates are <= minimum_transfer (anti-Z-score rule).
    - Deterministic tie-break by smallest cluster_id string.
    - Margin gate is optional heuristic only (off by default).
    """
    valid_cands = [
        (str(cid), float(score))
        for cid, score, ok in candidate_scores
        if ok and np.isfinite(score)
    ]
    if not valid_cands:
        return NodeAssignment(
            relation_id=int(relation_id),
            action="create_cluster",
            target_cluster_id=None,
            transfer_score=None,
            metadata={"reason": "no_valid_source_candidates"},
        )

    # Sort descending by score, tie-break ascending by cluster_id
    valid_cands.sort(key=lambda item: (-item[1], item[0]))
    best_cid, best_score = valid_cands[0]

    if best_score <= float(minimum_transfer):
        return NodeAssignment(
            relation_id=int(relation_id),
            action="create_cluster",
            target_cluster_id=None,
            transfer_score=best_score,
            metadata={
                "reason": "below_minimum_transfer_threshold",
                "best_candidate": best_cid,
                "best_score": best_score,
            },
        )

    if use_margin_gate and len(valid_cands) >= 2:
        second_cid, second_score = valid_cands[1]
        if (best_score - second_score) <= float(margin_gate_delta):
            return NodeAssignment(
                relation_id=int(relation_id),
                action="create_cluster",
                target_cluster_id=None,
                transfer_score=best_score,
                metadata={
                    "reason": "failed_margin_gate",
                    "best_candidate": best_cid,
                    "best_score": best_score,
                    "second_candidate": second_cid,
                    "second_score": second_score,
                },
            )

    return NodeAssignment(
        relation_id=int(relation_id),
        action="insert_existing_cluster",
        target_cluster_id=best_cid,
        transfer_score=best_score,
        metadata={
            "reason": "positive_transfer_accepted",
            "best_candidate": best_cid,
            "best_score": best_score,
        },
    )


class TreeAssignmentPolicy(ABC):
    """Unified interface for assigning new-task relations to tree clusters (M8 Part 15.1)."""

    policy_name: str = "base"

    def __init__(self, config: DynaTreeConfig) -> None:
        self.config = config

    @abstractmethod
    def apply_task(
        self,
        model: Any,
        task: ProtocolV1Task,
        new_prototypes: dict[int, RelationPrototype],
        probe_output_dir: Any = None,
    ) -> tuple[dict[str, Any], TaskAssignmentSummary]:
        """Determine assignments and commit them cleanly into model.tree."""


class SemanticAssignmentPolicy(TreeAssignmentPolicy):
    """Exact DT-C4.4 semantic assignment baseline (t1_centered_cosine insert/create)."""

    policy_name = "semantic"

    def apply_task(
        self,
        model: Any,
        task: ProtocolV1Task,
        new_prototypes: dict[int, RelationPrototype],
        probe_output_dir: Any = None,
    ) -> tuple[dict[str, Any], TaskAssignmentSummary]:
        topo_event = model.tree.insert_task_relations(
            new_prototypes, task_id=task.task_id, config=self.config.tree
        )
        decisions: list[dict[str, Any]] = []
        assignments: list[NodeAssignment] = []
        for ev in topo_event.get("events", []):
            rid = int(ev["relation_id"])
            act = str(ev["action"])
            cid = str(ev["cluster_id"])
            is_ins = act == "insert_existing_cluster"
            assignments.append(
                NodeAssignment(
                    relation_id=rid,
                    action="insert_existing_cluster" if is_ins else "create_cluster",
                    target_cluster_id=cid if is_ins else None,
                    metadata=dict(ev),
                )
            )
            decisions.append(
                {
                    "relation_id": rid,
                    "action": act,
                    "selected_cluster_id": cid,
                    "similarity": ev.get("similarity", ev.get("best_existing_similarity")),
                }
            )
        summary = TaskAssignmentSummary(
            task_id=int(task.task_id),
            policy_name=self.policy_name,
            assignments=assignments,
            decisions=decisions,
            metrics={
                "existing_cluster_reuse_rate": float(
                    sum(1 for d in decisions if d["action"] == "insert_existing_cluster") / max(1, len(decisions))
                )
                if task.task_id > 0
                else 0.0,
                "new_cluster_creation_rate": float(
                    sum(1 for d in decisions if d["action"] == "create_cluster") / max(1, len(decisions))
                ),
                "old_path_retention": 1.0,
            },
        )
        return topo_event, summary


class RandomAssignmentPolicy(TreeAssignmentPolicy):
    """Deterministic seeded random cluster tree baseline (TA-B1)."""

    policy_name = "random"

    def apply_task(
        self,
        model: Any,
        task: ProtocolV1Task,
        new_prototypes: dict[int, RelationPrototype],
        probe_output_dir: Any = None,
    ) -> tuple[dict[str, Any], TaskAssignmentSummary]:
        rng = random.Random(int(self.config.experiment.seed) * 1013 + int(task.task_id) * 193)
        ordered_rels = sorted(new_prototypes.keys())
        existing_clusters = model.tree.cluster_ids()

        assignments: list[NodeAssignment] = []
        decisions: list[dict[str, Any]] = []
        if not model.tree.initialized:
            n_clusters = min(int(self.config.transfer.random_t1_num_clusters), len(ordered_rels))
            shuffled = list(ordered_rels)
            rng.shuffle(shuffled)
            for idx, rid in enumerate(shuffled):
                gkey = f"rand_t1_{idx % n_clusters}"
                assignments.append(
                    NodeAssignment(
                        relation_id=rid,
                        action="create_grouped_cluster",
                        group_key=gkey,
                        metadata={"reason": "random_t1_partition"},
                    )
                )
                decisions.append({"relation_id": rid, "action": "create_grouped_cluster", "group_key": gkey})
            # Re-sort assignments deterministically by relation_id
            assignments.sort(key=lambda a: a.relation_id)
            decisions.sort(key=lambda d: d["relation_id"])
        else:
            create_prob = float(self.config.transfer.random_create_prob)
            for rid in ordered_rels:
                if not existing_clusters or rng.random() < create_prob:
                    assignments.append(
                        NodeAssignment(relation_id=rid, action="create_cluster", metadata={"reason": "random_create"})
                    )
                    decisions.append({"relation_id": rid, "action": "create_cluster", "selected_cluster_id": None})
                else:
                    cid = rng.choice(existing_clusters)
                    assignments.append(
                        NodeAssignment(
                            relation_id=rid,
                            action="insert_existing_cluster",
                            target_cluster_id=cid,
                            metadata={"reason": "random_insert"},
                        )
                    )
                    decisions.append({"relation_id": rid, "action": "insert_existing_cluster", "selected_cluster_id": cid})

        topo_event = model.tree.commit_relation_assignments(
            prototypes=new_prototypes,
            assignments=assignments,
            task_id=task.task_id,
            config=self.config.tree,
        )
        n_ins = sum(1 for a in assignments if a.action == "insert_existing_cluster")
        summary = TaskAssignmentSummary(
            task_id=int(task.task_id),
            policy_name=self.policy_name,
            assignments=assignments,
            decisions=decisions,
            metrics={
                "existing_cluster_reuse_rate": float(n_ins / max(1, len(assignments))) if task.task_id > 0 else 0.0,
                "new_cluster_creation_rate": float((len(assignments) - n_ins) / max(1, len(assignments))),
                "old_path_retention": 1.0,
            },
        )
        return topo_event, summary


class DirectTransferAssignmentPolicy(TreeAssignmentPolicy):
    """M8.3 Direct Transfer Tree (T1 semantic cold start; T2+ DirectTransferProbe insert/create)."""

    policy_name = "direct_transfer"

    def _assign_rejected_semantic_groups(
        self,
        rejected_rels: list[int],
        new_prototypes: dict[int, RelationPrototype],
        threshold: float,
    ) -> dict[int, str]:
        if len(rejected_rels) <= 1:
            return {r: f"rej_{r}" for r in rejected_rels}
        mat = np.stack([new_prototypes[r].prototype_vector for r in rejected_rels], axis=0)
        sim_mat = np.clip(mat @ mat.T, -1.0, 1.0)
        dist_mat = np.clip(1.0 - sim_mat, 0.0, 2.0)
        np.fill_diagonal(dist_mat, 0.0)
        z = linkage(squareform(dist_mat, checks=False), method=self.config.tree.linkage)
        labels = fcluster(z, t=max(0.0, 1.0 - threshold), criterion="distance").tolist()
        return {r: f"rej_grp_{lbl}" for r, lbl in zip(rejected_rels, labels)}

    def apply_task(
        self,
        model: Any,
        task: ProtocolV1Task,
        new_prototypes: dict[int, RelationPrototype],
        probe_output_dir: Any = None,
    ) -> tuple[dict[str, Any], TaskAssignmentSummary]:
        if not model.tree.initialized:
            return SemanticAssignmentPolicy(self.config).apply_task(model, task, new_prototypes)

        snapshot_clusters = model.tree.cluster_ids()
        ordered_rels = sorted(new_prototypes.keys())
        tcfg = self.config.transfer

        if not snapshot_clusters:
            assignments = [NodeAssignment(relation_id=r, action="create_cluster") for r in ordered_rels]
            topo_event = model.tree.commit_relation_assignments(
                new_prototypes, assignments, task_id=task.task_id, config=self.config.tree
            )
            return topo_event, TaskAssignmentSummary(
                task_id=int(task.task_id),
                policy_name=self.policy_name,
                assignments=assignments,
                decisions=[{"relation_id": r, "action": "create_cluster"} for r in ordered_rels],
                metrics={"old_path_retention": 1.0},
            )

        # Snapshot frozen state before probing (ensures zero mutation during probing)
        frozen_before = model.snapshot_frozen_state()
        before_fwds = int(model.query_encoder.prompted_forward_samples)

        probe_summary = evaluate_task_transfer_matrix(
            model=model,
            task=task,
            new_prototypes=new_prototypes,
            transfer_cfg=tcfg,
            max_seq_length=self.config.prototype.max_seq_length,
            seed=self.config.experiment.seed,
            output_dir=probe_output_dir,
        )
        model.assert_frozen_unchanged(frozen_before)
        probe_fwds = int(model.query_encoder.prompted_forward_samples) - before_fwds

        pair_records: list[dict[str, Any]] = list(probe_summary.get("pair_records", []))
        by_rel: dict[int, list[dict[str, Any]]] = {r: [] for r in ordered_rels}
        for rec in pair_records:
            by_rel[int(rec["target_relation_id"])].append(rec)

        delta_band = float(tcfg.neutral_band_delta)
        assignments: list[NodeAssignment] = []
        decisions: list[dict[str, Any]] = []
        rejected_rels: list[int] = []
        best_scores_for_ptr: list[float] = []
        sem_agree_cen = 0
        sem_agree_raw = 0

        for rel_id in ordered_rels:
            rows = by_rel.get(rel_id, [])
            cands = [
                (str(r["source_cluster_id"]), float(r["mean_absolute_transfer"]), bool(r["valid"]))
                for r in rows
            ]
            node_assign = decide_single_relation_transfer_assignment(
                relation_id=rel_id,
                candidate_scores=cands,
                minimum_transfer=float(tcfg.insertion_minimum_transfer),
                use_margin_gate=bool(tcfg.use_margin_gate),
                margin_gate_delta=float(tcfg.margin_gate_delta),
            )

            sem_best_cen = max(rows, key=lambda r: (float(r["centered_cosine"]), r["source_cluster_id"])) if rows else None
            sem_best_raw = max(rows, key=lambda r: (float(r["raw_cosine"]), r["source_cluster_id"])) if rows else None
            best_row = (
                max(
                    [r for r in rows if r["valid"] and np.isfinite(r["mean_absolute_transfer"])],
                    key=lambda r: (float(r["mean_absolute_transfer"]), r["source_cluster_id"]),
                )
                if any(r["valid"] and np.isfinite(r["mean_absolute_transfer"]) for r in rows)
                else None
            )

            if node_assign.action == "insert_existing_cluster" and best_row is not None:
                best_scores_for_ptr.append(float(best_row["mean_absolute_transfer"]))
            elif best_row is not None:
                best_scores_for_ptr.append(float(best_row["mean_absolute_transfer"]))

            if sem_best_cen is not None and node_assign.target_cluster_id == sem_best_cen["source_cluster_id"]:
                sem_agree_cen += 1
            if sem_best_raw is not None and node_assign.target_cluster_id == sem_best_raw["source_cluster_id"]:
                sem_agree_raw += 1

            if node_assign.action == "create_cluster":
                rejected_rels.append(rel_id)

            assignments.append(node_assign)
            decisions.append(
                {
                    "relation_id": rel_id,
                    "relation_name": new_prototypes[rel_id].relation_name,
                    "action": node_assign.action,
                    "selected_cluster_id": node_assign.target_cluster_id,
                    "selected_transfer_abs": node_assign.transfer_score,
                    "best_probe_cluster": best_row["source_cluster_id"] if best_row else None,
                    "best_probe_abs": best_row["mean_absolute_transfer"] if best_row else None,
                    "best_probe_fold_std": best_row["std_absolute_transfer"] if best_row else None,
                    "best_probe_zero_step": best_row["mean_zero_step_absolute_transfer"] if best_row else None,
                    "best_probe_vs_singleton": best_row["mean_singleton_absolute_transfer"] if best_row else None,
                    "semantic_nearest_cen": sem_best_cen["source_cluster_id"] if sem_best_cen else None,
                    "semantic_cen_cos": sem_best_cen["centered_cosine"] if sem_best_cen else None,
                    "semantic_nearest_raw": sem_best_raw["source_cluster_id"] if sem_best_raw else None,
                    "agreed_with_semantic_cen": bool(
                        sem_best_cen is not None and node_assign.target_cluster_id == sem_best_cen["source_cluster_id"]
                    ),
                    "reason": node_assign.metadata.get("reason", ""),
                }
            )

        if tcfg.rejected_fallback_policy == "semantic_group" and rejected_rels:
            thresh = float(model.tree.effective_threshold or self.config.tree.insertion_threshold)
            grp_map = self._assign_rejected_semantic_groups(rejected_rels, new_prototypes, thresh)
            for a in assignments:
                if a.relation_id in grp_map:
                    a.action = "create_grouped_cluster"
                    a.group_key = grp_map[a.relation_id]
            for d in decisions:
                if d["relation_id"] in grp_map:
                    d["group_key"] = grp_map[d["relation_id"]]

        topo_event = model.tree.commit_relation_assignments(
            prototypes=new_prototypes,
            assignments=assignments,
            task_id=task.task_id,
            config=self.config.tree,
        )

        # Backfill created cluster_ids into decisions log cleanly
        ev_by_rel = {int(ev["relation_id"]): ev["cluster_id"] for ev in topo_event.get("events", [])}
        for d in decisions:
            if d["selected_cluster_id"] is None and d["relation_id"] in ev_by_rel:
                d["assigned_new_cluster_id"] = ev_by_rel[d["relation_id"]]

        n_rels = max(1, len(ordered_rels))
        n_ins = sum(1 for a in assignments if a.action == "insert_existing_cluster")
        n_valid_best = max(1, len(best_scores_for_ptr))
        ptr = float(sum(1 for v in best_scores_for_ptr if v > delta_band) / n_valid_best)
        ntr = float(sum(1 for v in best_scores_for_ptr if v < -delta_band) / n_valid_best)
        neutr = float(sum(1 for v in best_scores_for_ptr if abs(v) <= delta_band) / n_valid_best)

        metrics = {
            "num_snapshot_clusters": len(snapshot_clusters),
            "num_new_relations": len(ordered_rels),
            "existing_cluster_reuse_rate": float(n_ins / n_rels),
            "new_cluster_creation_rate": float((len(ordered_rels) - n_ins) / n_rels),
            "positive_transfer_rate_best": ptr,
            "negative_transfer_ratio_best": ntr,
            "neutral_transfer_rate_best": neutr,
            "assignment_agreement_with_semantic_cen": float(sem_agree_cen / n_rels),
            "assignment_agreement_with_semantic_raw": float(sem_agree_raw / n_rels),
            "old_path_retention": 1.0,
            "probe_wall_time_ms": float(probe_summary.get("total_pair_eval_runtime_ms", 0.0)),
            "probe_bert_forward_samples": int(probe_fwds),
            "mean_fold_std_abs": probe_summary.get("mean_fold_std_abs"),
            "positive_pair_fraction": probe_summary.get("positive_pair_fraction"),
        }
        return topo_event, TaskAssignmentSummary(
            task_id=int(task.task_id),
            policy_name=self.policy_name,
            assignments=assignments,
            decisions=decisions,
            metrics=metrics,
        )


def build_assignment_policy(config: DynaTreeConfig) -> TreeAssignmentPolicy:
    pol = config.transfer.assignment_policy if config.transfer.enabled else "semantic"
    if pol == "semantic":
        return SemanticAssignmentPolicy(config)
    if pol == "random":
        return RandomAssignmentPolicy(config)
    if pol == "direct_transfer":
        return DirectTransferAssignmentPolicy(config)
    raise ValueError(f"Assignment policy '{pol}' is not yet implemented in this milestone.")
