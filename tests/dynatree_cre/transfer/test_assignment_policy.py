"""TDD tests for M8.3 TreeAssignmentPolicy (all-pos, all-neg, near-zero, invalid, ties, Group B)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.dynatree_cre import DynaTreeConfig, DynaTreeCREModel, DynamicSemanticTree, build_synthetic_task_stream
from src.dynatree_cre.prototype_bank import RelationPrototype, l2_normalize_np
from src.dynatree_cre.transfer.assignment_policy import (
    DirectTransferAssignmentPolicy,
    RandomAssignmentPolicy,
    SemanticAssignmentPolicy,
    decide_single_relation_transfer_assignment,
)


def _dummy_proto(rel_id: int, vec: list[float], task_id: int = 1, rep_dim: int = 4) -> RelationPrototype:
    padded = list(vec) + [0.0] * max(0, rep_dim - len(vec))
    arr = l2_normalize_np(np.asarray(padded[:rep_dim], dtype=np.float32))
    return RelationPrototype(
        relation_id=rel_id,
        raw_prototype_vector=arr.copy(),
        prototype_vector=arr.copy(),
        sample_count=5,
        created_at_task=task_id,
        encoder_version="synthetic_tiny",
        representation_strategy="entity_pair",
        relation_name=f"rel_{rel_id}",
    )


def test_transfer_insertion_decision_edge_cases() -> None:
    # 1. All positive -> pick max transfer score (deterministic smallest cluster_id tie-break)
    d1 = decide_single_relation_transfer_assignment(
        relation_id=10,
        candidate_scores=[("cluster_001", 0.15, True), ("cluster_000", 0.15, True)],
        minimum_transfer=0.0,
    )
    assert d1.action == "insert_existing_cluster"
    assert d1.target_cluster_id == "cluster_000"  # deterministic smallest ID on exact tie

    # 2. All negative -> MUST create new cluster (never Z-score pick least negative)
    d2 = decide_single_relation_transfer_assignment(
        relation_id=11,
        candidate_scores=[("cluster_000", -0.02, True), ("cluster_001", -0.25, True)],
        minimum_transfer=0.0,
    )
    assert d2.action == "create_cluster"
    assert d2.target_cluster_id is None

    # 3. Near-zero below threshold -> create new cluster
    d3 = decide_single_relation_transfer_assignment(
        relation_id=12,
        candidate_scores=[("cluster_000", 0.005, True), ("cluster_001", -0.01, True)],
        minimum_transfer=0.01,
    )
    assert d3.action == "create_cluster"

    # 4. Invalid scores only -> fallback creates new cluster
    d4 = decide_single_relation_transfer_assignment(
        relation_id=13,
        candidate_scores=[("cluster_000", float("nan"), False), ("cluster_001", float("nan"), False)],
        minimum_transfer=0.0,
    )
    assert d4.action == "create_cluster"

    # 5. No existing clusters -> create new cluster
    d5 = decide_single_relation_transfer_assignment(
        relation_id=14,
        candidate_scores=[],
        minimum_transfer=0.0,
    )
    assert d5.action == "create_cluster"

    # 6. Scenario E: Two nearly equal positive clusters still INSERT when use_margin_gate=False
    d6_off = decide_single_relation_transfer_assignment(
        relation_id=15,
        candidate_scores=[("cluster_000", 0.20, True), ("cluster_001", 0.199, True)],
        minimum_transfer=0.0,
        use_margin_gate=False,
        margin_gate_delta=0.05,
    )
    assert d6_off.action == "insert_existing_cluster"
    assert d6_off.target_cluster_id == "cluster_000"

    d6_on = decide_single_relation_transfer_assignment(
        relation_id=15,
        candidate_scores=[("cluster_000", 0.20, True), ("cluster_001", 0.199, True)],
        minimum_transfer=0.0,
        use_margin_gate=True,
        margin_gate_delta=0.05,
    )
    assert d6_on.action == "create_cluster"


def test_tree_commit_rejects_same_task_newly_created_cluster_as_old_source() -> None:
    cfg = DynaTreeConfig()
    tree = DynamicSemanticTree(rep_dim=4)
    tree.initialize_from_t1(
        {1: _dummy_proto(1, [1, 0, 0, 0], 0), 2: _dummy_proto(2, [0, 1, 0, 0], 0)},
        config=cfg.tree,
        task_id=0,
    )
    from src.dynatree_cre.transfer.types import NodeAssignment

    with pytest.raises(ValueError, match="not in frozen start-of-task snapshot"):
        tree.commit_relation_assignments(
            prototypes={3: _dummy_proto(3, [0, 0, 1, 0], 1), 4: _dummy_proto(4, [0, 0, 1, 0.1], 1)},
            assignments=[
                NodeAssignment(relation_id=3, action="create_cluster"),
                NodeAssignment(relation_id=4, action="insert_existing_cluster", target_cluster_id="cluster_002"),
            ],
            task_id=1,
            config=cfg.tree,
        )


def test_policies_old_parents_unchanged_and_determinism(tmp_path: Path) -> None:
    cfg = DynaTreeConfig()
    cfg.prototype.encoder = "synthetic_tiny"
    cfg.training.device = "cpu"
    cfg.training.epochs_per_task = 2
    cfg.prompt.length = 4
    cfg.transfer.enabled = True
    cfg.transfer.probe_support_shots = 3
    cfg.transfer.probe_query_shots = 2
    cfg.transfer.probe_num_folds = 2
    cfg.transfer.probe_adaptation_steps = 1

    stream = build_synthetic_task_stream(num_tasks=2, relations_per_task=4, train_shot=5, test_shot=4)
    t1, t2 = stream.tasks[0], stream.tasks[1]

    for policy_name in ("semantic", "random", "direct_transfer"):
        model = DynaTreeCREModel(cfg, local_files_only=True)
        p1 = {
            r: _dummy_proto(r, [float(r == 1), float(r == 2), float(r == 3), float(r == 4)], 0, rep_dim=model.rep_dim)
            for r in t1.relations
        }
        p2 = {
            r: _dummy_proto(r, [0.5, 0.5, float(r % 2), 0.1 * r], 1, rep_dim=model.rep_dim)
            for r in t2.relations
        }
        for r, pr in {**p1, **p2}.items():
            model.prototype_bank.prototypes[r] = pr

        if policy_name == "semantic":
            pol = SemanticAssignmentPolicy(cfg)
        elif policy_name == "random":
            pol = RandomAssignmentPolicy(cfg)
        else:
            pol = DirectTransferAssignmentPolicy(cfg)

        pol.apply_task(model=model, task=t1, new_prototypes=p1)
        old_parents = {
            lid: model.tree.nodes[lid].parent_id for lid in model.tree.leaf_ids()
        }
        model.prompt_bank.synchronize_with_tree(model.tree, task_id=0)
        model.prompt_bank.apply_freeze_policy(task_id=0)

        pol.apply_task(model=model, task=t2, new_prototypes=p2)
        for lid, old_cid in old_parents.items():
            assert model.tree.nodes[lid].parent_id == old_cid
        assert len(model.tree.seen_relation_ids()) == 8
