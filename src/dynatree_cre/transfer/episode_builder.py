"""Deterministic current-task support/query fold builder (strictly zero test/old-task access)."""

from __future__ import annotations

import random

from src.data.protocol_v1_loader import ProtocolV1Sample, ProtocolV1Task
from src.dynatree_cre.transfer.types import EpisodeSplit


def build_current_task_episode_folds(
    task: ProtocolV1Task,
    support_shots: int = 3,
    query_shots: int = 2,
    num_folds: int = 3,
    seed: int = 2021,
) -> list[EpisodeSplit]:
    """Create deterministic, disjoint support/query folds strictly from task.train_samples.

    Never reads test_samples and never mutates global random / numpy / torch RNG state.
    """
    if support_shots < 1 or query_shots < 1 or num_folds < 1:
        raise ValueError("support_shots, query_shots, and num_folds must all be >= 1.")

    ordered_rels = sorted(int(r) for r in task.relations)
    by_rel: dict[int, list[ProtocolV1Sample]] = {r: [] for r in ordered_rels}
    for s in task.train_samples:
        if int(s.relation_id) in by_rel:
            by_rel[int(s.relation_id)].append(s)

    folds: list[EpisodeSplit] = []
    # Pre-shuffle each relation deterministically once using an isolated Random instance,
    # then rotate held-out query windows cleanly across folds.
    base_perm: dict[int, list[ProtocolV1Sample]] = {}
    for rel_id in ordered_rels:
        items = list(by_rel[rel_id])
        if len(items) < 2:
            raise ValueError(
                f"Relation {rel_id} has only {len(items)} train sample(s); need >= 2 for support/query split."
            )
        rng = random.Random(int(seed) * 1009 + int(task.task_id) * 97 + rel_id)
        idx = list(range(len(items)))
        rng.shuffle(idx)
        base_perm[rel_id] = [items[i] for i in idx]

    for fold_id in range(num_folds):
        support_by_rel: dict[int, list[ProtocolV1Sample]] = {}
        query_by_rel: dict[int, list[ProtocolV1Sample]] = {}
        for rel_id in ordered_rels:
            items = base_perm[rel_id]
            n = len(items)
            if n >= support_shots + query_shots:
                q_eff = query_shots
                s_eff = support_shots
            else:
                q_eff = min(query_shots, max(1, n // 2))
                s_eff = min(support_shots, n - q_eff)

            # Rotate query slice deterministically across folds
            offset = (fold_id * q_eff) % n
            rotated = items[offset:] + items[:offset]
            query_items = rotated[:q_eff]
            support_items = rotated[q_eff : q_eff + s_eff]

            assert set(map(id, support_items)).isdisjoint(set(map(id, query_items)))
            support_by_rel[rel_id] = support_items
            query_by_rel[rel_id] = query_items

        folds.append(
            EpisodeSplit(
                task_id=int(task.task_id),
                fold_id=int(fold_id),
                relation_ids=ordered_rels,
                support_by_rel=support_by_rel,
                query_by_rel=query_by_rel,
            )
        )
    return folds
