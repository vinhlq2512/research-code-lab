"""Track B 10-task dataset loader with marker normalization, zero-leakage guard, and synthetic fixtures."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


MARKER_MAP = {
    "[E11]": "[E1]",
    "[E12]": "[/E1]",
    "[E21]": "[E2]",
    "[E22]": "[/E2]",
}


def normalize_marker_tokens(raw_tokens: Sequence[str]) -> tuple[list[str], str, int, int]:
    """Normalize WAVE-CRE [E11]/[E12]/[E21]/[E22] tokens into [E1]/[/E1]/[E2]/[/E2]."""
    words = [MARKER_MAP.get(tok, tok) for tok in raw_tokens]
    try:
        e1_idx = words.index("[E1]")
        e2_idx = words.index("[E2]")
    except ValueError as exc:
        raise ValueError("Sample missing required entity start markers [E1]/[E2].") from exc
    return words, " ".join(words), int(e1_idx), int(e2_idx)


@dataclass(frozen=True)
class TrackBSample:
    sample_id: str
    relation_name: str
    class_idx: int
    task_id: int
    words: list[str]
    marked_text: str
    e1_idx: int
    e2_idx: int
    is_clean_test: bool = True


class GuardedTrackBStream:
    """Enforces strict current-task train/val scope and read-only seen-task test evaluation."""

    def __init__(
        self,
        *,
        dataset_name: str,
        task_relations: list[list[str]],
        class_names: list[str],
        train_by_task: dict[int, list[TrackBSample]],
        val_by_task: dict[int, list[TrackBSample]],
        test_by_task: dict[int, list[TrackBSample]],
        dataset_fingerprint: str,
        task_order_fingerprint: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.dataset_name = str(dataset_name)
        self.task_relations = [list(r) for r in task_relations]
        self.class_names = list(class_names)
        self.num_tasks = len(self.task_relations)
        self._train = {k: list(v) for k, v in train_by_task.items()}
        self._val = {k: list(v) for k, v in val_by_task.items()}
        self._test = {k: list(v) for k, v in test_by_task.items()}
        self.dataset_fingerprint = str(dataset_fingerprint)
        self.task_order_fingerprint = str(task_order_fingerprint)
        self.metadata = dict(metadata or {})
        self.active_task_id: int = -1

    def set_active_task(self, task_id: int) -> None:
        if not (0 <= int(task_id) < self.num_tasks):
            raise ValueError(f"Invalid task_id {task_id} for {self.num_tasks} tasks.")
        self.active_task_id = int(task_id)

    def task_class_ids(self, task_id: int) -> list[int]:
        if task_id != self.active_task_id:
            raise PermissionError(f"Data access violation: task {task_id} classes requested during active task {self.active_task_id}.")
        seen: set[int] = set()
        for s in self._train[task_id]:
            seen.add(int(s.class_idx))
        return sorted(seen)

    def get_train_split(self, task_id: int) -> list[TrackBSample]:
        if int(task_id) != self.active_task_id:
            raise PermissionError(
                f"Data access violation: cannot read train split of task {task_id} while active task is {self.active_task_id}."
            )
        return list(self._train[int(task_id)])

    def get_val_split(self, task_id: int) -> list[TrackBSample]:
        if int(task_id) != self.active_task_id:
            raise PermissionError(
                f"Data access violation: cannot read val split of task {task_id} while active task is {self.active_task_id}."
            )
        return list(self._val[int(task_id)])

    def get_eval_test_split(self, task_id: int, *, clean_only: bool = False) -> list[TrackBSample]:
        tid = int(task_id)
        if tid < 0 or tid > self.active_task_id:
            raise PermissionError(
                f"Data access violation: evaluator cannot access future task {tid} (active task {self.active_task_id})."
            )
        rows = self._test[tid]
        return [r for r in rows if (not clean_only or r.is_clean_test)]


def load_track_b_stream(
    *,
    dataset: str,
    data_file: str | Path,
    relation_file: str | Path,
    num_tasks: int = 10,
    rels_per_task: int | None = None,
    train_shot: int | str = "full",
    val_shot: int | str = "auto",
    test_shot: int | str = "auto",
    seed: int = 2021,
    subset_seed: int | None = None,
) -> GuardedTrackBStream:
    """Load FewRel (10x8) or TACRED (10x4) WAVE-CRE JSON into guarded Track B stream."""
    data_p = Path(data_file)
    rel_p = Path(relation_file)
    raw_data: dict[str, list[dict[str, Any]]] = json.loads(data_p.read_text(encoding="utf-8"))
    id2rel: list[str] = json.loads(rel_p.read_text(encoding="utf-8"))
    n_rels = len(id2rel)
    if rels_per_task is None:
        rels_per_task = n_rels // int(num_tasks)
    if rels_per_task * int(num_tasks) != n_rels:
        raise ValueError(f"Expected n_rels ({n_rels}) == num_tasks ({num_tasks}) * rels_per_task ({rels_per_task}).")

    # Deterministic task-order permutation matching WAVE-CRE convention
    order_indices = list(range(n_rels))
    random.Random(int(seed)).shuffle(order_indices)
    # Match sampler.py np.argsort pattern deterministically using Random(seed)
    shuffle_rng = random.Random(int(seed))
    idx_copy = list(range(n_rels))
    shuffle_rng.shuffle(idx_copy)
    ordered_indices = np.argsort(idx_copy).tolist()

    # Check every relation appears in exact 1 task
    assert sorted(ordered_indices) == list(range(n_rels))
    task_rel_indices = [ordered_indices[rels_per_task * t : rels_per_task * (t + 1)] for t in range(int(num_tasks))]

    # Map continual class indices cleanly in arrival order 0..N-1
    rel_to_task_and_cid: dict[int, tuple[int, int]] = {}
    class_names: list[str] = []
    cid_counter = 0
    for tid, grp in enumerate(task_rel_indices):
        for orig_idx in grp:
            rel_to_task_and_cid[orig_idx] = (tid, cid_counter)
            class_names.append(id2rel[orig_idx])
            cid_counter += 1

    split_seed = int(seed if subset_seed is None else subset_seed)
    train_by_task: dict[int, list[TrackBSample]] = {t: [] for t in range(int(num_tasks))}
    val_by_task: dict[int, list[TrackBSample]] = {t: [] for t in range(int(num_tasks))}
    test_by_task: dict[int, list[TrackBSample]] = {t: [] for t in range(int(num_tasks))}

    train_val_texts: set[str] = set()
    shortages: dict[str, int] = {}

    for orig_idx, rname in enumerate(id2rel):
        tid, cont_cid = rel_to_task_and_cid[orig_idx]
        rows = list(raw_data[rname])
        random.Random(int(seed)).shuffle(rows)

        if dataset.lower() == "fewrel":
            n_tr = 420
            n_va = 140
            tr_pool = rows[:n_tr]
            va_pool = rows[n_tr : n_tr + n_va]
            te_pool = rows[n_tr + n_va :]
        else:
            # TACRED: deterministic held-out test up to 40 (or min 20%), remainder train/val
            n_te = min(40, max(1, len(rows) // 5))
            te_pool = rows[:n_te]
            rem = rows[n_te : n_te + 320]
            if len(rem) >= 10:
                n_va = max(1, min(32, len(rem) // 10))
                va_pool = rem[:n_va]
                tr_pool = rem[n_va:]
            else:
                va_pool = []
                tr_pool = rem

        if isinstance(train_shot, int):
            tr_rng = random.Random(split_seed + cont_cid)
            tr_idxs = list(range(len(tr_pool)))
            tr_rng.shuffle(tr_idxs)
            keep_n = min(int(train_shot), len(tr_pool))
            if keep_n < int(train_shot):
                shortages[rname] = keep_n
            tr_pool = [tr_pool[i] for i in sorted(tr_idxs[:keep_n])]
        if isinstance(val_shot, int) and val_shot >= 0:
            va_pool = va_pool[: min(int(val_shot), len(va_pool))]
        if isinstance(test_shot, int) and test_shot >= 0:
            te_pool = te_pool[: min(int(test_shot), len(te_pool))]

        for part_idx, item in enumerate(tr_pool):
            w, txt, e1, e2 = normalize_marker_tokens(item["tokens"])
            train_val_texts.add(txt)
            train_by_task[tid].append(
                TrackBSample(f"tr_{rname}_{part_idx}", rname, cont_cid, tid, w, txt, e1, e2, True)
            )
        for part_idx, item in enumerate(va_pool):
            w, txt, e1, e2 = normalize_marker_tokens(item["tokens"])
            train_val_texts.add(txt)
            val_by_task[tid].append(
                TrackBSample(f"va_{rname}_{part_idx}", rname, cont_cid, tid, w, txt, e1, e2, True)
            )
        for part_idx, item in enumerate(te_pool):
            w, txt, e1, e2 = normalize_marker_tokens(item["tokens"])
            is_clean = txt not in train_val_texts
            test_by_task[tid].append(
                TrackBSample(f"te_{rname}_{part_idx}", rname, cont_cid, tid, w, txt, e1, e2, is_clean)
            )

    fp_data = hashlib.sha256(f"{data_p.name}:{seed}:{subset_seed}:{train_shot}".encode("ascii")).hexdigest()
    fp_order = hashlib.sha256(",".join(class_names).encode("utf-8")).hexdigest()
    task_rel_names = [[id2rel[i] for i in grp] for grp in task_rel_indices]
    return GuardedTrackBStream(
        dataset_name=dataset,
        task_relations=task_rel_names,
        class_names=class_names,
        train_by_task=train_by_task,
        val_by_task=val_by_task,
        test_by_task=test_by_task,
        dataset_fingerprint=fp_data,
        task_order_fingerprint=fp_order,
        metadata={"shortages": shortages, "seed": int(seed), "subset_seed": split_seed},
    )


def build_synthetic_track_b_stream(
    *,
    num_tasks: int = 3,
    rels_per_task: int = 2,
    train_per_rel: int = 6,
    val_per_rel: int = 2,
    test_per_rel: int = 3,
    seed: int = 2021,
) -> GuardedTrackBStream:
    """Offline synthetic stream matching TrackBSample schema for CPU tests."""
    train_by_task: dict[int, list[TrackBSample]] = {}
    val_by_task: dict[int, list[TrackBSample]] = {}
    test_by_task: dict[int, list[TrackBSample]] = {}
    class_names: list[str] = []
    task_rels: list[list[str]] = []

    cid = 0
    for tid in range(num_tasks):
        t_names: list[str] = []
        tr_rows: list[TrackBSample] = []
        va_rows: list[TrackBSample] = []
        te_rows: list[TrackBSample] = []
        for r_off in range(rels_per_task):
            rname = f"syn_t{tid}_r{r_off}"
            class_names.append(rname)
            t_names.append(rname)
            for split_name, cnt, target in (("tr", train_per_rel, tr_rows), ("va", val_per_rel, va_rows), ("te", test_per_rel, te_rows)):
                for i in range(cnt):
                    toks = ["the", "[E1]", f"head{cid}_{i%3}", "[/E1]", f"verb{cid}", "[E2]", f"tail{tid}_{i%2}", "[/E2]", split_name]
                    w, txt, e1, e2 = normalize_marker_tokens(toks)
                    target.append(TrackBSample(f"{split_name}_{cid}_{i}", rname, cid, tid, w, txt, e1, e2, True))
            cid += 1
        task_rels.append(t_names)
        train_by_task[tid] = tr_rows
        val_by_task[tid] = va_rows
        test_by_task[tid] = te_rows

    return GuardedTrackBStream(
        dataset_name="synthetic_track_b",
        task_relations=task_rels,
        class_names=class_names,
        train_by_task=train_by_task,
        val_by_task=val_by_task,
        test_by_task=test_by_task,
        dataset_fingerprint=f"syn_{num_tasks}_{rels_per_task}_{seed}",
        task_order_fingerprint=f"syn_order_{seed}",
    )
