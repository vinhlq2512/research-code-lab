"""Track B 10-task dataset loader with marker normalization, immutable leakage masks, and zero-leakage guard."""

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
MARKER_TOKENS = frozenset({"[E1]", "[/E1]", "[E2]", "[/E2]"})
EVAL_PROTOCOLS = ("clean_marked_test", "wave_compatible_raw", "entity_pair_overlap_diagnostic")
TACRED_TEST_PROTOCOLS = ("wave_cap41", "corrected_cap40")


def derive_seed(base_seed: int, stream_name: str) -> int:
    """Derive an independent deterministic 31-bit integer seed per RNG stream."""
    digest = hashlib.sha256(f"{int(base_seed)}:{stream_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def build_seed_manifest(base_seed: int, subset_seed: int | None = None) -> dict[str, int]:
    """Return independent deterministic seed streams required by ADR-004."""
    sub_base = int(base_seed if subset_seed is None else subset_seed)
    return {
        "base_seed": int(base_seed),
        "task_order": derive_seed(base_seed, "task_order"),
        "partition": derive_seed(base_seed, "partition"),
        "subset": derive_seed(sub_base, "subset") if subset_seed is None else int(subset_seed),
        "model_init": derive_seed(base_seed, "model_init"),
        "projection_init": derive_seed(base_seed, "projection_init"),
        "latent_sampling": derive_seed(base_seed, "latent_sampling"),
        "pair_shuffling": derive_seed(base_seed, "pair_shuffling"),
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


def _extract_span(words: Sequence[str], start_tok: str, end_tok: str) -> str:
    try:
        s_idx = words.index(start_tok) + 1
        e_idx = words.index(end_tok, s_idx)
        return " ".join(tok.lower() for tok in words[s_idx:e_idx])
    except ValueError:
        return ""


def _extract_plain_and_ordered_pair(words: Sequence[str]) -> tuple[str, tuple[str, str, str]]:
    """Return normalized plain sentence plus (plain_sentence, head_span, tail_span) key."""
    plain = " ".join(tok.lower() for tok in words if tok not in MARKER_TOKENS)
    head = _extract_span(words, "[E1]", "[/E1]")
    tail = _extract_span(words, "[E2]", "[/E2]")
    return plain, (plain, head, tail)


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
    is_clean_val: bool = True
    is_entity_pair_clean: bool = True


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
            raise PermissionError(
                f"Data access violation: task {task_id} classes requested during active task {self.active_task_id}."
            )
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

    def get_val_split(self, task_id: int, *, clean_only: bool = False) -> list[TrackBSample]:
        if int(task_id) != self.active_task_id:
            raise PermissionError(
                f"Data access violation: cannot read val split of task {task_id} while active task is {self.active_task_id}."
            )
        rows = self._val[int(task_id)]
        return [r for r in rows if (not clean_only or r.is_clean_val)]

    def get_eval_test_split(
        self,
        task_id: int,
        *,
        clean_only: bool = False,
        eval_protocol: str | None = None,
    ) -> list[TrackBSample]:
        tid = int(task_id)
        if tid < 0 or tid > self.active_task_id:
            raise PermissionError(
                f"Data access violation: evaluator cannot access future task {tid} (active task {self.active_task_id})."
            )
        rows = self._test[tid]
        if eval_protocol is not None:
            if eval_protocol not in EVAL_PROTOCOLS:
                raise ValueError(f"Unsupported eval_protocol '{eval_protocol}'. Expected one of {EVAL_PROTOCOLS}.")
            if eval_protocol == "wave_compatible_raw":
                return list(rows)
            if eval_protocol == "clean_marked_test":
                return [r for r in rows if r.is_clean_test]
            return [r for r in rows if r.is_entity_pair_clean]
        return [r for r in rows if (not clean_only or r.is_clean_test)]


def _split_wave_compatible_relation(
    *,
    dataset: str,
    rname: str,
    rows: list[dict[str, Any]],
    seed: int,
    tacred_test_protocol: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    shuffled = list(rows)
    random.Random(int(seed)).shuffle(shuffled)
    if dataset.lower() == "fewrel":
        return shuffled[:420], shuffled[420:560], shuffled[560:]

    if tacred_test_protocol not in TACRED_TEST_PROTOCOLS:
        raise ValueError(f"Unsupported tacred_test_protocol: {tacred_test_protocol}")
    te_pool: list[dict[str, Any]] = []
    orig_tr_pool: list[dict[str, Any]] = []
    count_te = 0
    count_tr = 0
    fifth = len(shuffled) // 5
    for i, item in enumerate(shuffled):
        take_te = (count_te <= 40) if tacred_test_protocol == "wave_cap41" else (count_te < 40)
        if i < fifth and take_te:
            count_te += 1
            te_pool.append(item)
        else:
            count_tr += 1
            orig_tr_pool.append(item)
            if count_tr >= 320:
                break

    # Deterministic stratified 10% validation carve strictly from current-task training pool
    tr_copy = list(orig_tr_pool)
    random.Random(derive_seed(seed, f"partition:{rname}")).shuffle(tr_copy)
    if len(tr_copy) >= 2:
        n_val = min(len(tr_copy) - 1, max(1, round(0.10 * len(tr_copy))))
        va_pool = tr_copy[:n_val]
        tr_pool = tr_copy[n_val:]
    else:
        va_pool = []
        tr_pool = tr_copy
    return tr_pool, va_pool, te_pool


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
    tacred_test_protocol: str = "wave_cap41",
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
    shuffle_rng = random.Random(int(seed))
    idx_copy = list(range(n_rels))
    shuffle_rng.shuffle(idx_copy)
    ordered_indices = np.argsort(idx_copy).tolist()
    if sorted(ordered_indices) != list(range(n_rels)):
        raise AssertionError("Task ordering lost or duplicated relations.")
    task_rel_indices = [ordered_indices[rels_per_task * t : rels_per_task * (t + 1)] for t in range(int(num_tasks))]

    rel_to_task_and_cid: dict[int, tuple[int, int]] = {}
    class_names: list[str] = []
    cid_counter = 0
    for tid, grp in enumerate(task_rel_indices):
        for orig_idx in grp:
            rel_to_task_and_cid[orig_idx] = (tid, cid_counter)
            class_names.append(id2rel[orig_idx])
            cid_counter += 1

    seed_manifest = build_seed_manifest(int(seed), subset_seed=subset_seed)
    split_seed = int(seed_manifest["subset"])

    staged_rows: list[tuple[int, int, str, list[Any], list[Any], list[Any]]] = []
    train_marked_set: set[str] = set()
    val_marked_set: set[str] = set()
    test_marked_set: set[str] = set()
    train_plain_set: set[str] = set()
    val_plain_set: set[str] = set()
    test_plain_set: set[str] = set()
    train_ep_set: set[tuple[str, str, str]] = set()
    val_ep_set: set[tuple[str, str, str]] = set()
    test_ep_set: set[tuple[str, str, str]] = set()

    marked_to_rels: dict[str, set[str]] = {}
    ep_to_rels: dict[tuple[str, str, str], set[str]] = {}

    requested_shots: dict[str, int | str] = {}
    realized_shots: dict[str, int] = {}
    shortages: dict[str, int] = {}
    val_counts: dict[str, int] = {}
    test_counts_raw: dict[str, int] = {}

    for orig_idx, rname in enumerate(id2rel):
        tid, cont_cid = rel_to_task_and_cid[orig_idx]
        tr_pool, va_pool, te_pool = _split_wave_compatible_relation(
            dataset=dataset,
            rname=rname,
            rows=raw_data[rname],
            seed=int(seed),
            tacred_test_protocol=tacred_test_protocol,
        )

        if isinstance(train_shot, int):
            tr_rng = random.Random(split_seed + cont_cid)
            tr_idxs = list(range(len(tr_pool)))
            tr_rng.shuffle(tr_idxs)
            keep_n = min(int(train_shot), len(tr_pool))
            requested_shots[rname] = int(train_shot)
            realized_shots[rname] = keep_n
            if keep_n < int(train_shot):
                shortages[rname] = keep_n
            tr_pool = [tr_pool[i] for i in sorted(tr_idxs[:keep_n])]
        else:
            requested_shots[rname] = "full"
            realized_shots[rname] = len(tr_pool)

        if isinstance(val_shot, int) and val_shot >= 0:
            va_pool = va_pool[: min(int(val_shot), len(va_pool))]
        if isinstance(test_shot, int) and test_shot >= 0:
            te_pool = te_pool[: min(int(test_shot), len(te_pool))]

        val_counts[rname] = len(va_pool)
        test_counts_raw[rname] = len(te_pool)

        def _prep(part: list[dict[str, Any]], m_set: set[str], p_set: set[str], ep_set: set[tuple[str, str, str]]) -> list[Any]:
            prepped: list[Any] = []
            for item in part:
                w, txt, e1, e2 = normalize_marker_tokens(item["tokens"])
                plain, ep_key = _extract_plain_and_ordered_pair(w)
                m_set.add(txt)
                p_set.add(plain)
                ep_set.add(ep_key)
                marked_to_rels.setdefault(txt, set()).add(rname)
                ep_to_rels.setdefault(ep_key, set()).add(rname)
                prepped.append((w, txt, e1, e2, ep_key))
            return prepped

        staged_rows.append(
            (
                tid,
                cont_cid,
                rname,
                _prep(tr_pool, train_marked_set, train_plain_set, train_ep_set),
                _prep(va_pool, val_marked_set, val_plain_set, val_ep_set),
                _prep(te_pool, test_marked_set, test_plain_set, test_ep_set),
            )
        )

    train_by_task: dict[int, list[TrackBSample]] = {t: [] for t in range(int(num_tasks))}
    val_by_task: dict[int, list[TrackBSample]] = {t: [] for t in range(int(num_tasks))}
    test_by_task: dict[int, list[TrackBSample]] = {t: [] for t in range(int(num_tasks))}

    removed_clean_val: dict[str, int] = {}
    removed_clean_test: dict[str, int] = {}
    removed_ep_test: dict[str, int] = {}
    remaining_clean_test: dict[str, int] = {}

    for tid, cont_cid, rname, tr_p, va_p, te_p in staged_rows:
        for idx, (w, txt, e1, e2, _) in enumerate(tr_p):
            train_by_task[tid].append(TrackBSample(f"tr_{rname}_{idx}", rname, cont_cid, tid, w, txt, e1, e2, True, True, True))

        rm_val = 0
        for idx, (w, txt, e1, e2, _) in enumerate(va_p):
            c_val = txt not in train_marked_set
            if not c_val:
                rm_val += 1
            val_by_task[tid].append(TrackBSample(f"va_{rname}_{idx}", rname, cont_cid, tid, w, txt, e1, e2, True, c_val, True))
        if rm_val:
            removed_clean_val[rname] = rm_val

        rm_te = 0
        rm_ep = 0
        rem_te = 0
        for idx, (w, txt, e1, e2, ep_key) in enumerate(te_p):
            c_te = txt not in train_marked_set
            ep_clean = ep_key not in train_ep_set
            if not c_te:
                rm_te += 1
            else:
                rem_te += 1
            if not ep_clean:
                rm_ep += 1
            test_by_task[tid].append(
                TrackBSample(f"te_{rname}_{idx}", rname, cont_cid, tid, w, txt, e1, e2, c_te, True, ep_clean)
            )
        if rm_te:
            removed_clean_test[rname] = rm_te
        if rm_ep:
            removed_ep_test[rname] = rm_ep
        remaining_clean_test[rname] = rem_te

    conflicting_marked = [sorted(rels) for rels in marked_to_rels.values() if len(rels) > 1]
    conflicting_ep = [sorted(rels) for rels in ep_to_rels.values() if len(rels) > 1]
    remaining_test_ep_overlap_after_clean = sum(
        1 for t in range(int(num_tasks)) for s in test_by_task[t] if s.is_clean_test and (not s.is_entity_pair_clean)
    )

    leakage_report = {
        "exact_marked_overlap": {
            "train_val": len(train_marked_set & val_marked_set),
            "train_test": len(train_marked_set & test_marked_set),
            "val_test": len(val_marked_set & test_marked_set),
        },
        "normalized_sentence_overlap": {
            "train_val": len(train_plain_set & val_plain_set),
            "train_test": len(train_plain_set & test_plain_set),
            "val_test": len(val_plain_set & test_plain_set),
        },
        "normalized_sentence_plus_ordered_entity_pair_overlap": {
            "train_val": len(train_ep_set & val_ep_set),
            "train_test": len(train_ep_set & test_ep_set),
            "val_test": len(val_ep_set & test_ep_set),
        },
        "conflicting_relation_annotations": {
            "exact_marked_conflict_count": len(conflicting_marked),
            "entity_pair_conflict_count": len(conflicting_ep),
            "sample_conflicts_entity_pair": conflicting_ep[:10],
        },
        "removed_counts": {
            "clean_val_total": sum(removed_clean_val.values()),
            "clean_val_per_class": removed_clean_val,
            "clean_marked_test_total": sum(removed_clean_test.values()),
            "clean_marked_test_per_class": removed_clean_test,
            "entity_pair_test_total": sum(removed_ep_test.values()),
            "entity_pair_test_per_class": removed_ep_test,
        },
        "remaining_clean_marked_test_total": sum(remaining_clean_test.values()),
        "remaining_clean_marked_test_min_per_class": min(remaining_clean_test.values()) if remaining_clean_test else 0,
        "remaining_ep_overlap_inside_clean_marked_test": remaining_test_ep_overlap_after_clean,
    }

    fp_data = hashlib.sha256(
        f"{data_p.name}:{seed}:{split_seed}:{train_shot}:{tacred_test_protocol}".encode("ascii")
    ).hexdigest()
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
        metadata={
            "seed": int(seed),
            "subset_seed": split_seed,
            "seed_manifest": seed_manifest,
            "tacred_test_protocol": tacred_test_protocol,
            "requested_shots": requested_shots,
            "realized_shots": realized_shots,
            "shortages": shortages,
            "val_counts": val_counts,
            "test_counts_raw": test_counts_raw,
            "leakage_report": leakage_report,
        },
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
                    target.append(TrackBSample(f"{split_name}_{cid}_{i}", rname, cid, tid, w, txt, e1, e2, True, True, True))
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
        metadata={"seed_manifest": build_seed_manifest(int(seed))},
    )
