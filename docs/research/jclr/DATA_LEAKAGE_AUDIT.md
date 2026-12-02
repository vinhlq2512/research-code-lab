# JCLR-CRE — Track B Data Leakage & Split Integrity Audit (`seed=2021`)

- **Audited Command Output Source:** `.venv/bin/python` inspection over `paper-reproductions/WAVE-CRE/datasets/{data_with_marker.json, data_with_marker_tacred.json}` via `src/dynatree_cre/jclr/data_track_b.py` (`ADR-003`).
- **Machine-Readable Manifest:** [protocol_track_b_manifest.json](./protocol_track_b_manifest.json)

---

## 1. FewRel 10-Task (`10 × 8 = 80` Relations, `56,000` Samples)

- **Raw WAVE Partition (`420 / 140 / 140`):** `33,600` train / `11,200` val / `11,200` test.
- **Overlap Breakdown (`seed=2021`):**

| Overlap Criterion | `train ∩ val` | `train ∩ test` | `val ∩ test` | Protocol Handling |
|---|---:|---:|---:|---|
| Exact marked text (`[E1]..[/E2]`) | `10` | `6` | `1` | Excluded in primary `clean_marked_test` & `clean_val` masks |
| Normalized plain sentence (markers stripped) | `436` | `426` | `146` | Diagnostic only; **not** all marked as confirmed leakage (often distinct entity pairs in same sentence) |
| Normalized sentence + ordered `(head, tail)` entity pair | `10` | `6` | `1` | Used for `entity_pair_overlap_diagnostic` mask |

- **Conflicting Cross-Relation Annotations:** **`6`** exact marked / entity-pair tuples carry multiple relation labels across classes (`['P407', 'P495']`, `['P1877', 'P58']`, `['P1001', 'P17']`, `['P17', 'P407']`, `['P276', 'P361']`, `['P364', 'P407']`).
- **Immutable Mask Removal Counts:**
  - `clean_val`: removes **`10`** rows (`P1923: 2`, `P674: 2`, `P495: 1`, `P31: 1`, `P1877: 1`, `P460: 1`, `P118: 1`, `P921: 1`).
  - `clean_marked_test` (**Primary Internal JCLR Protocol**): removes **`6`** rows (`P17: 2`, `P1877: 1`, `P102: 1`, `P674: 1`, `P400: 1`), leaving **`11,194`** clean test rows (`min = 138` per class, `0` remaining ordered entity-pair overlap with `train`).

---

## 2. TACRED 10-Task (`10 × 4 = 40` Positive Relations, `16,322` Samples)

- **Vocabulary Audit vs Track A (`41` relations):** Excludes `no_relation` and excludes **`per:country_of_death`**.
- **Test Split Audit (`wave_cap41` vs `corrected_cap40`):**
  - Preserved `wave_cap41` (`count <= 40` behavior from `WAVE-CRE/dataloaders/sampler.py:141`) produces **`1,259`** test samples (`19/40` classes at `41`, `min = 5`).
  - Separate `corrected_cap40` manifest (`count < 40`) produces **`1,240`** test samples (`max = 40`).
- **Stratified `10%` Current-Train Validation Carve (`ADR-003.2`):**
  - After carving `10%` stratified val from each relation's WAVE training pool (`>= 1` train sample kept, nonempty val when `N_c >= 2`):
    - **Full regime:** **`6,651`** train (`min = 18`, `max = 288`), **`740`** val (`min = 2` per class).
    - **Capped 100-shot regime:** **`14 / 40`** relations have fewer than `100` realized training samples (`min = 18`); zero oversampling is applied.
  - *Protocol Notice:* Carving `10%` val modifies WAVE's zero-val training counts (`7,391 -> 6,651`); adapted TACRED runs are therefore **not** exact reproductions of WAVE's zero-val training set.
- **Overlap Breakdown (`seed=2021`, Full Regime):**

| Overlap Criterion | `train ∩ val` | `train ∩ test` | `val ∩ test` | Protocol Handling |
|---|---:|---:|---:|---|
| Exact marked text (`[E1]..[/E2]`) | `0` | `1` (`org:founded`) | `0` | Excluded in `clean_marked_test` (`1,258` rows remain, `min = 5`) |
| Normalized plain sentence | `180` | `347` | `60` | Diagnostic only |
| Normalized sentence + ordered `(head, tail)` entity pair | `8` | `30` | `3` | Excluded in `entity_pair_overlap_diagnostic` (`31` total test rows removed across `18` classes; `30` remain inside `clean_marked_test`) |

- **Conflicting Cross-Relation Entity-Pair Annotations:** **`10`** instances (`0` exact marked conflicts; `10` ordered entity-pair conflicts across pairs such as `per:cities_of_residence` / `per:city_of_death`, `per:children` / `per:other_family`, `per:children` / `per:parents`, `org:city_of_headquarters` / `org:stateorprovince_of_headquarters`).
