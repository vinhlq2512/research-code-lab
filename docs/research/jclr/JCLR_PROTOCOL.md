# JCLR-CRE — Locked Track B (10-Task) Benchmark Protocol

- **Source precedence:** Explicit user constraints (`Owner Decision 2026-12-01`) > Locked Track B Protocol (this document) > Replacement Research Specs (`docs/research/jclr/references/`) > Proposed engineering defaults.
- **Machine-readable manifest:** [protocol_track_b_manifest.json](./protocol_track_b_manifest.json)
- **Leakage audit report:** [DATA_LEAKAGE_AUDIT.md](./DATA_LEAKAGE_AUDIT.md)
- **Status:** `LOCKED_FOR_CPU_AND_I02_SMOKE` (multi-seed Phase 3 remains gated on Phase 1–2 `C4 vs C2/C5/C3` verification).

---

## 1. Track Isolation Rule

Existing **Track A** (`FewRel 8×10 5-shot`, `TACRED 41-rel 5-shot`, `data/protocol_v1/`, `configs/dynatree_cre/`, `experiments/registry.yaml`) is **100% preserved untouched**. All JCLR-CRE 10-task configs live under `configs/jclr/track_b/` and log strictly into [experiments/jclr_registry.yaml](../../../experiments/jclr_registry.yaml).

---

## 2. Locked Benchmark Splits & Mask Protocols

### 2.1 FewRel 10-Task (`10 × 8 = 80` relations)
- **Source:** `paper-reproductions/WAVE-CRE/datasets/data_with_marker.json` (`80 × 700 = 56,000`), `id2rel.json` (`80`).
- **Partition (`seed=2021`):** `420 train / 140 val / 140 test` per relation (`33,600 / 11,200 / 11,200`).
- **Nested 100-shot subset:** Deterministic `100` samples/relation (`8,000` train total) controlled by independent `subset` RNG stream (explicitly labeled *not* a published standard 10-task benchmark).
- **Three Immutable Pre-Training Evaluation Protocols:**
  1. `clean_marked_test` (**Primary internal protocol**): keeps test examples whose exact marked string does not appear in `train`.
  2. `wave_compatible_raw` (**Secondary benchmark parity protocol**): retains all `140` WAVE raw test examples per relation.
  3. `entity_pair_overlap_diagnostic`: excludes test examples matching any normalized `(plain_sentence, ordered_head, ordered_tail)` tuple in `train`.
- **Clean Validation Mask (`is_clean_val`):** Excludes exact marked overlap with `train`. Normalized sentence-only duplicates are tracked as diagnostics without inflating confirmed leakage claims.

### 2.2 TACRED 10-Task (`10 × 4 = 40` positive relations, `no_relation` excluded)
- **Source:** `paper-reproductions/WAVE-CRE/datasets/data_with_marker_tacred.json` (`40` positive relations, `16,322` total), `id2rel_tacred.json` (`40`, explicitly excluding `per:country_of_death` relative to Track A's `41`-class list).
- **Test Split Protocol:**
  - `wave_cap41` (**Default WAVE-compatible split**): faithfully preserves `WAVE-CRE/dataloaders/sampler.py:141` (`count <= 40`), producing `41` test rows on `19` high-frequency classes (`1,259` test total at `seed=2021`).
  - `corrected_cap40`: available only under an explicit distinct `tacred_test_protocol="corrected_cap40"` manifest ID; never mixed with `wave_cap41`.
- **Current-Task Stratified 10% Validation Carve:**
  - Deterministic `10%` stratified carve strictly from each class's remaining training pool (`>= 1` train example preserved per class, nonempty val whenever `N_c >= 2`). Never retained or read after task $t$.
  - Explicitly documented deviation from WAVE's empty `val_dataset = []`: adapted TACRED runs are **not** exact reproductions of WAVE's zero-val split.
- **Training Regimes:**
  - `full`: all remaining train examples after the `10%` val carve.
  - `capped_100`: `min(100, available_train)` with **zero oversampling**, recording requested vs realized counts (`12/40` relations fall below `100` even pre-carve).
- **Metric Distinction:** Positive-only 40-way CIL accuracy / macro-F1 is explicitly marked non-equivalent to official TACRED micro-F1 including `no_relation`.

---

## 3. Common Backbone, Seeds, Memory & Access Contracts

- **Backbone & Markers:** `bert-base-uncased` (pinned `86b5e0934494bd15c9632b12f734a8a67f723594`), normalized `[E1]..[/E1]`, `[E2]..[/E2]`, **`max_seq_len: 256`**, special tokens resized once before permanent freeze (`dq = dz = 1536`).
- **Locked Seeds:** Dev seed `2021`; 5 final evaluation replicates `[2121, 2221, 2321, 2421, 2521]`. Distinct SHA-256 derived streams govern `task_order`, `partition`, `subset`, `model_init`, `projection_init`, `latent_sampling`, and `pair_shuffling`.
- **Strict Memory Boundary ($M_{\text{raw}}=0, M_{\text{instance\_feature}}=0$):** Only aggregate per-class/task moments, projection parameters, model/prompt weights, and metadata persist across task boundaries (with explicit note that aggregate stats do **not** confer formal differential privacy).
- **Strict Data-Access Guard (`U16`):** Training reads `D_t.train` (+ optional current `D_t.val`) only; evaluator reads seen `D_{<=t}.test` without updating weights, statistics, or training RNG; primary CIL predicts over all seen relations $S_t$ without Task ID.
