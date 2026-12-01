# JCLR-CRE — Track B (10-Task) Benchmark Protocol Lock (Provisional Phase 0)

- **Source precedence:** Explicit user constraints > Locked experimental protocol (`RD-019` for Track A; this document for Track B) > Research specification (pending `CRE_10_Task_Statistics_Latent_Replay_Research.md`) > Proposed defaults.
- **Machine-readable manifest:** [protocol_track_b_manifest.json](./protocol_track_b_manifest.json)
- **Status:** `PROVISIONAL_PENDING_RESEARCHER_REVIEW` (missing `CRE_10_Task_Statistics_Latent_Replay_Research.md`; real benchmark runs remain gated).

---

## 1. Track Isolation Rule

Existing **Track A** (`FewRel 8 tasks × 10 rels × 5-shot`, `TACRED 41 rels × 5-shot`, `data/protocol_v1/`, `configs/dynatree_cre/m7_*..m9_*`) is **100% preserved and unmodified**. All JCLR-CRE 10-task experiments belong to a separate versioned **Track B** configuration family (`configs/jclr/track_b/`).

---

## 2. Verified Dataset Audits (Disk Facts)

### 2.1 FewRel 10-Task (`paper-reproductions/WAVE-CRE/datasets/data_with_marker.json`)
- **Files & SHA-256:**
  - `data_with_marker.json`: `2f781b172761ee1f...` (`80` relations × `700` examples = `56,000` samples)
  - `id2rel.json`: `157dcfe66976f72b...` (`80` Wikidata PIDs)
- **Task geometry:** `10` tasks × `8` distinct relations = `80` relations. Each relation appears in **exactly 1 task**.
- **Full Track B split (`WAVE-CRE/dataloaders/sampler.py:64-67,133-139`):** **`420 train / 140 val / 140 test`** per relation (`33,600` train / `11,200` val / `11,200` test total).
- **Audited duplicate overlap (`seed=2021`):**
  - Exact marked-token string duplicates across partitions: `train ∩ val = 10`, `train ∩ test = 6`, `val ∩ test = 1`.
  - Normalized plain-text duplicates (ignoring `[E11]..[E22]` markers): `train ∩ val = 436`, `train ∩ test = 426`, `val ∩ test = 146`.
  - **Policy:** Keep raw `420/140/140` split unchanged for direct comparability with WAVE-CRE literature, AND expose a separate clean-test flag (excluding the exact marked duplicates from evaluation only) for dual reporting; never mutate `train` silently.
- **100-shot nested subset (`Track B FewRel-100`):** Deterministic nested prefix `100` training samples/relation (`8,000` train total) using a subset seed decoupled from task-order seed (`subset_seed` vs `task_order_seed`), explicitly labeled **not** a published standard benchmark.

### 2.2 TACRED 10-Task (`paper-reproductions/WAVE-CRE/datasets/data_with_marker_tacred.json`)
- **Files & SHA-256:**
  - `data_with_marker_tacred.json`: `9c8a1531b78b4db8...` (`40` positive relations, `min=25`, `max=2,943`, total `16,322` samples; `no_relation` excluded).
  - `id2rel_tacred.json`: `210e28cffc307fad...` (`40` classes).
- **Verified exclusion difference vs Track A (`protocol_v1`):** `data/protocol_v1/tacred/relation_name.txt` contains **`41`** positive relations; the single relation excluded from the 40-class Track B split is **`per:country_of_death` (`person country of death`)**.
- **Audited `WAVE-CRE/dataloaders/sampler.py:140-148` defects (reported, not silently erased):**
  1. `val_dataset` is **empty (`[]`)** in WAVE-CRE's TACRED branch (tuning cannot use an official val split from `WAVE-CRE`'s script without carving one deterministically from `train`).
  2. `test` split checks `count <= 40` before incrementing `count += 1`, yielding **`41` test samples** on `19` high-frequency classes (`total_test = 1,259`, `min=5, max=41` at `seed=2021`) instead of cap `40`.
  3. **`12 / 40` positive relations have `< 100` training samples** (`min=20, max=320, total_train = 7,391` at `seed=2021`). Therefore TACRED "100-shot" is **strictly capped `min(100, N_c)`** and MUST be reported as **TACRED capped-100-shot** (`<100` shortages logged per relation).
  4. `1` exact marked-token overlap `train ∩ test` exists at `seed=2021`.
  5. Evaluation metric is positive-only 40-way classification accuracy / macro-F1 — **not** equivalent to original TACRED micro-F1 including `no_relation`.

---

## 3. Common Training, Seeds, Memory & Data-Access Rules

- **Common Backbone:** `bert-base-uncased` (pinned revision `86b5e0934494bd15c9632b12f734a8a67f723594` matching repo's verified runs) with `StableQueryEncoder` entity-marker pooling (`dq = dz = 1536`, frozen `eval()`). Record marker normalization when loading `[E11]..[E22]` JSON datasets into `[E1]..[/E2]` slots.
- **Seeds:** Debug seed `2021`. Locked main seeds (once approved by researcher): `[2021, 2121, 2221, 2321, 2421]` (`task_order_seed` identical across all compared variants `C0..C9`).
- **Strict Memory Boundary ($M_{\text{raw}}=0, M_{\text{instance\_feature}}=0$):**
  - Permitted across task boundaries: per-relation statistical summaries `(N_c, mu_a, mu_b, regularized joint K_c or Cholesky factors)` + frozen global projection `(U_q, U_z, m_{q0}, m_{z0})` + router/classifier/prompt parameters + metadata schema/version tags.
  - Strictly **forbidden** across task boundaries: raw tokens/sentences, historical sample IDs, per-example hidden caches, residuals, logits, old dev samples, LLM synthetic text, or future-task statistics.
  - Documented honesty note: aggregate covariance/mean banks store non-zero second-order memory (~`5.04 MiB` at `p=64`, ~`20.08 MiB` at `p=128` for 80 classes in fp32) and **do not** constitute a formal differential-privacy guarantee.
- **Strict Data-Access Guard (`U16`):**
  - Training step at task $t$ reads **only** `D_t.train` (and optional carved `D_t.val`, never `test`, never `D_{<t}`, never `D_{>t}`).
  - Evaluator reads seen test partitions `D_{<=t}.test` through an isolated read-only path; evaluation **cannot** update bank stats, weights, training RNG, or drive per-test-set model selection.
  - Primary CIL metric evaluates **over all seen relations $S_t$** using **predicted route** (never oracle `task_id` or task-local output mask; oracle route reported only as a separate diagnostic).
