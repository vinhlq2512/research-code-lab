# JCLR-CRE — Architecture Decision Records & Conflict Log

- **Status:** `PHASE_0_ADRS_RECONCILED_CPU_VERIFIED` (`I02` / `I03` real-data GPU execution remains explicitly gated pending Colab T4 run authorization).

---

## ADR-001 — Reference Specifications Reconciliation (`RESOLVED VIA OWNER OPTION 2`)
- **Initial Observation:** The two external references (`CRE_10_Task_Statistics_Latent_Replay_Research.md`, `Task-Agnostic Inference Routing.txt`) and the saved prompt file (`JCLR_CRE_Implementation_Agent_Prompt.md`) did not exist on disk in Phase 0.
- **Resolution Actions Taken (`2026-12-02`):**
  1. Extracted [JCLR_CRE_Implementation_Agent_Prompt.md](./JCLR_CRE_Implementation_Agent_Prompt.md) verbatim (`40,341` chars) from the recorded user session input.
  2. Under **Owner Decision Option 2**, synthesized [Task-Agnostic Inference Routing.txt](./references/Task-Agnostic%20Inference%20Routing.txt) strictly from verified local DynaTree-CRE / TAPTA specifications ([METHOD_SPEC.md](../methods/dynatree-cre/METHOD_SPEC.md), [MATHEMATICAL_FORMULATION.md](../methods/dynatree-cre/MATHEMATICAL_FORMULATION.md), [RD-008](../decisions/RD-008-task-agnostic-hierarchical-soft-routing.md), [M9_8_COMBINATION.md](../m9/M9_8_COMBINATION.md)).
  3. Under **Owner Decision Option 2**, authored [CRE_10_Task_Statistics_Latent_Replay_Research.md](./references/CRE_10_Task_Statistics_Latent_Replay_Research.md) backed by verified local WAVE-CRE code (`paper-reproductions/WAVE-CRE/`) and primary-source web searches (`WAVE++`, `HiDe-Prompt`, `SLCA`, `EoE`, `AGR`, `FeCAM`, `AdaGauss`).
  4. **Cross-Check Summary Against `§1.5, §2.4, §3, §4.1, §5, §6` & Material Conflicts Resolved:**
     - **Sequence length conflict:** Master Prompt §6 illustrative config showed `max_seq_len: 128` while Track B `ADR-003` + `WAVE-CRE` specify `256`. **Resolved:** Locked `max_seq_len: 256` across all Track B JCLR YAML configs while preserving `128` on untouched Track A configs.
     - **Seed schedule conflict:** Master Prompt §1 proposed `[2021, 2121, 2221, 2321, 2421]` whereas Owner Decision §4 locks `2021` strictly as development seed and `[2121, 2221, 2321, 2421, 2521]` as the 5 final evaluation seeds. **Resolved:** Locked `dev=2021`, `eval=[2121, 2221, 2321, 2421, 2521]`.
     - **TACRED split discrepancy:** Previous `data_track_b.py` approximated TACRED test with `min(40, len//5)` instead of WAVE's verified `count <= 40` (`cap-41`) and lacked FewRel's clean validation mask & entity-pair diagnostic mask. **Resolved:** Reconciled `data_track_b.py` to match WAVE's `cap-41` exact partition rule, stratified 10% current-train TACRED val carve, and FewRel 3 evaluation masks (`wave_compatible_raw`, primary `clean_marked_test`, `entity_pair_overlap_diagnostic`).
     - **Scope honesty:** Because the two reference documents under `references/` were authored as verified replacement documents rather than recovered original drafts, unresolved external line-by-line code checks remain flagged in [LITERATURE_NOVELTY_MATRIX.md](./LITERATURE_NOVELTY_MATRIX.md).
- **Decision Status:** `CLOSED_FOR_PHASE_0_AND_CPU` (real-data `I02`/`I03` still requires Colab T4 execution).

---

## ADR-002 — Preserve Uncommitted / Historical M9.8 Results & Track A Isolation (`APPROVED`)
- **Decision:** All Track A (`FewRel 8×10 5-shot`, `TACRED 41-rel 5-shot`) code, `data/protocol_v1/`, `configs/dynatree_cre/`, `experiments/registry.yaml`, and M9.0–M9.8 artifacts (`130cdb6`) are **100% preserved untouched**.
- **Isolation Layout:**
  - Source: `src/dynatree_cre/jclr/`
  - Configs: `configs/jclr/track_b/`
  - Tests: `tests/dynatree_cre/jclr/`
  - Docs: `docs/research/jclr/`
  - Isolated Experiment Registry: [experiments/jclr_registry.yaml](../../../experiments/jclr_registry.yaml) & [JCLR_EXPERIMENT_REGISTRY.md](./JCLR_EXPERIMENT_REGISTRY.md).

---

## ADR-003 — Track B Dataset & Representation Protocol (`LOCKED`)

### 3.1 FewRel (`10 × 8 = 80` relations)
- Raw partitions preserve `WAVE-CRE/dataloaders/sampler.py`: `420 train / 140 val / 140 test` per relation (`33,600 / 11,200 / 11,200`) and nested `100-shot` subset (`8,000` train).
- Three immutable pre-training test protocols evaluated read-only from precomputed masks (never model-selected):
  1. `clean_marked_test` (**Primary internal JCLR protocol**): excludes test samples whose exact marked string appears in `train`.
  2. `wave_compatible_raw` (**Secondary benchmark compatibility protocol**): preserves all 140/class raw WAVE test samples.
  3. `entity_pair_overlap_diagnostic`: excludes test samples sharing normalized `(plain_sentence, ordered_head_span, ordered_tail_span)` with `train`.
- **Clean Validation Mask:** Excludes exact marked overlap with `train` (`is_clean_val`). Normalized plain-text duplicates are logged separately and **not** conflated with confirmed leakage. Conflicting cross-relation annotations are explicitly audited in [DATA_LEAKAGE_AUDIT.md](./DATA_LEAKAGE_AUDIT.md).

### 3.2 TACRED (`10 × 4 = 40` positive relations, `no_relation` excluded)
- Preserves verified WAVE relation vocabulary (`40` positive relations; explicitly documents exclusion of `per:country_of_death` relative to Track A's `41` relations).
- **Test split:** Default `tacred_test_protocol: "wave_cap41"` replicates `WAVE-CRE/dataloaders/sampler.py:141` (`count <= 40`, yielding `41` test examples on `19` classes, `1,259` total at `seed=2021`). Any corrected `cap-40` run must use `tacred_test_protocol: "corrected_cap40"` with a separate manifest ID.
- **Validation carve:** Deterministic stratified `10%` carved **exclusively from `D_t.train`** (`>=1` train sample kept, nonempty val whenever `N_c >= 2`). Current-task validation is strictly inaccessible after task boundary (`U16`). Note honestly that carving `10%` val modifies original WAVE training sample counts.
- **Training regimes:** `full` (all remaining train after val) and `capped_100` (`min(100, available_train)`, zero oversampling, requested vs realized shot counts logged).

### 3.3 Representation Protocol
- Backbone: `bert-base-uncased` (pinned revision `86b5e0934494bd15c9632b12f734a8a67f723594`).
- Entity markers: normalized `[E1]..[/E1]`, `[E2]..[/E2]` matched to `StableQueryEncoder` (`rep_dim = 1536`, special token embeddings resized before permanent backbone freeze).
- Max sequence length: **`256`** across all Track B comparators (if T4 VRAM becomes constrained, adjust `batch_size` + `grad_accum_steps` uniformly before altering length). Keep Track A `max_seq_len=128` untouched.

---

## ADR-004 — Seeds & Projection Policy (`LOCKED`)
- **Development seed:** `2021` (kept strictly separate from final evaluation replicates).
- **Final evaluation seeds:** `[2121, 2221, 2321, 2421, 2521]`.
- **Independent RNG streams:** Deterministically derived via `derive_seed(base_seed, stream_name)` for `task_order`, `partition`, `subset`, `model_init`, `projection_init`, `latent_sampling`, and `pair_shuffling`.
- **Projection MVP & Diagnostics:** Default `fixed_t1_pca` (`pq=pz=64`), fitted exclusively on `T1` train pairs and permanently frozen/fingerprinted; ablations `fixed_t1_pca` (`128`), `orthonormal_random` (`64`, `128`), `identity` (`1536`). T1-projection bias diagnostics (`explained_variance_ratio`, `reconstruction_mse`, `effective_rank`, validation classifier accuracy) logged automatically per current task without mutating the frozen projection.

---

## ADR-005 — Literature Novelty & External Verification (`LOCKED — NO WORLD-FIRST CLAIM`)
- See full structured verification table in [LITERATURE_NOVELTY_MATRIX.md](./LITERATURE_NOVELTY_MATRIX.md).
- External repositories (`WAVE++`, `HiDe-Prompt`, `SLCA`, `EoE-CRE`, `FeCAM`, `AdaGauss`) and non-open-code publications (`AGR`) retain explicit `[UNVERIFIED_CODE_LINE]` tags where full local source line audits do not yet exist. Thesis-level novelty claims remain strictly provisional until empirical `C4 vs C2/C5/C3` confirmation AND line-level external code inspection are complete.
