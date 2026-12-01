# JCLR-CRE — Architecture Decision Records & Conflict Log (Phase 0)

## ADR-001 — Missing Reference Specifications (`BLOCKER` for Real Runs)
- **Observation:** `CRE_10_Task_Statistics_Latent_Replay_Research.md` (`§1.5, §2.4, §3, §4.1, §5, §6`) and `Task-Agnostic Inference Routing.txt` are not present anywhere in `/Users/vinhlq2512/code/research-code-lab` or local workspaces.
- **Decision:** Proceed strictly with **Phase 0 audit/docs** and **test-first minimal numerical/statistical CPU modules (`U01–U11`)** using the self-contained mathematical specification from the Master Prompt, while mapping routing context cleanly to [RD-008](../decisions/RD-008-task-agnostic-hierarchical-soft-routing.md). Keep all real-data/GPU runs (`I02`, `I03`, `Phase 1–4`) blocked until the researcher supplies `CRE_10_Task_Statistics_Latent_Replay_Research.md` or confirms moving forward without it.

## ADR-002 — Preserve Uncommitted M9.8 Results & Existing Track A Baselines
- **Observation:** Repository has 4 uncommitted files from completed `M9.8 / C` Colab analysis (`docs/research/m9/M9_8_COMBINATION.md`, `experiments/registry.yaml`, `workflow/EXPERIMENT_REGISTRY.md`, `workflow/STATUS.md`). Track A covers 8-task × 10-rel 5-shot under `data/protocol_v1/`.
- **Decision:** Leave all Track A files, `registry.yaml` (`E001..E018`, `M9.0..M9.8`), and uncommitted M9.8 changes completely untouched. Place all JCLR-CRE code under `src/dynatree_cre/jclr/`, configs under `configs/jclr/track_b/`, tests under `tests/dynatree_cre/jclr/`, and docs under `docs/research/jclr/`.

## ADR-003 — Track B 10-Task Dataset Discrepancies (`FewRel` & `TACRED`)
- **Verified Disk Facts (`paper-reproductions/WAVE-CRE/`):**
  1. `FewRel` (`data_with_marker.json`, `56,000` samples, `80` relations × `700`) splits `420/140/140` per relation into `10 × 8`. At `seed=2021`, `train ∩ val = 10`, `train ∩ test = 6`, `val ∩ test = 1` exact marked duplicates (and `436 / 426 / 146` normalized plain-text duplicates).
  2. `TACRED` (`data_with_marker_tacred.json`, `16,322` samples, `40` positive relations excluding `no_relation` and excluding `per:country_of_death` present in Track A's 41-class list) has `val_dataset = []`, an off-by-one `count <= 40` bug yielding `41` test examples on 19 classes, and `12/40` relations with `< 100` training samples (`min=20` at `seed=2021`).
- **Owner Decision Needed:**
  - Confirm whether Track B JCLR-CRE should (a) carve deterministic held-out current-task `val` from `TACRED` train (`D_t.train`) for tuning `lambda` / `gamma` while keeping test sets clean, and (b) report **both** WAVE-compatible raw test (`FewRel 140/class`, `TACRED cap41`) and a zero-marked-overlap clean test mask alongside it.
  - Confirm `bert-base-uncased` entity-marker tokenization (`[E1]..[/E2]` vs WAVE's `[E11]..[E22]`) and `max_seq_len` (`256` matching WAVE-CRE vs `128` matching DynaTree-CRE Track A).

## ADR-004 — Seed Schedule & Projection Strategy Conflict Resolution
- **Observation:** Master Prompt proposes `main seeds = [2021, 2121, 2221, 2321, 2421]` while existing repo Track A / `EXPERIMENT_PLAN.md` uses `[2021, 2022, 2023]` (`2021` debug). Also projection allows `T1 train PCA` (`fixed_t1_pca`) vs seeded random orthonormal projection (`seed_orthonormal`).
- **Decision:** Keep `seed = 2021` for Phase 1–2 debug and await explicit owner lock on `5`-seed schedule `[2021, 2121, 2221, 2321, 2421]` for Track B before Phase 3. Support both `fixed_t1_pca` (default) and `orthonormal_random` cleanly behind `FrozenProjection` so both are testable without changing downstream interfaces.

## ADR-005 — Literature Novelty Caution (`WAVE++`, `HiDe-Prompt`, `EoE`, `AGR`, `DPFM`, `SLCA`, `AdaGauss`)
- **Observation:** Only `WAVE-CRE`, `ConPL`, `CPL`, `B0..DT-C4.4`, and `RanPAC` (`IncrementalAnalyticHead`) have local source code audited in this repository. External repositories for `WAVE++`, `HiDe-Prompt`, `EoE`, `AGR`, `DPFM`, `SLCA`, and `FeCAM/AdaGauss` are **not** present locally.
- **Decision:** Never claim world-first novelty or equivalence to unreproduced external methods; tag `WAVE++`, `HiDe-Prompt`, `EoE`, `AGR`, `DPFM`, `SLCA` as needing external code/paper line verification before final thesis novelty claims.
