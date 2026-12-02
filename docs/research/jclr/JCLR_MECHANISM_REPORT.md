# JCLR-CRE — Mechanism Verification Report (`I02` / `I03` Status: `NOT_RUN_LOCAL`)

- **Date:** `2026-12-02`
- **Local Hardware Policy Constraint:** Host machine has no NVIDIA Tesla T4 GPU (`Colab-Only` policy in [docs/research/README.md](../README.md) forbids real-data runs locally on CPU/MPS).
- **Preconditions Cleared:**
  - `ADR-001`..`ADR-005` reconciled under Owner Decision Option 2 ([JCLR_DECISIONS.md](./JCLR_DECISIONS.md)).
  - Track B manifests (`FewRel` + `TACRED`) and immutable leakage masks generated and audited ([DATA_LEAKAGE_AUDIT.md](./DATA_LEAKAGE_AUDIT.md), [protocol_track_b_manifest.json](./protocol_track_b_manifest.json)).
  - Offline CPU TDD suite (`U01–U19`, `I01` including `C0–C9` end-to-end controls) and Track A regressions verified ([JCLR_TEST_REPORT.md](./JCLR_TEST_REPORT.md)).

---

## 1. Real-Data Mechanism Checks Requiring Colab T4 GPU (`NOT RUN`)

| Gate ID | Target Scope | Current Status | Exact Reproduction Command (Authorized Colab T4 Only) |
|---|---|---|---|
| **`JCLR-I02`** | Real FewRel 100-shot `T1/T2` (`seed=2021`, `bert-base-uncased`, `max_seq_len=256`, `C4` vs `C2/C5/C3`) | **`NOT RUN`** (awaiting Colab T4 execution) | `python experiments/run_jclr_cre.py --config configs/jclr/track_b/jclr_c4_fewrel_100shot_seed2021.yaml --output-dir runs/jclr_i02/C4_T1T2 --max-tasks 2 --device cuda --allow-hub-download` |
| **`JCLR-I03`** | Colab T4 peak allocated/reserved VRAM (`< 14 GiB`), FP16 precision, wall time & checkpoint resume | **`NOT RUN`** (awaiting Colab T4 execution) | Compare `jclr_c4`, `jclr_c2`, `jclr_c5`, `jclr_c3` at `--max-tasks 2` on T4 GPU, then advance to `T1–T3` (`--max-tasks 3`) |

---

## 2. Diagnostic Measurements Required Before Phase 3 Multi-Seed (`[2121..2521]`)

Upon running `I02` / `I03` on Colab T4, inspect and confirm the following artifacts generated automatically by `JCLRTrainer`:
1. **Held-out Current-Task Conditional Prediction (`stages[t].dev_conditional`):** Compare `val_conditional_mse` vs `val_mean_only_mse` and `projection_diag` (`explained_variance_ratio_q/z`, `reconstruction_mse_q/z`, `effective_rank_q/z`).
2. **Cross-Covariance Preservation & PSD Correction (`stages[t].psd_diag`):** Verify condition numbers pre/post shrinkage and `psd_correction_norm` under real 100-shot `1536 -> 64` projections.
3. **Gradient Scope (`U13`):** Confirm synthetic replay batches update `router` (`g_q`) and `classifier` (`g_z`) while keeping `bert-base-uncased` and frozen prompts invariant.
4. **Separate Inference Reporting (`stages[t].eval_stats`):**
   - `route_accuracy`, `oracle_route_accuracy`, `oracle_route_gap`, and `eval_route_classifier_js` across `T2+` (remembering `T1` has `1` route so `JS == 0` identically).
   - Dual protocol outputs: `clean_marked_test` (primary), `wave_compatible_raw` (secondary benchmark compatibility), and `entity_pair_overlap_diagnostic`.
5. **Pairwise Controls (`C4 vs C2`, `C4 vs C5`, `C4 vs C3`):** Retain negative results honestly if `C4` fails to improve route–classifier agreement or accuracy over matched marginals or within-class shuffled pairs.
