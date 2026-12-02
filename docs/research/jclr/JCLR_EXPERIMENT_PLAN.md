# JCLR-CRE — Controlled Experiment Plan (`C0–C9` & Stage Gates)

- **Benchmark Family:** `Track B (10-task)` (`FewRel 10×8=80`, `TACRED 10×4=40 positive`), strictly isolated from `Track A` and logged to [experiments/jclr_registry.yaml](../../../experiments/jclr_registry.yaml).
- **Execution Gate:** All real-data GPU runs require prior completion of Gate 0 (`U01–U19`, `I01`, Track B manifest & leakage masks), `ADR-001..005` reconciliation ([JCLR_DECISIONS.md](./JCLR_DECISIONS.md)), `I02` real `T1/T2` FewRel capped-100-shot smoke (`seed=2021`), and `I03` Colab T4 smoke.

---

## 1. Controlled Comparator Matrix (`C0–C9`)

All matched variants (`C0–C6`, `C7–C9`) share identical derived seed manifests, split, frozen `bert-base-uncased` (`max_seq_len = 256`, `rep_dim = 1536`), projected dimension `p_q = p_z` (`64` default, `128` / `orthonormal_random` / `identity` ablations), flat prompt pool/training schedule, `epochs`, optimizer LR, effective batch size, replay count (`samples_per_old_class = 100` debug default), and global seen-relation CIL evaluation across `clean_marked_test` (primary), `wave_compatible_raw` (secondary), and `entity_pair_overlap_diagnostic`.

| ID | Generator | Coupled JS ($\gamma$) | Scientific Purpose & Pairwise Comparison |
|---|---|---|---|
| **`C0`** | None (current-only) | Off (`0.0`) | No-replay lower bound |
| **`C1`** | Independent Gaussian (`Kaa_eff`, `Kbb_eff` from same `K`, `Kab=0`) | Off (`0.0`) | Independent marginal replay reference (WAVE-inspired control on common backbone, not official WAVE reproduction) |
| **`C2`** | Independent Gaussian (`Kaa_eff`, `Kbb_eff` from same `K`, `Kab=0`) | On (`0.1`) | **Critical control (`C4 vs C2`):** isolates coupled JS gain without cross-block covariance |
| **`C3`** | True paired conditional (`mu + L_a eps_a`, `B` Schur complement) | Off (`0.0`) | Additive-loss null control (must match `C1`/`C6` in expectation) |
| **`C4`** | True paired conditional (`mu + L_a eps_a`, `B` Schur complement) | **On (`0.1`)** | **Primary JCLR-CRE** |
| **`C5`** | Same `C4` ephemeral draw set, `b` shuffled **within class** | On (`0.1`) | **Critical pairing control (`C4 vs C5`):** preserves exact draw-set marginals while destroying within-class pairing |
| **`C6`** | Same `C4` ephemeral draw set, `b` shuffled **within class** | Off (`0.0`) | Empirical null sanity check vs `C3` |
| **`C7`** | Independent diagonal / low-rank Gaussian at declared shared byte cap | Specified | **Byte-budget fairness:** tests independent estimator using matched persistent byte capacity |
| **`C8`** | Closed-form Ridge / Analytic classifier from saved moments | N/A | **Analytic reference:** checks whether replay synthesis beats closed-form analytic stats (not claimed identical to full RanPAC) |
| **`C9`** | Task-pooled independent covariance | Specified | WAVE++-inspired covariance-sharing control (not official WAVE++ reproduction) |

---

## 2. Byte-Budget & Memory Fairness Accounting

- `p_q = p_z = 64` ($p = 128$): dense symmetric covariance `128×128` + means `128` in `float32` = `16,512 × 4 = 66,048 bytes/class` $\Rightarrow$ `~5.04 MiB` across `80` classes (`~2.52 MiB` for `40` TACRED classes), excluding projection matrices (`2 × 1536 × 64 × 4 ≈ 0.75 MiB`), prompts, router, classifier weights, and metadata.
- `p_q = p_z = 128` ($p = 256$): `~20.08 MiB` across `80` classes.
- For every run, report **both** `allocated_bytes` (including padded matrices in `C1/C2`) and **`information_bearing_bytes`** (exact non-redundant parameters in `C1/C2/C7`). Keep dense `3072×3072` (`1536×2`) matrices strictly off-GPU; store all statistical banks on CPU.

---

## 3. Staged Progression & Rejection Gates

1. **Phase 1 — `T1/T2` Mechanism Diagnostics (Seed `2021`, debug only):**
   - Measure projection reconstruction / downstream fidelity (`p=64` vs `p=128` vs uncompressed), condition numbers pre/post shrinkage ($\lambda=0.1$ vs Ledoit–Wolf), held-out dev conditional regression MSE ($\hat{b} = \mu_b + B(a-\mu_a)$ vs mean-only $\mu_b$), and out-of-sample cross-correlation vs shuffled null.
   - Tiny `C1–C6` on `T1–T2`: verify `C4` vs `C2` and `C4` vs `C5` directionality. **Stop rule:** if out-of-sample cross-correlation collapses or projection ruins class separability across predeclared `p in {64, 128}`, report negative/inconclusive result instead of piling on extra modules.
2. **Phase 2 — `T1–T3` End-to-End Mechanism Validation:**
   - Full frozen BERT + prompt + router + classifier on real `T1..T3` (Seed `2021`). Report `a_t`, `micro_t`, `R@K` / route accuracy, `oracle_route_gap`, route–classifier JS, ECE, NLL, weight norms, and Colab T4 peak reserved VRAM (`target < 14 GiB`, FP16).
   - **Gate:** `I02` & `I03` pass + clear paired mechanism evidence (`C4 > C2`, `C4 > C5`, `C4 > C3`). If `C4 == C5` or `C4 <= C2`, **reject `H1` for this config**.
3. **Phase 3 — Full 10-Task Evaluation (Only after Phase 2 Pass + Authorization):**
   - Order: `FewRel 100-shot` (`seed=2021` debug only) $\rightarrow$ `FewRel Full (420/140/140)` $\rightarrow$ `TACRED Capped-100 / Full (<=320 minus 10% val / cap-41)` $\rightarrow$ `5` locked evaluation seeds **`[2121, 2221, 2321, 2421, 2521]`** (kept strictly separate from debug seed `2021`) reporting `mean`, `std`, paired deltas `C4-C2`, `C4-C5`, `C4-C3`, uncertainty intervals, and separate literature tables for $M_{\text{raw}}>0$ / external baselines.
4. **Phase 4 — Optional Hierarchical Tree / Transport Extension (Strictly Gated):**
   - Only after Phase 3 supports `C4`: integrate `DynaTree-CRE` hierarchy (`configs` preserved in separate track), and separately test affine transport `b' = M b + h` without conflating the two changes.
