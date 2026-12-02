# JCLR-CRE — Real-Data Mechanism Verification Report (`JCLR-I02` / `JCLR-I03`)

- **Date:** `2026-12-02`
- **Source Bundle:** `jclr_i02_smoke_results.zip` (`SHA-256: fa05a175626793ff5f7c74bd43f054b4a59c7a2c70100dfd343d882d92d21dca`)
- **Commit / Protocol:** `f94aae7` (`feat/dynatree-cre`), FewRel `10-task` (`100-shot` debug subset, `seed=2021`), `--max-tasks 2` (`T1/T2`), `bert-base-uncased` (`86b5e09...`), `max_seq_len=256`, `pq=pz=64` (`fixed_t1_pca`), `fp16` backbone + `fp32/fp64` CPU statistical bank, identical fingerprints across all runs (`dataset=c37e2f13cfcf`, `order=f92005ec9ff0`).
- **Gate Verdict:**
  - **`JCLR-I03` (T4 Hardware Feasibility):** **`PASS`** (`peak_alloc = 668.7 MiB`, `peak_reserved = 1,632.0 MiB` << `14 GiB`, `0` truncated markers, `210.9s–243.1s` wall time).
  - **`JCLR-I02` (Paired vs Marginal Mechanism Signal):** **`MIXED / DOWNSTREAM H1 NOT SUPPORTED AT DEBUG CONFIG`** — Statistical `q -> z` conditional predictability is strong on held-out dev, **but** end-to-end `T2` accuracy shows **zero meaningful gap** between `C4` (`80.40%`), `C2` (`80.40%`), `C3` (`80.36%`), `C1` (`80.40%`), and `C5` (`80.18%`). **Do NOT launch full 10-task or 5-seed `[2121..2521]` runs before addressing the diagnosed bottlenecks below.**

---

## 1. End-to-End `T1 -> T2` Benchmark & Mechanism Table (`n_test = 1,120 / task`, `0` train-test overlap in T1–T2)

| Variant | Mode | $\gamma$ | `T1` Macro | `T2` Macro | `T2` Old (`T1`) | `T2` New (`T2`) | `Fgt` (`T2`) | `RouteAcc` | `OracleAcc` | `OracleGap` | `EvalJS` | `NLL` | `ECE` | Bank Alloc / Info | Peak Resv / Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`C4`** | `paired_conditional` | `0.1` | `98.30%` | `80.40%` | `71.52%` | `89.29%` | `26.79%` | `76.74%` | `92.59%` | `12.19%` | `0.07101` | `0.7294` | `0.0924` | `1.008 / 0.512 MiB` | `1632 MiB / 243.1s` |
| **`C2`** | `independent_marginal` | `0.1` | `98.30%` | `80.40%` | `71.70%` | `89.11%` | `26.61%` | `76.92%` | `92.32%` | `11.92%` | `0.07140` | `0.7194` | `0.0916` | `1.008 / 0.262 MiB` | `1632 MiB / 234.2s` |
| **`C5`** | `shuffled_within_class` | `0.1` | `98.30%` | `80.18%` | `71.34%` | `89.02%` | `26.96%` | `77.05%` | `92.32%` | `12.14%` | `0.07156` | `0.7416` | `0.0946` | `1.008 / 0.512 MiB` | `1632 MiB / 236.1s` |
| **`C3`** | `paired_conditional` | `0.0` | `98.30%` | `80.36%` | `71.43%` | `89.29%` | `26.87%` | `76.61%` | `92.54%` | `12.19%` | `0.07148` | `0.7328` | `0.0928` | `1.008 / 0.512 MiB` | `1632 MiB / 224.9s` |
| **`C1`** | `independent_marginal` | `0.0` | `98.30%` | `80.40%` | `71.61%` | `89.20%` | `26.70%` | `76.92%` | `92.37%` | `11.96%` | `0.07192` | `0.7234` | `0.0918` | `1.008 / 0.262 MiB` | `1632 MiB / 224.6s` |
| **`C0`** | `none` | `0.0` | `98.30%` | `60.98%` | `31.52%` | `90.45%` | `66.79%` | `74.60%` | `63.53%` | `2.54%` | `0.04049` | `3.7965` | `0.2443` | `1.008 MiB` | `1632 MiB / 210.9s` |

- Note on protocols: For Tasks 1–2 at `seed=2021`, `wave_compatible_raw == clean_marked_test == entity_pair_overlap_diagnostic` (`1,120` test samples/task, all `6` exact marked train-test duplicates occur in later tasks `T3..T10`).
- Perfect `T1` invariance verified: all `6` runs are numerically identical after `T1` (`98.30%`, `nll=0.0701`, `ece=0.0078`, `JS=0.00000`).
- Statistical replay vs `C0` (`none`): All statistical replay variants (`C1–C4`) raise `T2` macro accuracy by **`+19.38%` to `+19.42%`** (`80.36%–80.40%` vs `60.98%`) and cut `T1` forgetting from `66.79%` down to `26.61%–26.87%` (`NLL: 3.7965 -> ~0.72`).

---

## 2. Mechanism Diagnostics & Root-Cause Analysis (Honest Negative/Null Signal)

### 2.1 Statistical Conditional Coupling (`q -> z`) IS Strongly Verified Out-of-Sample
On held-out current-task validation (`n = 1,120` per task):
- **`T1` validation:** `val_mean_only_mse = 0.003093` $\rightarrow$ **`val_conditional_mse = 0.000875`** (**`71.7%` MSE reduction**, `3.53×` lower residual error).
- **`T2` validation:** `val_mean_only_mse = 0.001511` $\rightarrow$ **`val_conditional_mse = 0.000732`** (**`51.6%` MSE reduction**, `2.06×` lower residual error).
- **PSD & Shrinkage Stability:** With $N_c = 100 < p = 128$, raw sample covariance is rank-deficient (`cond_pre = 2.34e11` at `T1`, `6.91e10` at `T2`); coherent joint shrinkage ($\lambda = 0.1$) stabilizes all classes cleanly (`cond_post <= 403.8`, `psd_correction_norm = 0.00`).

### 2.2 Why Did Paired Replay (`C4`) NOT Beat Marginal (`C2/C1`) or Additive Loss (`C3`) Yet?
Direct evidence from `metrics.json` exposes three structural causes:

1. **Coupled Objective Weight Collapse (`gamma * JS` is ~`1.1%` of `align_total`):**
   - At `T2`, `C4` alignment loss components are `ce_q = 0.5000`, `ce_z = 0.0660`, and `align_js = 0.12554`. With `gamma = 0.1`, the JS term contributes only `0.01255` out of `1.1491` (`1.1%`), which is drowned out by independent router CE (`ce_q = 0.5000`, `40×` larger). As expected from `U09`, when CE gradients dominate almost totally, `C4` collapses empirically toward `C2`/`C3`/`C1`.
2. **Router Subspace Collapse under `T1`-Only PCA (`EVR_q` drops `0.5638 -> 0.3574`):**
   - `fixed_t1_pca` at `pq=pz=64` retains `56.4% / 60.9%` of variance on `T1` (`erank = 30.3 / 25.1`), but retains only **`35.7% / 31.7%`** on unseen `T2` classes! This discards `~64%` of `T2`'s discriminative query signal before router $g_q(a)$ even sees it, keeping `ce_q` stuck high (`0.500`) and limiting `RouteAcc = 76.74%` while **`OracleAcc = 92.59%` (`OracleGap = 12.19%`)**.
3. **Diagnostic Bug Observed in Pre-Align Validation Accuracy Logging (`trainer.py`):**
   - In `T1`, `val_classifier_acc = 8.66%` because `_dev_conditional_diagnostic` executed right after `fit_t1_projection()` reset the head to `pz=64`, *before* `_align_heads` trained the projected heads (similarly at `T2`, `val_router_acc = 40.80%` was logged before `_align_heads` trained `router`'s newly expanded row). Future revisions should evaluate post-alignment clean-val accuracy cleanly (while strictly keeping `val` inside current task $t$).

---

## 3. Recommended Bounded Diagnostic Experiment Before Phase 2/3

1. Test `pq=pz=128` (`PCA 128`) and/or `identity` (`1536-d` router / `orthonormal_random` control per `ADR-004`) to recover `T2` query EVR above `0.357` and shrink `OracleGap` below `12.19%`.
2. Evaluate stronger coupling $\gamma \in \{0.5, 1.0\}$ (chosen on current-task `val`, never `test`) and/or temperature-scaled router capacity so `gamma * JS` carries real gradient signal relative to `ce_q`.
3. Only if those targeted controls show `C4 > C2` and `C4 > C5` cleanly at `T2/T3` should JCLR proceed toward 10-task Phase 3 evaluation; otherwise retain this honest finding that **paired conditional Gaussian replay adds little beyond matched marginal replay when a simple linear/cosine router separates tasks cleanly**.
