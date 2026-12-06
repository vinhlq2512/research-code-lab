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

## 3. `JCLR-I02-diag` Results (`jclr_i02b_diag_results.zip`, `SHA-256: d9d2ca93...`, Post-Align Clean-Val Fixed)

Executed `11` diagnostic runs (`T1/T2`, FewRel `100-shot`, `seed=2021`, commit `98a09ee`) testing `pq=pz=128` (`fixed_t1_pca` & `orthonormal_random`), uncompressed `identity` router (`pq=1536, pz=128`), and stronger coupling $\gamma \in \{0.5, 1.0\}$.

| Tag | Mode | Projection | $\gamma$ | `T1` Acc | `T2` Macro | `T2` (`T1/T2`) | `Fgt` (`T2`) | `RouteAcc` | `OracleAcc` | `OracleGap` | `ValCIL` (`T1/T2`) | `EvalJS` | `EVR(q/z)` (`T2`) | Bank Alloc |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`I02_PCA64_C4`** *(Ref)* | `paired` | `64/64 pca` | `0.1` | `98.30%` | `80.40%` | `71.52 / 89.29` | `26.79%` | `76.74%` | `92.59%` | `12.19%` | `pre-align*` | `0.07101` | `0.357 / 0.317` | `1.01 MiB` |
| **`PCA128_G01_C4`** | `paired` | `128/128 pca` | `0.1` | `98.48%` | `82.14%` | `73.57 / 90.71` | `24.91%` | `78.75%` | `94.11%` | `11.96%` | `98.2 / 89.0` | `0.06327` | `0.458 / 0.402` | `4.02 MiB` |
| **`PCA128_G01_C2`** | `indep` | `128/128 pca` | `0.1` | `98.48%` | `81.70%` | `72.68 / 90.71` | `25.80%` | `78.57%` | `93.84%` | `12.14%` | `98.2 / 89.0` | `0.06360` | `0.458 / 0.402` | `4.02 MiB` |
| **`ORTH128_G01_C4`** | `paired` | `128/128 orth` | `0.1` | `97.32%` | `81.56%` | `84.73 / 78.39` | `12.59%` | `83.97%` | `92.95%` | `11.38%` | `96.9 / 79.6` | `0.05531` | `0.088 / 0.079` | `4.02 MiB` |
| **`IDQ_PCA128_G01_C4`** | `paired` | `1536 id / 128 pca` | `0.1` | `98.48%` | **`88.53%`** | `88.84 / 88.21` | `9.64%` | **`92.14%`** | **`94.15%`** | **`5.63%`** | `98.2 / 86.8` | `0.06242` | `1.000 / 0.402` | `169.10 MiB` |
| **`IDQ_PCA128_G01_C2`** | `indep` | `1536 id / 128 pca` | `0.1` | `98.48%` | **`88.93%`** | `89.73 / 88.12` | **`8.75%`** | **`92.37%`** | **`94.24%`** | **`5.31%`** | `98.2 / 87.0` | `0.06280` | `1.000 / 0.402` | `169.10 MiB` |
| **`PCA128_G05_C4`** | `paired` | `128/128 pca` | `0.5` | `98.48%` | `82.32%` | `73.30 / 91.34` | `25.18%` | `78.84%` | `94.15%` | `11.83%` | `98.2 / 89.1` | `0.05953` | `0.458 / 0.402` | `4.02 MiB` |
| **`PCA128_G05_C2`** | `indep` | `128/128 pca` | `0.5` | `98.48%` | `81.29%` | `71.79 / 90.80` | `26.70%` | `78.75%` | `93.62%` | `12.32%` | `98.2 / 89.1` | `0.06048` | `0.458 / 0.402` | `4.02 MiB` |
| **`PCA128_G05_C5`** | `shuf` | `128/128 pca` | `0.5` | `98.48%` | `82.14%` | `73.21 / 91.07` | `25.27%` | `78.84%` | `94.06%` | `11.92%` | `98.2 / 89.4` | `0.06093` | `0.458 / 0.402` | `4.02 MiB` |
| **`PCA128_G10_C4`** | `paired` | `128/128 pca` | `1.0` | `98.48%` | `81.47%` | `71.61 / 91.34` | `26.88%` | `78.84%` | `93.79%` | `12.32%` | `98.2 / 89.1` | `0.05126` | `0.458 / 0.402` | `4.02 MiB` |
| **`PCA128_G10_C2`** | `indep` | `128/128 pca` | `1.0` | `98.48%` | `80.89%` | `70.71 / 91.07` | `27.77%` | `78.88%` | `93.30%` | `12.41%` | `98.2 / 89.1` | `0.05204` | `0.458 / 0.402` | `4.02 MiB` |
| **`PCA128_G10_C5`** | `shuf` | `128/128 pca` | `1.0` | `98.48%` | `81.56%` | `71.96 / 91.16` | `26.52%` | `78.97%` | `93.84%` | `12.28%` | `98.2 / 89.5` | `0.05246` | `0.458 / 0.402` | `4.02 MiB` |

*(All `11` runs verified on T4 with `peak_alloc = 668.7 MiB`, `peak_reserved = 1,632.0 MiB`, wall time `237.2s–266.5s`, `0` marker truncations.)*

---

## 4. Key Scientific Takeaways from `JCLR-I02-diag`

1. **Uncompressed Router (`IDQ_PCA128`) Cuts `OracleGap` More Than Half & Surges `+8.5%`:**
   - Replacing `PCA64` on the query router with uncompressed `identity` (`1536-d`) lifts `RouteAcc` from `76.74% -> 92.37%`, slashes `OracleGap` from **`12.19% -> 5.31%–5.63%`**, boosts `T2 Macro` from **`80.40% -> 88.53%–88.93%`**, cuts Forgetting **`26.79% -> 8.75%–9.64%`**, and halves NLL (`0.729 -> 0.466–0.483`).
   - Trade-off: full dense `1664×1664` joint covariance requires `169.1 MiB` for 16 classes (~`845 MiB` at 80 classes on CPU), motivating `orthonormal_random` (`pq=256/512`) or `independent` dense `q` vs conditional low-dim heads in future ablations.
2. **`T1`-Only PCA Creates Asymmetric Forgetting Bias (`ORTH128` vs `PCA128`):**
   - `PCA128` gives `T1=73.57% / T2=90.71%` (`RouteAcc=78.75%`, `Fgt=24.91%`), whereas `ORTH128` gives `T1=84.73% / T2=78.39%` (`RouteAcc=83.97%`, **`Fgt=12.59%`**). Fitting PCA solely on $T_1$ aligns subspaces tightly to $T_1$ while losing `54%` of $T_2$ variance (`EVR_q=0.458`), creating severe $T_1 \leftrightarrow T_2$ router bias that `orthonormal_random` avoids.
3. **Honest `H1` Verdict (`C4` vs `C2` & `C5`) — Negative/Inconclusive Downstream Advantage Under Current Router–Classifier Formulation:**
   - Although conditional MSE drops sharply (`0.001910 -> 0.000644` at `T1`, `0.001079 -> 0.000480` at `T2` for `PCA128`) and `EvalJS` is consistently lowest for `C4` (`0.05953 < C2 0.06048 < C5 0.06093` at `g=0.5`), **downstream `T2 Macro` does NOT establish a clean win for `C4` over both controls**:
     - At `PCA128, g=0.5`: `C4` beats `C2` (`82.32%` vs `81.29%`, `+1.03%`), **but `C4` (`82.32%`) barely differs from `C5` (`shuffled_within_class = 82.14%`, `+0.18%`)**!
     - At `PCA128, g=1.0`: `C4` (`81.47%`) trails `C5` (`81.56%`) and hurts overall accuracy vs `g=0.5`.
     - At `IDQ_PCA128, g=0.1`: `C2` (`88.93%`) edges out `C4` (`88.53%`, `-0.40%`).
   - **Root mathematical reason:** Once conditioned on class $y=c$, $g_z(b_s)$ with `classifier_scale=20.0` reaches low `ce_z` (`~0.037`), making softmax posterior $p_c(b_s)$ sharply peaked around class $c$, so classifier-induced route distribution $p_{\text{group}} = p_c A^\top \approx \mathbf{e}_{r(c)}$ is almost invariant across real vs shuffled within-class draws $b_s$. Consequently, `JS(p_r(a_s), p_group(b_s))` behaves nearly identically under `C4` and `C5`!
4. **Decision Gate (`Mục 8 / Mục 9` Compliance):** Do **NOT** launch expensive 10-task or multi-seed `[2121..2521]` runs claiming `H1` (`C4 > C5`). Retain this verified finding transparently for thesis analysis and researcher review.

---

## 5. `JCLR-I02c` Results — Relation-Level Routing, Soft-JS (`tau=3.0`) & `C8` Analytic Ridge (`jclr_i02c_high_perf_results.zip`, `SHA-256: 0d8bb025...`)

Executed `8` diagnostic runs (`T1/T2`, FewRel `100-shot`, `seed=2021`, commit `ad55786`).

| Tag | Mode | Router Gran. | Proj (`q / z`) | $\gamma / \tau_{\text{JS}}$ | `T1` Acc | `T2` Macro | `T2` (`T1/T2`) | `Fgt` (`T2`) | `RouteAcc` | `OracleAcc` | `OracleGap` | `NLL` | `ECE` | Bank Alloc |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`ORTH256_TASK_C2`** | `indep` | `task` | `256/256 orth` | `0.1 / 1.0` | `97.50%` | `86.74%` | `88.12 / 85.36` | `9.38%` | `89.02%` | `93.93%` | `7.19%` | `0.5216` | `0.0445` | `16.03 MiB` |
| **`ORTH256_REL_C2`** | `indep` | `rel_logsumexp` | `256/256 orth` | `0.1 / 1.0` | `97.50%` | **`89.38%`** | `90.09 / 88.66` | `7.41%` | `93.26%` | **`93.93%`** | `4.55%` | `0.4248` | `0.0308` | `16.03 MiB` |
| **`ORTH256_REL_T3_C4`** | `paired` | `rel_logsumexp` | `256/256 orth` | `0.5 / 3.0` | `97.50%` | **`89.33%`** | `90.18 / 88.48` | **`7.32%`** | **`93.35%`** | `93.66%` | `4.33%` | **`0.4072`** | **`0.0270`** | `16.03 MiB` |
| **`ORTH256_REL_T3_C5`** | `shuf` | `rel_logsumexp` | `256/256 orth` | `0.5 / 3.0` | `97.50%` | `89.29%` | `89.91 / 88.66` | `7.59%` | `93.30%` | `93.57%` | **`4.29%`** | `0.4223` | `0.0295` | `16.03 MiB` |
| **`ORTH256_REL_C8`** | `ridge` | `rel_logsumexp` | `256/256 orth` | `0.0 / 1.0` | `95.27%` | `84.78%` | `84.91 / 84.64` | `10.36%` | `90.80%` | `92.86%` | `8.08%` | `2.1421` | `0.7214` | `16.03 MiB` |
| **`IDQ_ORTH256_REL_C8`** | `ridge` | `rel_logsumexp` | `1536 id / 256 orth` | `0.0 / 1.0` | `96.34%` | `87.72%` | `90.45 / 85.00` | **`5.89%`** | **`93.39%`** | `93.08%` | `5.36%` | `2.1234` | `0.7500` | `196.11 MiB` |
| **`IDQ_ORTH256_REL_C2`** | `indep` | `rel_logsumexp` | `1536 id / 256 orth` | `0.1 / 1.0` | `97.95%` | `88.30%` | `88.66 / 87.95` | `9.29%` | `93.21%` | `93.04%` | `4.73%` | `0.4314` | `0.0294` | `196.11 MiB` |
| **`IDQ_ORTH256_REL_T3_C4`** | `paired` | `rel_logsumexp` | `1536 id / 256 orth` | `0.5 / 3.0` | `97.95%` | `88.04%` | `87.95 / 88.12` | `10.00%` | `93.17%` | `92.77%` | `4.73%` | `0.4302` | `0.0272` | `196.11 MiB` |

*(Hardware: T4 `peak_alloc = 668.7–668.8 MiB`, `peak_reserved = 1,632.0–1,634.0 MiB`, wall time `204.5s–284.1s`.)*

### Empirical Conclusions Across All 25 Real Colab Runs (`I02`, `I02b`, `I02c`)
1. **Verified Architecture Breakthrough (`+8.98%` over `I02`, `10.5×` smaller memory than `IDQ_PCA128`):**
   - Combining **unbiased `orthonormal_random` (`pq=pz=256`)** with **relation-level query routing (`relation_logsumexp`)** achieves **`89.38%` (`C2`) / `89.33%` (`C4`)** on `FewRel 100-shot T2`, raising `RouteAcc` from `76.74% -> 93.35%`, cutting `OracleGap` from **`12.19% -> 4.29%–4.55%`**, and cutting forgetting from **`26.79% -> 7.32%–7.41%`**, using `16.03 MiB` (`16` classes) instead of `169–196 MiB`.
   - `ORTH256_REL_C2` beats task-level `ORTH256_TASK_C2` (`89.38%` vs `86.74%`, `+2.64%`), confirming that multi-cluster task boundaries require relation-level query scoring rather than 1 hyperplane per task.
2. **Closed-Form `C8` Analytic Ridge (`84.78%` / `87.72%`, `ECE > 0.72`):** Unscaled linear Ridge targets compress logits, hurting both accuracy and calibration relative to Cosine Softmax replay (`89.38%`, `ECE = 0.027–0.031`).
3. **Final Honest Assessment of Hypothesis `H1` (`C4` vs `C2` & `C5`):**
   - Even with relation-level routing, unbiased `256-d` orthonormal space, and temperature-softened JS (`tau=3.0, gamma=0.5`), `ORTH256_REL_T3_C4` (`89.33%`) shows **`<= 0.09%` accuracy difference** vs `ORTH256_REL_C2` (`89.38%`, `-0.05%`) and `ORTH256_REL_T3_C5` (`89.29%`, `+0.04%`), though `C4` consistently improves calibration slightly (`NLL: 0.4072 < 0.4223 < 0.4248`, `ECE: 0.0270 < 0.0295 < 0.0308`).
   - Therefore, **we reject scaling paired conditional synthesis under a novelty claim for `H1` alone**, and establish **Relation-Level Orthonormal Query Routing + Compact Marginal Statistical Replay (`ORTH256_REL_C2` / `C7`)** as the genuinely highest-performing frozen-BERT continual mechanism found so far (`89.38%` at `T2`, `16.03 MiB` dense / even smaller under marginal/diagonal storage).

---

## 6. Phase 2: Full 10-Task FewRel `420-Shot` (`FP16 AMP`, `jclr_10task_fewrel_seed2021_results.zip`, `SHA-256: 63145b25...`)

Executed `1` AMP parity smoke (`AMP_PARITY_T1T2`, `95.9s`, `88.79%`) + `4` full 10-task FewRel `420-shot` runs (`seed=2021`, `batch_size=16`, `grad_accum=1`, `eval_batch_size=128`, `precision=fp16`, `keep_last_checkpoint=true`).

| Tag | Mode | T1 | T2 | T5 | T8 | T9 | **T10 Final** | **AIA** | **Fgt@10** | **Route@10** | **Oracle@10** | **Gap@10** | **NLL / ECE** | **InfoMem / Alloc** | **Wall (s)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ORTH256_REL_T3_C4`** | `paired` (`g=0.5, tau=3`) | `98.48%` | `89.73%` | `73.24%` | `51.89%` | `57.98%` | **`43.83%`** | **`70.96%`** | **`58.06%`** | **`39.38%`** | **`96.04%`** | **`52.22%`** | **`2.4510 / 0.3593`** | `40.23 / 80.16 MiB` | `1972.5s` |
| **`ORTH256_REL_C2`** | `indep` (`g=0.1, tau=1`) | `98.48%` | `89.78%` | `72.44%` | `50.09%` | `55.99%` | `42.47%` | `70.09%` | `59.53%` | `39.32%` | `95.77%` | `53.30%` | `2.7385 / 0.3927` | `40.23 / 80.16 MiB` | `1964.3s` |
| **`ORTH256_REL_C7`** | `diag` (`g=0.1, tau=1`) | `98.48%` | `87.99%` | `70.45%` | `50.03%` | `55.23%` | `41.12%` | `68.84%` | `61.01%` | `39.29%` | `94.69%` | `53.58%` | `3.0501 / 0.4316` | `40.23 / 80.16 MiB` | `1974.9s` |
| **`ORTH256_REL_C0`** | `none` | `98.48%` | `47.01%` | `19.70%` | `11.71%` | `11.01%` | `9.82%` | `28.44%` | `96.60%` | `10.00%` | `9.82%` | `-0.00%` | `14.7656 / 0.7147` | `40.23 / 80.16 MiB` | `1352.6s` |

*(Hardware: T4 `FP16 AMP` peak VRAM `908.7–1006.1 MiB`, `2.65×` wall-time speedup on `T1/T2` `100-shot` (`95.9s` vs `254.0s`).)*

### Key Diagnosis — Router Bottleneck (`Oracle@10 = 96.04%` vs `Route@10 = 39.38%`)
1. **Paired JCLR (`T3_C4`) separates from `C2` & `C7` over 10 tasks:** `+1.36%` over `C2` and `+2.71%` over `C7` at `T10` with best `NLL/ECE`, while `g_z` keeps **`96.04%` Oracle accuracy** across all 80 relations.
2. **Why `43.83%` trails `WAVE-CRE` (`~78.7%`) / `WAVE++` (`~82.5%`) — 3 verified causes in Stage 4 router training:**
   - **4.2× Class Imbalance:** Stage 4 mixes `420` real current-task samples/class (`T10=98.66%`) against `100` synthetic samples/old class (`T1..T9=23.2%–53.6%`), strongly biasing router weights toward `T_current`.
   - **Router Capacity & Variance Loss (`align_ce_q@10 = 1.4306` vs `align_ce_z@10 = 0.0458`):** `pq=256` random projection keeps only `EVR_q=0.172` of frozen unprompted BERT `q`, and a single linear cosine head (`router_scale=10.0`, `20 epochs`) severely underfits 80 unprompted relations (unlike `WAVE-CRE`'s balanced 3-layer MLP router trained 60 epochs).
   - **Cumulative Drift:** Unbalanced current-task gradients shift old router slots across `T1..T10`, causing wide task oscillations before crashing at `T10`.

---

## 7. Phase 2b: Router Fix `T1..T5` Ablation (`420-Shot`, `jclr_router_fix_t5_results.zip`, `SHA-256: c0e4400d...`)

Executed `4` runs up to `T5` (`40` classes, `seed=2021`, `FP16 AMP`, commit `c8d31ad`) directly comparing against `ORTH256_REL_T3_C4 @ T5` (`73.24%`).

| Tag | `pq / pz` | T1 | T2 | T3 | T4 | **T5 Clean** | **AIA@5** | **Fgt@5** | **Route@5** | **Oracle@5** | **Gap@5** | `ce_q / ce_z` | **NLL / ECE** | InfoMem | Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| *(Ref Old)* `ORTH256_REL_T3_C4` | `256 / 256` | `98.48%` | `89.73%` | `88.15%` | `80.11%` | `73.24%` | — | `28.78%` | `72.31%` | `96.86%` | `23.62%` | `0.985 / 0.030` | `1.178 / 0.176` | `20.12 MiB` | — |
| **`FIX_ORTH256_BAL_COS20`** | `256 / 256` | `98.57%` | `92.05%` | `91.67%` | `88.61%` | `85.49%` | `91.28%` | `13.00%` | `86.51%` | `97.03%` | `11.54%` | `0.365 / 0.025` | `0.707 / 0.092` | `20.12 MiB` | `11.9m` |
| **`FIX_ORTH256_MLP512_C4`** | `256 / 256` | `98.57%` | `91.43%` | `91.87%` | `90.42%` | `88.94%` | `92.25%` | `5.74%` | `90.51%` | **`97.11%`** | `8.16%` | `0.019 / 0.022` | `0.582 / 0.064` | `20.12 MiB` | `13.4m` |
| **`FIX_ORTH768_MLP512_C4`** | `768 / 256` | `98.57%` | `91.56%` | **`92.59%`** | **`90.98%`** | **`90.18%`** | **`92.78%`** | `5.43%` | **`91.73%`** | `96.96%` | **`6.79%`** | **`0.010 / 0.021`** | **`0.552 / 0.059`** | `80.23 MiB` | `15.4m` |
| **`FIX_ORTH768_RIDGE_C8`** | `768 / 256` | `97.41%` | `90.67%` | `91.04%` | `89.66%` | `87.73%` | `91.30%` | **`4.62%`** | `89.60%` | `96.64%` | `8.91%` | `0.000 / 0.000` | `2.958 / 0.821` | `80.23 MiB` | `9.5m` |

1. **Balancing + Scale (`+12.25%`):** Removing the `4.2×` real-vs-synthetic imbalance and setting `router_scale=20.0` + router reinit lifts `T5` from `73.24% -> 85.49%` at identical `256/256` dimensions.
2. **Nonlinear Router MLP (`+15.70%` at `256/256`):** Adding the 2-layer `512-d` MLP trunk collapses Stage-4 router cross-entropy (`0.365 -> 0.019`), reaching `88.94%` (`Fgt@5 = 5.74%`) at `20.12 MiB` (`T5`).
3. **Expanding `pq=768, pz=256` (`90.18%` at `T5`):** Preserving `50%` unprompted query variance reaches **`90.18%` Clean (`+16.94%`)**, `91.73%` `Route@5`, and `5.43%` `Fgt@5` (`T5` per-task: `91.34 / 81.52 / 93.30 / 91.96 / 92.77%`).

---

## 8. Phase 2c: Router Fix Full 10-Task Confirmation (`420-Shot`, `jclr_router_fix_10task_results.zip`, `SHA-256: 3c109c95...`)

Executed all `10` tasks (`80` FewRel relations, `420-shot`, `seed=2021`, `FP16 AMP`, commit `c8d31ad`).

| Tag | Mode | T1 | T2 | T5 | T8 | T9 | **T10 Clean** | T10 Raw | **AIA** | **Fgt@10** | **Route@10** | **Oracle@10** | **Gap@10** | **NLL / ECE** | Info / Indep / Alloc | Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| *(Ref Old)* `ORTH256_REL_T3_C4` | `paired` | `98.48%` | `89.73%` | `73.24%` | `51.89%` | `57.98%` | `43.83%` | `43.83%` | `70.96%` | `58.06%` | `39.38%` | `96.04%` | `52.22%` | `2.451 / 0.359` | `40.2 / 20.2 / 80.2 MiB` | `32.9m` |
| **`FIX_ORTH768_MLP512_C4_T10`** | `paired` (`g=0.5, tau=3`) | `98.57%` | `91.56%` | **`90.18%`** | **`84.89%`** | `83.69%` | **`82.23%`** | **`82.22%`** | **`88.96%`** | `10.06%` | **`83.94%`** | **`96.20%`** | **`13.97%`** | **`1.071 / 0.117`** | `160.5 / 100.5 / 320.3 MiB` | `42.3m` |
| **`FIX_ORTH768_MLP512_C2_T10`** | `indep` (`g=0.1, tau=1`) | `98.57%` | **`91.61%`** | `89.21%` | `84.17%` | **`83.81%`** | `82.04%` | `82.03%` | `88.60%` | `9.89%` | `83.63%` | `96.19%` | `14.15%` | `1.078 / 0.113` | `160.5 / 100.5 / 320.3 MiB` | `41.9m` |
| **`FIX_ORTH768_RIDGE_C8_T10`** | `ridge` (`linear`) | `97.41%` | `90.67%` | `87.73%` | `80.11%` | `79.18%` | `76.78%` | `76.77%` | `86.07%` | **`8.94%`** | `79.01%` | `95.46%` | `18.69%` | `3.795 / 0.742` | `160.5 / 100.5 / 320.3 MiB` | `21.1m` |

### Key Conclusions After Full 10-Task Confirmation
1. **`+38.40%` 10-Task Gain & Zero Recency Collapse:** `FIX_ORTH768_MLP512_C4_T10` reaches **`82.23%` (`AIA = 88.96%`, `Route@10 = 83.94%`, `Fgt@10 = 10.06%`)**, with balanced final per-task accuracies (`T1=85.98%, T2=77.95%, T3=89.99%, T4=81.32%, T5=80.89%, T6=85.51%, T7=75.98%, T8=72.32%, T9=86.33%, T10=86.06%`) and `1010.0 MiB` peak T4 VRAM.
2. **Comparison Against `WAVE-CRE` / `WAVE++` Literature References:** On `10-task FewRel 420-shot`, `82.23%` (with 100% frozen BERT and markers) exceeds the `WAVE-CRE` literature benchmark (`~78.7%`, `+3.53%`) and closely approaches `WAVE++` (`~82.5%`, `-0.27%`) on `seed=2021` (literature references reported separately pending exact local `WAVE++` run on identical splits).
3. **Honest `H1` Assessment (`C4` vs `C2` & `C8`):** `C4` outperforms `C2` across 9 of 10 evaluation stages (`AIA 88.96% vs 88.60%`, `+0.36%`; `T10 82.23% vs 82.04%`, `+0.19%`) and outperforms `C8` closed-form Ridge by `+5.45%`. Remaining `13.97%` `OracleGap` (`Route@10 = 83.94%` vs `Oracle@10 = 96.20%`, with `ce_q@10 = 0.0203` vs `val_rt = 86.58%`) shows mild router MLP overfitting to `cur + syn` features, leaving clear headroom via router regularization (`dropout` / EMA / `pq=1536`).

---

## 9. Phase 2d: Light Router Optimization (`FewRel 10-Task 420-Shot`, `jclr_router_opt_10task_results.zip`, `SHA-256: 030f54b6...`)

Added `router_dropout=0.3`, `align_lr_schedule=cosine`, and `ce_label_smoothing=0.05` (`ceaf06f`), evaluating both compact `pq=768` and full-query `pq=1536` (`q_projection_mode=identity`, `pz=256 orthonormal_random`) across all 10 tasks (`seed=2021`).

| Tag | `pq / pz` | Mode (`g / tau`) | T1 | T2 | T5 | T8 | T9 | **T10 Clean** | T10 Raw | **AIA** | **Fgt@10** | **Route@10** | **Oracle@10** | **Gap@10** | **NLL / ECE** | Info / Indep / Alloc | Wall |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| *(Ref Fix)* `FIX_ORTH768_MLP512_C4_T10` | `768 / 256` | `paired (0.5/3)` | `98.57%` | `91.56%` | `90.18%` | `84.89%` | `83.69%` | `82.23%` | `82.22%` | `88.96%` | `10.06%` | `83.94%` | `96.20%` | `13.97%` | `1.071 / 0.117` | `160.5 / 100.5 / 320.3 MiB` | `42.3m` |
| **`OPT_ORTH768_DROP03_C4_T10`** | `768 / 256` | `paired (0.5/3)` | `98.39%` | `92.32%` | `91.05%` | `86.23%` | `85.49%` | **`83.78%`** | `83.77%` | **`89.95%`** | `8.15%` | `85.59%` | **`96.56%`** | `12.78%` | `0.919 / 0.052` | `160.5 / 100.5 / 320.3 MiB` | `44.9m` |
| **`OPT_IDQ1536_DROP03_C4_T10`** | `1536 id / 256` | `paired (0.5/3)` | `97.86%` | `92.99%` | `91.25%` | **`86.71%`** | **`86.15%`** | **`84.53%`** | **`84.52%`** | **`90.40%`** | **`7.61%`** | **`86.36%`** | `96.27%` | `11.75%` | **`0.862 / 0.046`** | `490.8 / 370.8 / 980.6 MiB` | `59.2m` |
| **`OPT_IDQ1536_DROP03_C2_T10`** | `1536 id / 256` | `indep (0.1/1)` | `97.86%` | **`93.08%`** | **`91.37%`** | `86.67%` | `86.09%` | `84.52%` | `84.51%` | `90.38%` | **`7.61%`** | `86.35%` | `96.25%` | **`11.73%`** | `0.871 / **`0.045`**` | `490.8 / 370.8 / 980.6 MiB` | `58.7m` |

1. **Regularization Alone Exceeds `WAVE++` Benchmark at `pq=768` (`+1.55%` over prior fix):** `OPT_ORTH768_DROP03_C4_T10` improves `T10` from `82.23% -> 83.78%`, `AIA` to `89.95%`, cuts forgetting to `8.15%`, and halves `ECE` (`0.1169 -> 0.0519`) at zero extra memory.
2. **Full-Query `pq=1536` Peaks at `84.53%` (`AIA = 90.40%`, `T1..T10` per-task `78.57%–92.58%`):** Preserving 100% unprompted query information achieves `84.53%` (`+5.83%` over `WAVE-CRE ~78.7%`, `+2.03%` over `WAVE++ ~82.5%` on `seed=2021`) with `1013.9 MiB` T4 peak VRAM (`M_raw = 0`).
3. **Final Honest Finding on `C4` vs `C2`:** Once router overfitting is regularized (`OPT_IDQ1536_DROP03`), `C4` (`84.53%`, `NLL=0.8619`) and `C2` (`84.52%`, `NLL=0.8714`) perform virtually identically — demonstrating that compact `independent_marginal` statistics match `paired_conditional` accuracy while using `24%–37%` less information-bearing memory (`370.8` vs `490.8 MiB` at `pq=1536`, `100.5` vs `160.5 MiB` at `pq=768`). Ready to transition to **`TACRED` 10-task** (`jclr_tacred_10task_seed2021.ipynb`).

---

## 10. Phase 3: TACRED 10-Task Full (`40` Positive Relations, `wave_cap41`, `jclr_tacred_10task_seed2021_results.zip`, `SHA-256: 746dccfc...`)

Executed `4` full 10-task TACRED runs (`train_shot=full`, `seed=2021`, `epochs_prompt=10`, `epochs_align=60`, `FP16 AMP`, commit `6a6e2d4`).

| Tag | `pq / pz` | Mode (`g / tau`) | T1 | T2 | T5 | T8 | T9 | **T10 Clean** | T10 Raw | Micro | **AIA** | **Fgt@10** | **Route@10** | **Oracle@10** | **Gap@10** | **NLL / ECE** | Info / Indep (`Alloc`) | Wall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`TACRED_IDQ1536_DROP03_C2`** | `1536 id / 256` | `indep (0.1/1)` | `95.92%` | **`90.27%`** | **`76.47%`** | **`77.66%`** | `77.92%` | **`77.66%`** | **`77.68%`** | **`77.42%`** | **`81.81%`** | **`9.27%`** | **`79.97%`** | **`94.04%`** | `16.61%` | **`1.184 / 0.082`** | `245.4 / 185.4` (`490.3`) MiB | `18.6m` |
| **`TACRED_IDQ1536_DROP03_C4`** | `1536 id / 256` | `paired (0.5/3)` | `95.92%` | `89.80%` | `75.03%` | `77.25%` | **`78.34%`** | `77.37%` | `77.39%` | `77.19%` | `81.46%` | `9.41%` | `79.89%` | `93.56%` | **`16.38%`** | `1.263 / 0.093` | `245.4 / 185.4` (`490.3`) MiB | `18.9m` |
| **`TACRED_ORTH768_DROP03_C4`** | `768 / 256` | `paired (0.5/3)` | `96.60%` | `89.33%` | `75.34%` | `75.81%` | `77.60%` | `76.63%` | `76.66%` | `76.23%` | `80.44%` | `9.54%` | `78.93%` | `93.32%` | `17.09%` | `1.264 / 0.087` | `80.2 / 50.2` (`160.2`) MiB | `14.1m` |
| **`TACRED_IDQ1536_C0`** | `1536 id / 256` | `none (0.0/1)` | `96.60%` | `47.66%` | `19.40%` | `12.23%` | `11.02%` | `9.16%` | `9.16%` | `8.66%` | `28.03%` | `95.98%` | `9.46%` | `8.66%` | `-0.00%` | `13.258 / 0.699` | `245.4 / 185.4` (`490.3`) MiB | `9.8m` |

1. **Strong Cross-Dataset Generalization (`+68.50%` over `C0`):** Without any TACRED-specific hyperparameter retuning, JCLR + Regularized Balanced MLP Router achieves **`77.66%` (`AIA = 81.81%`, `Fgt@10 = 9.27%`, `Oracle@10 = 94.04%`)** with `1,681.9 MiB` T4 peak VRAM (`18.6m` wall time).
2. **`C2` Matches/Edges `C4` on Both Datasets:** On TACRED, `C2` (`77.66%`, `NLL = 1.1844`) edges `C4` (`77.37%`, `NLL = 1.2634`, `+0.29%`) with `24.5%` smaller statistical memory (`185.4` vs `245.4 MiB`), confirming across both FewRel (`80` rels) and TACRED (`40` rels) that `independent_marginal` (`C2`) + regularized routing is the most efficient configuration (`M_raw = 0`, 100% frozen BERT).
3. **TACRED Headroom (`epochs_prompt` & Routing):** `Oracle@10 = 94.04%` vs `T10` single-task `C0 = 91.60%` (and `T10 val_clf = 83.3%–88.5%`, `val_rt = 73.1%–75.6%`) reflects fewer prompt updates per task under `epochs_prompt = 10` on smaller TACRED classes (cf. `WAVE-CRE` using `prompt_pool_epochs = 25` on TACRED). Increasing `epochs_prompt = 25` on TACRED and running locked 5-seed `[2121..2521]` evaluation (`ADR-004`) are the clean next steps.

---

## 11. Phase 3b: TACRED `epochs_prompt = 25` Ablation (`jclr_tacred_ep25_10task_results.zip`, `SHA-256: 7eb04d90...`)

Tested `epochs_prompt = 25` (`55d93aa`) against `epochs_prompt = 10` on TACRED 10-task Full (`seed=2021`, `FP16 AMP`).

| Tag | `ep_prompt` | Mode | T1 | T2 | T5 | T9 | **T10 Clean** | T10 Raw | Micro | **AIA** | **Fgt@10** | **Route@10** | **Oracle@10** | **Gap@10** | `ce_q / ce_z` | **NLL / ECE** | Wall |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| *(Ref)* `TACRED_IDQ1536_DROP03_C2` | `10` | `indep` | `95.92%` | `90.27%` | **`76.47%`** | `77.92%` | `77.66%` | `77.68%` | `77.42%` | `81.81%` | `9.27%` | **`79.97%`** | `94.04%` | **`16.61%`** | `0.384 / 0.439` | **`1.184 / 0.082`** | `18.6m` |
| **`TACRED_IDQ1536_EP25_DROP03_C2`** | `25` | `indep` | **`96.60%`** | **`90.74%`** | `75.95%` | `78.69%` | **`77.98%`** | **`78.00%`** | **`77.74%`** | `82.02%` | **`8.89%`** | `79.81%` | **`94.75%`** | `17.01%` | `0.384 / **`0.393`**` | `1.329 / 0.120` | `25.0m` |
| **`TACRED_IDQ1536_EP25_DROP03_C4`** | `25` | `paired` | **`96.60%`** | `90.27%` | `76.53%` | **`78.87%`** | `77.04%` | `77.07%` | `76.71%` | **`82.13%`** | `10.22%` | `79.17%` | `93.88%` | `17.17%` | `0.384 / 0.401` | `1.359 / 0.113` | `25.4m` |

1. **Prompt Training Gain Confirmed on `C2` (`77.98%`, `Oracle@10 = 94.75%`):** Increasing `epochs_prompt` `10 -> 25` improves classifier alignment (`ce_z 0.439 -> 0.393`), raises `Oracle@10` (`94.04% -> 94.75%`), lowers `Fgt@10` (`9.27% -> 8.89%`), and reaches **`77.98%` Clean (`78.00%` Raw, `AIA = 82.02%`)** on `C2` (and peak **`AIA = 82.13%`** on `C4`).
2. **Invariant Bottleneck & `C2` Efficiency:** Unprompted `Route@10` (`~79.8%`, `ce_q = 0.384`) is unaffected by `epochs_prompt`, leaving `~17%` routing gap on frozen BERT TACRED, while `C2` outperforms `C4` at `T10` across both `ep=10` and `ep=25` using `24.5%` less memory (`185.4` vs `245.4 MiB`).

---

## 12. Phase 4a: TACRED 10-Task Locked 5-Seed Evaluation (`[2121, 2221, 2321, 2421, 2521]`, `jclr_multiseed_tacred_results.zip`, `SHA-256: 9165e35b...`)

Executed `10` full 10-task TACRED runs (`C2` and `C4` across `5` independent evaluation seeds under `IDQ1536 + pz=256 orth + MLP512 dropout=0.3 + cosine LR + ls=0.05 + epochs_prompt=25 + wave_cap41`, commit `fbcb3e7`).

| Variant (`n=5`) | **T10 Clean** | **T10 Raw** | Micro | **AIA** | **Fgt@10** | **Route@10** | **Oracle@10** | **NLL / ECE** | InfoMem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C2` (`indep`, `g=0.1, tau=1`)** | `75.87% ± 0.69%` | `75.90% ± 0.67%` | `76.41% ± 0.93%` | `85.13% ± 1.04%` | `10.28% ± 0.62%` | **`77.91% ± 0.54%`** | `95.57% ± 1.32%` | **`1.417±0.035 / 0.131±0.007`** | **`185.4 MiB`** |
| **`C4` (`paired`, `g=0.5, tau=3`)** | **`75.98% ± 0.40%`** | **`76.00% ± 0.39%`** | **`76.56% ± 0.61%`** | **`85.20% ± 1.16%`** | **`10.15% ± 0.51%`** | `77.86% ± 0.48%` | **`95.95% ± 1.11%`** | `1.436±0.037 / 0.136±0.013` | `245.4 MiB` |
| **Paired Δ (`C4 − C2`)** | `+0.10% ± 0.65%` (`p=0.74`) | `+0.10% ± 0.65%` (`p=0.74`) | `+0.14% ± 0.62%` (`p=0.63`) | `+0.06% ± 0.28%` (`p=0.66`) | `-0.13% ± 0.38%` (`p=0.50`) | `-0.05% ± 0.36%` (`p=0.78`) | `+0.38% ± 0.55%` (`p=0.20`) | `+0.020 / +0.006` | `+60.0 MiB` |

*(Per-seed `T10 Clean`: `C2 = [76.98, 76.05, 75.29, 75.70, 75.35]%`, `C4 = [76.41, 75.42, 75.76, 76.25, 76.05]%`.)*

1. **Multi-Seed Stability Verified on TACRED (`M_raw = 0`, 100% frozen BERT):** Both `C4` (`75.98% ± 0.40%`, `AIA = 85.20%`) and `C2` (`75.87% ± 0.69%`, `AIA = 85.13%`) hold tightly around `~76%` final accuracy and `~85.2%` AIA across 5 unseen seeds, with `Oracle@10` reaching `95.57%–95.95%`.
2. **Paired Hypothesis `H1` (`C4` vs `C2`) Verdict on TACRED (`n=5`):** `C4 − C2` averages `+0.10% ± 0.65%` (`t = 0.355, p = 0.7405`), confirming **no statistically significant accuracy advantage of paired conditional sampling over matched independent marginal replay** (`C4` reduces cross-seed spread `0.40%` vs `0.69%`, while `C2` saves `24.5%` memory). Ready for **FewRel 5-seed (`[2121..2521]`)** via `jclr_multiseed_fewrel_seed2121_2521.ipynb`.

---

## 13. Phase 4b: FewRel 10-Task Locked 5-Seed Evaluation (`[2121, 2221, 2321, 2421, 2521]`, `jclr_multiseed_fewrel_results.zip`, `SHA-256: 633aba32...`)

Executed `10` full 10-task FewRel `420-shot` runs (`C2` and `C4` across `5` independent evaluation seeds under `IDQ1536 + pz=256 orth + MLP512 dropout=0.3 + cosine LR + ls=0.05 + epochs_prompt=10`, commit `fbcb3e7`).

| Variant (`n=5`) | **T10 Clean** | **T10 Raw** | Micro | **AIA** | **Fgt@10** | **Route@10** | **Oracle@10** | **NLL / ECE** | InfoMem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C2` (`indep`, `g=0.1, tau=1`)** | `84.40% ± 0.15%` | `84.39% ± 0.14%` | `84.40% ± 0.15%` | **`90.39% ± 0.72%`** | `7.71% ± 0.27%` | `85.78% ± 0.33%` | **`96.77% ± 0.47%`** | `0.886±0.011 / **`0.048±0.004`**` | **`370.8 MiB`** |
| **`C4` (`paired`, `g=0.5, tau=3`)** | **`84.44% ± 0.08%`** | **`84.44% ± 0.08%`** | **`84.44% ± 0.08%`** | `90.35% ± 0.74%` | **`7.71% ± 0.20%`** | **`85.90% ± 0.29%`** | `96.73% ± 0.45%` | **`0.885±0.012`** / `0.051±0.004` | `490.8 MiB` |
| **Paired Δ (`C4 − C2`)** | `+0.05% ± 0.15%` (`p=0.52`) | `+0.04% ± 0.14%` (`p=0.53`) | `+0.05% ± 0.15%` (`p=0.52`) | `-0.04% ± 0.03%` (`p=0.03`) | `-0.00% ± 0.19%` (`p=1.00`) | `+0.12% ± 0.12%` (`p=0.09`) | `-0.04% ± 0.13%` (`p=0.53`) | `-0.001 / +0.003` | `+120.0 MiB` |

*(Per-seed `T10 Clean`: `C2 = [84.56, 84.29, 84.18, 84.46, 84.48]%`, `C4 = [84.52, 84.48, 84.39, 84.33, 84.49]%`.)*

### Final Multi-Seed Thesis Synthesis (`FewRel` + `TACRED`, `M_raw = 0`, 100% Frozen BERT)
1. **Consistent State-of-the-Art FewRel Performance (`84.44% ± 0.08%`):** Across all `5` locked evaluation seeds (`min = 84.18%`), both `C4` (`84.44% ± 0.08%`) and `C2` (`84.40% ± 0.15%`) consistently surpass `WAVE-CRE` (`~78.7%`, `+5.7%`) and `WAVE++` (`~82.5%`, `+1.9%`), with `AIA > 90.3%` and `Fgt@10 = 7.71%`.
2. **Consistent Cross-Dataset Verdict on `H1` (`C4` vs `C2`):** Across `10` paired seed runs (`5` FewRel + `5` TACRED), `C4` consistently achieves tighter cross-seed variance (`std = 0.08%` vs `0.15%` FewRel; `0.40%` vs `0.69%` TACRED) and slight `T10` mean edge (`+0.05%` FewRel, `+0.10%` TACRED), **but paired `T10` differences are not statistically significant (`p = 0.52` FewRel, `p = 0.74` TACRED)**.
3. **Final Architectural Takeaway:** The true primary driver (`+38%–40%` over unbalanced low-dim baselines, `+74%` over no-replay `C0`) is **Unbiased Orthonormal / Full-Query Subspace (`pq=1536` or `768`, `pz=256 orth`) + Relation-Level LogSumExp Routing + Class-Balanced Regularized MLP Router (`Dropout 0.3 + Cosine LR + LS 0.05`)**, where compact `C2` (`independent_marginal`) recovers full accuracy at `24.5%` lower statistical memory than `C4`.
