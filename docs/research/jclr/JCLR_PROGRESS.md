# JCLR-CRE — Phase 0–CPU Deliverables & Gate Progress Report

- **Date / Base Commit:** `2026-12-02` / `564d476` (`feat/dynatree-cre`)
- **Preserved Workspace State:** Zero modifications to any Track A code, configs, `experiments/registry.yaml`, or M9.8 results (`130cdb6`).

---

## 1. Completed Deliverables Map (`12 / 12` Requested Phase 0–CPU Documents)

1. **Repository Audit Report:** [JCLR_REPOSITORY_AUDIT.md](./JCLR_REPOSITORY_AUDIT.md)
2. **Architecture Decision Records (`ADR-001..005`):** [JCLR_DECISIONS.md](./JCLR_DECISIONS.md)
3. **Locked JCLR Track B Protocol:** [JCLR_PROTOCOL.md](./JCLR_PROTOCOL.md)
4. **Dataset & Split Manifest:** [protocol_track_b_manifest.json](./protocol_track_b_manifest.json)
5. **Data Leakage Audit Report:** [DATA_LEAKAGE_AUDIT.md](./DATA_LEAKAGE_AUDIT.md)
6. **JCLR Implementation Specification:** [JCLR_DESIGN.md](./JCLR_DESIGN.md)
7. **Unit & Integration Test Report:** [JCLR_TEST_REPORT.md](./JCLR_TEST_REPORT.md)
8. **Baseline Compatibility & Experiment Plan:** [BASELINE_COMPATIBILITY.md](./BASELINE_COMPATIBILITY.md) · [JCLR_EXPERIMENT_PLAN.md](./JCLR_EXPERIMENT_PLAN.md)
9. **Literature Novelty Verification Matrix:** [LITERATURE_NOVELTY_MATRIX.md](./LITERATURE_NOVELTY_MATRIX.md)
10. **Mechanism Verification Report (`I02/I03` `NOT_RUN`):** [JCLR_MECHANISM_REPORT.md](./JCLR_MECHANISM_REPORT.md)
11. **Updated Implementation Checklist:** [JCLR_CHECKLIST.md](./JCLR_CHECKLIST.md)
12. **Phase Gate Status & Reference Specs:** This report + [CRE_10_Task_Statistics_Latent_Replay_Research.md](./references/CRE_10_Task_Statistics_Latent_Replay_Research.md) + [Task-Agnostic Inference Routing.txt](./references/Task-Agnostic%20Inference%20Routing.txt) + [JCLR_CRE_Implementation_Agent_Prompt.md](./JCLR_CRE_Implementation_Agent_Prompt.md)

## 2. Key Code, Config & Registry Paths

- **Core Implementation:** `src/dynatree_cre/jclr/{__init__,data_track_b,projection,statistics,memory,sampler,losses,metrics,model,trainer}.py`
- **CLI Entrypoint:** [experiments/run_jclr_cre.py](../../../experiments/run_jclr_cre.py)
- **Isolated Registry:** [experiments/jclr_registry.yaml](../../../experiments/jclr_registry.yaml) · [JCLR_EXPERIMENT_REGISTRY.md](./JCLR_EXPERIMENT_REGISTRY.md)
- **Configs (`12` YAML files, `max_seq_len=256`, `clean_marked_test`):** `configs/jclr/track_b/jclr_c{0..9}_fewrel_10task_seed2021.yaml`, `jclr_c4_fewrel_100shot_seed2021.yaml`, `jclr_c4_tacred_100shot_seed2021.yaml`
- **Test Suite (`16` JCLR tests):** `tests/dynatree_cre/jclr/test_{statistics,sampler,losses,protocol,inference,resume}.py`

## 3. Verified Commands & Results

- `.venv/bin/pytest tests/dynatree_cre/jclr -v` -> **`16 passed in 3.95s`** (`U01–U19`, `I01`, `C0–C9`, `ADR-003/004`).
- `.venv/bin/pytest tests/dynatree_cre -q` -> **`109 passed in 14.06s`** (`93` Track A + `16` JCLR tests).
- `.venv/bin/python experiments/run_jclr_cre.py --help` -> exited `0`.

## 4. Phase Gate Status & Remaining Blockers

- **Phase 0 & CPU (`U01–U19`, `I01`):** **`PASS`** (`16` JCLR tests + `93` Track A tests).
- **Phase 1 / `I02` & `I03` (Colab T4 `T1/T2` Smoke, `jclr_i02_smoke_results.zip`, `fa05a17...`):**
  - **`I03` Hardware:** **`PASS`** (`peak_alloc=668.7 MiB`, `peak_reserved=1,632.0 MiB`, `0` marker truncations, `210.9s–243.1s`).
  - **`I02` Mechanism Check:** **`PASS EXECUTION / DOWNSTREAM H1 INCONCLUSIVE`** — Held-out `val_conditional_mse` strongly beats mean-only (`-71.7%` at `T1`, `-51.6%` at `T2`), and statistical replay beats `C0` (`80.40%` vs `60.98%`), **but** `C4` (`80.40%`), `C2` (`80.40%`), `C3` (`80.36%`), `C1` (`80.40%`), and `C5` (`80.18%`) are nearly tied (`gamma*JS` = `1.1%` of `align_total`; `EVR_q` drops to `0.3574` at `T2`; `OracleGap = 12.19%`). Full 10-task / multi-seed runs remain **GATED** until projection dimension & router/JS scaling diagnostics are resolved.
- **Phase 1b / `I02-diag` (Colab T4 `11` Runs, `jclr_i02b_diag_results.zip`, `d9d2ca93...`):**
  - Uncompressed `identity` router (`pq=1536, pz=128`) slashes `OracleGap` (`12.19% -> 5.31%–5.63%`) and lifts `T2` Macro from `80.40% -> 88.53%–88.93%` (`RouteAcc=92.14%–92.37%`, `Fgt=8.75%–9.64%`).
  - `ORTH128` exposes severe `T1-PCA` forgetting bias (`Fgt=12.59%`, `RouteAcc=83.97%` vs `PCA128 Fgt=24.91%`, `RouteAcc=78.75%`).
  - However, `H1` (`C4 > C2` and `C4 > C5`) remains **unconfirmed**: at `PCA128 g=0.5`, `C4` (`82.32%`) > `C2` (`81.29%`) but `C4 ≈ C5` (`82.14%`); at `IDQ_PCA128 g=0.1`, `C2` (`88.93%`) >= `C4` (`88.53%`).
- **Phase 1c / `I02c` (Colab T4 `8` Runs, `jclr_i02c_high_perf_results.zip`, `0d8bb025...`):**
  - `ORTH256_REL_C2` (`orthonormal_random 256/256` + `relation_logsumexp`) achieves **`89.38%` `T2` Macro**, **`93.26%` `RouteAcc`**, **`7.41%` `Forgetting`**, `4.55%` `OracleGap`, and `NLL=0.4248` (`+8.98%` over `I02` baseline, `+2.64%` over `ORTH256_TASK_C2`, and `10.5×` smaller memory than `IDQ_PCA128`). `ORTH256_REL_T3_C4` scores **`89.33%`** with best calibration (`NLL=0.4072`, `ECE=0.0270`), tying `C5` (`89.29%`) and `C2` (`89.38%`).
  - Honest thesis verdict on `H1`: Relation-level routing + unbiased orthonormal projection drives the `+8.98%` empirical gain; paired conditional sampling adds `< 0.1%` accuracy over independent marginal replay while marginally improving NLL/ECE.
- **Phase 2 / 10-Task FewRel `420-shot` (`jclr_10task_fewrel_seed2021_results.zip`, `63145b25...`, `FP16 AMP`):**
  - `ORTH256_REL_T3_C4` leads `JCLR` across 10 tasks (`T10=43.83%`, `AIA=70.96%`, `Fgt=58.06%`, `NLL=2.4510`, `ECE=0.3593`, `InfoMem=40.23 MiB`, `Wall=1972.5s`, `PeakAlloc=1006.1 MiB`), widening its margin over `ORTH256_REL_C2` (`42.47%`, `-1.36%`), `ORTH256_REL_C7` (`41.12%`, `-2.71%`), and `ORTH256_REL_C0` (`9.82%`).
  - **Critical Bottleneck Identified:** `Oracle@10 = 96.04%` proves the prompted classifier (`g_z`) preserves all 80 relations across 10 tasks, whereas `Route@10 = 39.38%` (`Gap@10 = 52.22%`, `T10=98.66%` vs `T1..T9=23.2%–53.6%`, `align_ce_q@10=1.4306` vs `align_ce_z@10=0.0458`). Next gate: **Router Fix Ablation** (1:1 class balancing in Stage 4 + `router_scale=20` / MLP router + `pq=768` + `C8 Ridge`).
- **Phase 2b / Router Fix `T1..T5` (`jclr_router_fix_t5_results.zip`, `c0e4400d...`, `420-shot`):**
  - **`FIX_ORTH768_MLP512_C4` hits `T5 = 90.18%` (`+16.94%` over old `73.24%`), `AIA@5 = 92.78%`, `Route@5 = 91.73%`, `Fgt@5 = 5.43%`, `Gap@5 = 6.79%`, `NLL = 0.5515`, `ECE = 0.0593`** (`FIX_ORTH256_MLP512_C4` hits `88.94%`, `FIX_ORTH256_BAL_COS20` hits `85.49%`, `FIX_ORTH768_RIDGE_C8` hits `87.73%`).
- **Phase 2c / Router Fix Full 10-Task (`jclr_router_fix_10task_results.zip`, `3c109c95...`, `420-shot`, `seed=2021`):**
  - **`FIX_ORTH768_MLP512_C4_T10` jumps from `43.83% -> 82.23%` (`+38.40%`), `AIA = 88.96%`, `Fgt@10 = 10.06%`, `Route@10 = 83.94%`, `Oracle@10 = 96.20%`, `Gap@10 = 13.97%`, `NLL = 1.0710`, `ECE = 0.1169`, `PeakAlloc = 1010.0 MiB`**, surpassing matched `FIX_ORTH768_MLP512_C2_T10` (`82.04%`, `AIA = 88.60%`, `+0.19%` T10 / `+0.36%` AIA) and closed-form `FIX_ORTH768_RIDGE_C8_T10` (`76.78%`, `AIA = 86.07%`).
  - Honest verdict on `H1`: On frozen BERT (`[E1]/[E2]` frozen), the full router-fixed pipeline surpasses `WAVE-CRE` (`~78.7%`) and approaches `WAVE++` (`~82.5%`); `C4` consistently edges `C2` across 9/10 task stages (`+0.36%` AIA), though `C4 − C2` margin (`+0.19%` at `T10`) remains small on a single seed (`2021`).
- **Phase 2d / Light Router Optimization (`jclr_router_opt_10task_results.zip`, `030f54b6...`, `420-shot`, `seed=2021`):**
  - Adding `router_dropout=0.3` + `cosine LR` + `ce_label_smoothing=0.05` lifts `pq=768` (`OPT_ORTH768_DROP03_C4_T10`) from `82.23% -> 83.78%` (`AIA=89.95%`, `Fgt=8.15%`, `ECE=0.0519`, identical `160.5 MiB`), and full-query `pq=1536` (`OPT_IDQ1536_DROP03_C4_T10`) reaches **`84.53%` (`AIA=90.40%`, `Route@10=86.36%`, `Oracle@10=96.27%`, `Fgt=7.61%`, `NLL=0.8619`, `ECE=0.0460`)**, beating both `WAVE-CRE` (`~78.7%`, `+5.83%`) and `WAVE++` (`~82.5%`, `+2.03%`) on `seed=2021` (`OPT_IDQ1536_DROP03_C2_T10` ties closely at `84.52%`, `AIA=90.38%`, `NLL=0.8714`). Next gate: **TACRED 10-task** (`jclr_tacred_10task_seed2021.ipynb`) and 5-seed `[2121..2521]`.
- **Phase 3 / TACRED 10-Task Full (`jclr_tacred_10task_seed2021_results.zip`, `746dccfc...`, `40` positive rels, `wave_cap41`, `seed=2021`):**
  - **`TACRED_IDQ1536_DROP03_C2` leads at `T10 Clean = 77.66%` (`Raw = 77.68%`, `Micro = 77.42%`, `AIA = 81.81%`, `Fgt@10 = 9.27%`, `Route@10 = 79.97%`, `Oracle@10 = 94.04%`, `NLL = 1.1844`, `ECE = 0.0816`, `Indep InfoMem = 185.41 MiB`, `Wall = 18.6m`)**, followed by **`TACRED_IDQ1536_DROP03_C4` (`77.37%`, `AIA = 81.46%`)**, **`TACRED_ORTH768_DROP03_C4` (`76.63%`, `80.2 MiB`)**, and **`TACRED_IDQ1536_C0` (`9.16%`)** (`PeakAlloc = 1681.9 MiB`, `epochs_prompt = 10`).
  - Across both FewRel and TACRED (`seed=2021`), `C2` (`independent_marginal`) matches or slightly beats `C4` (`paired_conditional`) while saving `24.5%` memory; next gate: `epochs_prompt` tuning for TACRED (`25` vs `10`) and 5-seed `[2121..2521]` evaluation (`ADR-004`).
- **Phase 3b / TACRED `epochs_prompt=25` (`jclr_tacred_ep25_10task_results.zip`, `7eb04d90...`, `seed=2021`):**
  - `TACRED_IDQ1536_EP25_DROP03_C2` reaches **`T10 Clean = 77.98%` (`Raw = 78.00%`, `Micro = 77.74%`, `AIA = 82.02%`, `Fgt@10 = 8.89%`, `Oracle@10 = 94.75%`, `Route@10 = 79.81%`, `25.0m`)**, improving `+0.32%` T10, `+0.71%` Oracle, and `-0.38%` forgetting over `ep=10`; `TACRED_IDQ1536_EP25_DROP03_C4` hits **`AIA = 82.13%`** (`T10 = 77.04%`, `Oracle = 93.88%`).
- **Phase 4a / TACRED 5-Seed Locked Evaluation (`jclr_multiseed_tacred_results.zip`, `9165e35b...`, `[2121..2521]`):**
  - `C2`: `T10 Clean = 75.87% ± 0.69%` (`Raw = 75.90% ± 0.67%`, `AIA = 85.13% ± 1.04%`, `Fgt = 10.28% ± 0.62%`, `Route = 77.91% ± 0.54%`, `Oracle = 95.57% ± 1.32%`, `185.4 MiB`).
  - `C4`: `T10 Clean = 75.98% ± 0.40%` (`Raw = 76.00% ± 0.39%`, `AIA = 85.20% ± 1.16%`, `Fgt = 10.15% ± 0.51%`, `Route = 77.86% ± 0.48%`, `Oracle = 95.95% ± 1.11%`, `245.4 MiB`).
  - Paired `C4 − C2`: `+0.10% ± 0.65%` (`t = 0.355, p = 0.7405`, statistically indistinguishable; `C4` exhibits tighter cross-seed `std` `0.40%` vs `0.69%` while `C2` uses `24.5%` less memory). Next gate: **FewRel 5-seed `[2121..2521]`** (`jclr_multiseed_fewrel_seed2121_2521.ipynb`).
- **Phase 4b / FewRel 5-Seed Locked Evaluation (`jclr_multiseed_fewrel_results.zip`, `633aba32...`, `420-shot`, `[2121..2521]`):**
  - `C2`: `T10 Clean = 84.40% ± 0.15%` (`Raw = 84.39% ± 0.14%`, `AIA = 90.39% ± 0.72%`, `Fgt = 7.71% ± 0.27%`, `Route = 85.78% ± 0.33%`, `Oracle = 96.77% ± 0.47%`, `NLL = 0.886 ± 0.011`, `ECE = 0.048 ± 0.004`, `370.8 MiB`).
  - `C4`: `T10 Clean = 84.44% ± 0.08%` (`Raw = 84.44% ± 0.08%`, `AIA = 90.35% ± 0.74%`, `Fgt = 7.71% ± 0.20%`, `Route = 85.90% ± 0.29%`, `Oracle = 96.73% ± 0.45%`, `NLL = 0.885 ± 0.012`, `ECE = 0.051 ± 0.004`, `490.8 MiB`).
  - Both `C4` (`84.44%`) and `C2` (`84.40%`) outperform `WAVE-CRE` (`~78.7%`) and `WAVE++` (`~82.5%`) on every seed (`min = 84.18%`), with paired `C4 − C2 = +0.05% ± 0.15%` (`t = 0.704, p = 0.5202`, `Route` `+0.12%`, `p = 0.089`). **All Track B 5-seed gates complete.**
- **External Literature Line-Level Audit:** `WAVE++`, `HiDe-Prompt`, `SLCA`, `EoE`, `FeCAM`, `AdaGauss` lack local source clones and `AGR` has no indexed public repo; thesis novelty claims remain strictly provisional.
