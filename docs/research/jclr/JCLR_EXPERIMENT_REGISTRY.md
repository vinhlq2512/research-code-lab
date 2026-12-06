# JCLR-CRE — Isolated Track B Experiment Registry

- **Machine-readable registry:** [experiments/jclr_registry.yaml](../../../experiments/jclr_registry.yaml)
- **Track A preservation:** [experiments/registry.yaml](../../../experiments/registry.yaml) (`E001–E018`, `M9.0–M9.8`) remains **100% untouched**.
- **Locked Seeds (`ADR-004`):** Dev `2021`; Final Evaluation `[2121, 2221, 2321, 2421, 2521]`.

| ID | Variant / Smoke | Generator / Solver | Coupled JS ($\gamma$) | Sequence Len | Config YAML | Execution Status |
|---|---|---|---|---:|---|---|
| **`JCLR-I01`** | 3-task CPU synthetic | `C0–C9` | Mix | `32` | `test_resume.py` fixture | `PASS` (offline CPU) |
| **`JCLR-I02`** | FewRel 100-shot `T1/T2` real smoke | `C4/C2/C5/C3/C1/C0` | `0.1/0.0` | `256` | `jclr_c4_fewrel_100shot_seed2021.yaml` | `VERIFIED (INCONCLUSIVE: C4=80.40% == C2=80.40%, C0=60.98%)` |
| **`JCLR-I03`** | Colab T4 VRAM/wall-time smoke | `paired_conditional` | `0.1` | `256` | `jclr_c4_fewrel_100shot_seed2021.yaml` | `PASS (PeakResv 1.59 GiB << 14 GiB, 211–243s)` |
| **`JCLR-I02B-DIAG`** | `p=128` / `orthonormal` / `identity-q` + `gamma in {0.5, 1.0}` (`T1/T2`) | `C4/C2/C5` | `0.1/0.5/1.0` | `256` | [jclr_i02b_diag_seed2021.ipynb](../../../notebooks/jclr_i02b_diag_seed2021.ipynb) | `DONE (IDQ 88.93%/88.53%, Gap 5.3–5.6%; PCA128_G05 C4=82.32%≈C5=82.14%)` |
| **`JCLR-I02C-HIGHPERF`** | Relation-level routing (`relation_logsumexp`) + `tau_js=3.0` + `C8` Ridge (`ORTH256` & `IDQ`) | `C2/C4/C5/C8` | `0.0/0.1/0.5` | `256` | [jclr_i02c_high_perf_seed2021.ipynb](../../../notebooks/jclr_i02c_high_perf_seed2021.ipynb) | `DONE (ORTH256_REL_C2 89.38%, Route 93.26%, Fgt 7.41%; ORTH256_REL_T3_C4 89.33%, NLL 0.4072)` |
| **`JCLR-PHASE2-FEWREL-10TASK`** | Full `10-task` `420-shot` (`FP16 AMP` + `ORTH256_REL`) | `C2/C7/C4/C0` | `0.1/0.5/0.0` | `256` | [jclr_phase2_fewrel_10task_seed2021.ipynb](../../../notebooks/jclr_phase2_fewrel_10task_seed2021.ipynb) | `DONE (T3_C4 43.83% > C2 42.47% > C7 41.12% > C0 9.82%; Oracle@10=96.04% vs Route@10=39.38%)` |
| **`JCLR-ROUTER-FIX-ABLATION`** | Router fix (`balanced Stage 4` + `MLP/scale=20` + `pq=256/768` + `C8 Ridge`) | `C4/C2/C8` | `0.5/0.1/0.0` | `256` | [jclr_router_fix_ablation_seed2021.ipynb](../../../notebooks/jclr_router_fix_ablation_seed2021.ipynb) | `DONE (T5=90.18%; T10: C4=82.23%/AIA=88.96%/Route=83.94% > C2=82.04% > C8=76.78%)` |
| **`JCLR-ROUTER-OPT-10TASK`** | Light router opt (`dropout=0.3` + `cosine LR` + `ls=0.05`) + `pq=768/1536` | `C4/C2` | `0.5/0.1` | `256` | [jclr_router_opt_10task_seed2021.ipynb](../../../notebooks/jclr_router_opt_10task_seed2021.ipynb) | `DONE (IDQ1536_C4=84.53%/AIA=90.40%/Fgt=7.61%; IDQ1536_C2=84.52%; ORTH768_C4=83.78%)` |
| **`JCLR-TACRED-10TASK`** | TACRED 10-task Full (`40` rels, `wave_cap41`, `C4/C2/C0`) | `C4/C2/C0` | `0.5/0.1/0.0` | `256` | [jclr_tacred_10task_seed2021.ipynb](../../../notebooks/jclr_tacred_10task_seed2021.ipynb) | `DONE (IDQ1536_C2=77.66%/AIA=81.81% > IDQ1536_C4=77.37% > ORTH768_C4=76.63% >> C0=9.16%)` |
| **`JCLR-TACRED-EP25`** | TACRED 10-task `epochs_prompt=25` ablation | `C2/C4` | `0.1/0.5` | `256` | [jclr_tacred_10task_seed2021.ipynb](../../../notebooks/jclr_tacred_10task_seed2021.ipynb) | `DONE (EP25_C2=77.98%/AIA=82.02%/Fgt=8.89%/Oracle=94.75%; EP25_C4=77.04%/AIA=82.13%)` |
| **`JCLR-MULTISEED-TACRED`** | TACRED 10-task locked 5 seeds `[2121..2521]` (`ep25`, `IDQ1536`) | `C2/C4` | `0.1/0.5` | `256` | [jclr_multiseed_tacred_seed2121_2521.ipynb](../../../notebooks/jclr_multiseed_tacred_seed2121_2521.ipynb) | `DONE (5 seeds: C4=75.98±0.40% / AIA=85.20±1.16%; C2=75.87±0.69% / AIA=85.13±1.04%; Δ=+0.10%, p=0.74)` |
| **`JCLR-MULTISEED-FEWREL`** | FewRel 10-task locked 5 seeds `[2121..2521]` (`420-shot`, `IDQ1536`) | `C2/C4` | `0.1/0.5` | `256` | [jclr_multiseed_fewrel_seed2121_2521.ipynb](../../../notebooks/jclr_multiseed_fewrel_seed2121_2521.ipynb) | `DONE (5 seeds: C4=84.44±0.08% / AIA=90.35±0.74%; C2=84.40±0.15% / AIA=90.39±0.72%; Δ=+0.05%, p=0.52)` |
| **`JCLR-C0`** | No replay | `none` | `0.0` | `256` | `jclr_c0_fewrel_10task_seed2021.yaml` | `CONFIG_READY` (`NOT RUN`) |
| **`JCLR-C1`** | Independent marginal | `independent_marginal` | `0.0` | `256` | `jclr_c1_fewrel_10task_seed2021.yaml` | `CONFIG_READY` (`NOT RUN`) |
| **`JCLR-C2`** | Independent marginal + JS | `independent_marginal` | `0.1` | `256` | `jclr_c2_fewrel_10task_seed2021.yaml` | `CONFIG_READY` (`NOT RUN`) |
| **`JCLR-C3`** | Paired conditional null | `paired_conditional` | `0.0` | `256` | `jclr_c3_fewrel_10task_seed2021.yaml` | `CONFIG_READY` (`NOT RUN`) |
| **`JCLR-C4`** | **Primary JCLR-CRE** | `paired_conditional` | **`0.1`** | `256` | `jclr_c4_fewrel_10task_seed2021.yaml` | `CONFIG_READY` (`NOT RUN`) |
| **`JCLR-C5`** | Shuffled within class + JS | `shuffled_within_class` | `0.1` | `256` | `jclr_c5_fewrel_10task_seed2021.yaml` | `CONFIG_READY` (`NOT RUN`) |
| **`JCLR-C6`** | Shuffled within class null | `shuffled_within_class` | `0.0` | `256` | `jclr_c6_fewrel_10task_seed2021.yaml` | `CONFIG_READY` (`NOT RUN`) |
| **`JCLR-C7`** | Diagonal Gaussian control | `independent_diag` | `0.1` | `256` | `jclr_c7_fewrel_10task_seed2021.yaml` | `CONFIG_READY` (`NOT RUN`) |
| **`JCLR-C8`** | Closed-form Ridge analytic | `analytic_ridge` | N/A | `256` | `jclr_c8_fewrel_10task_seed2021.yaml` | `CONFIG_READY` (`NOT RUN`) |
| **`JCLR-C9`** | Task-pooled independent cov | `task_pooled_independent` | `0.1` | `256` | `jclr_c9_fewrel_10task_seed2021.yaml` | `CONFIG_READY` (`NOT RUN`) |
