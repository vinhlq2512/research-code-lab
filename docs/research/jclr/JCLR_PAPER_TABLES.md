# JCLR-CRE — Publication Tables (Markdown & LaTeX)

- **Scope & Constraints:** Track B (`10-task` FewRel `10×8=80` & TACRED `10×4=40` positive), `M_raw = 0` (zero stored raw text), 100% frozen `bert-base-uncased` + `[E1]/[E2]` marker embeddings, atomic checkpointing, strict leakage guards (`clean_marked_test` primary, `wave_compatible_raw` secondary, `entity_pair_overlap_diagnostic` tertiary).
- **Locked Evaluation Seeds (`ADR-004`):** `[2121, 2221, 2321, 2421, 2521]` (strictly disjoint from dev seed `2021`).

---

## Table 1: Main 5-Seed Benchmark (`FewRel 420-Shot` & `TACRED wave_cap41`, `mean ± std`)

### Markdown
| Dataset | Method / Variant | $M_{\text{raw}}$ | Frozen PLM + Markers | **T10 Clean (%)** | **T10 Raw (%)** | EP-Clean (%) | **AIA (%)** | **Fgt@10 (%)** | **Route@10 (%)** | **Oracle@10 (%)** | **NLL / ECE** | InfoMem (MiB) |
|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **FewRel** | **`JCLR-C2` (`indep`, `pq=1536, pz=256`)** | `0` | Yes | `84.40 ± 0.15` | `84.39 ± 0.14` | `84.40 ± 0.15` | **`90.39 ± 0.72`** | `7.71 ± 0.27` | `85.78 ± 0.33` | **`96.77 ± 0.47`** | `0.89±0.01 / 0.05±0.00` | **`370.8`** |
| **FewRel** | **`JCLR-C4` (`paired`, `pq=1536, pz=256`)** | `0` | Yes | **`84.44 ± 0.08`** | **`84.44 ± 0.08`** | **`84.44 ± 0.08`** | `90.35 ± 0.74` | **`7.71 ± 0.20`** | **`85.90 ± 0.29`** | `96.73 ± 0.45` | `0.89±0.01 / 0.05±0.00` | `490.8` |
| **FewRel** | Paired $\Delta$ (`C4 − C2`, $n=5$) | — | — | `+0.05 ± 0.15` ($p=0.52$) | `+0.04 ± 0.14` ($p=0.53$) | `+0.05 ± 0.15` | `-0.04 ± 0.03` ($p=0.03$) | `-0.00 ± 0.19` ($p=1.00$) | `+0.12 ± 0.12` ($p=0.09$) | `-0.04 ± 0.13` ($p=0.53$) | `-0.00 / +0.00` | `+120.0` |
| **FewRel** | *WAVE-CRE (AAAI 2025, lit.)* | `0` | No (markers tuned) | — | *`~78.7`* | — | — | — | — | — | — | — |
| **FewRel** | *WAVE++ (Neurocomputing 2026, lit.)* | `0` | No | — | *`~82.5`* | — | — | — | — | — | — | — |
| **TACRED** | **`JCLR-C2` (`indep`, `pq=1536, pz=256`)** | `0` | Yes | `75.87 ± 0.69` | `75.90 ± 0.67` | `75.68 ± 0.74` | `85.13 ± 1.04` | `10.28 ± 0.62` | **`77.91 ± 0.54`** | `95.57 ± 1.32` | **`1.42±0.03 / 0.13±0.01`** | **`185.4`** |
| **TACRED** | **`JCLR-C4` (`paired`, `pq=1536, pz=256`)** | `0` | Yes | **`75.98 ± 0.40`** | **`76.00 ± 0.39`** | **`75.82 ± 0.37`** | **`85.20 ± 1.16`** | **`10.15 ± 0.51`** | `77.86 ± 0.48` | **`95.95 ± 1.11`** | `1.44±0.04 / 0.14±0.01` | `245.4` |
| **TACRED** | Paired $\Delta$ (`C4 − C2`, $n=5$) | — | — | `+0.10 ± 0.65` ($p=0.74$) | `+0.10 ± 0.65` ($p=0.74$) | `+0.14 ± 0.68` | `+0.06 ± 0.28` ($p=0.66$) | `-0.13 ± 0.38` ($p=0.50$) | `-0.05 ± 0.36` ($p=0.78$) | `+0.38 ± 0.55` ($p=0.20$) | `+0.02 / +0.01` | `+60.0` |

### LaTeX (`booktabs`)
```latex
\begin{table*}[t]
\centering
\caption{Track B 10-task continual relation extraction over 5 locked evaluation seeds ($[2121..2521]$, mean $\pm$ std, $M_{\text{raw}}=0$, frozen BERT + markers). Literature comparators (WAVE-CRE, WAVE++) are reported separately as published values.}
\label{tab:jclr_main_5seed}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccccc}
\toprule
Dataset & Variant & T10 Clean (\%) & T10 Raw (\%) & AIA (\%) & Fgt@10 (\%) & Route@10 (\%) & Oracle@10 (\%) & InfoMem (MiB) \\
\midrule
\multirow{5}{*}{FewRel ($10\times 8$)}
  & JCLR-C2 (\texttt{indep}, $p_q=1536, p_z=256$) & $84.40 \pm 0.15$ & $84.39 \pm 0.14$ & $\mathbf{90.39 \pm 0.72}$ & $7.71 \pm 0.27$ & $85.78 \pm 0.33$ & $\mathbf{96.77 \pm 0.47}$ & $\mathbf{370.8}$ \\
  & JCLR-C4 (\texttt{paired}, $p_q=1536, p_z=256$) & $\mathbf{84.44 \pm 0.08}$ & $\mathbf{84.44 \pm 0.08}$ & $90.35 \pm 0.74$ & $\mathbf{7.71 \pm 0.20}$ & $\mathbf{85.90 \pm 0.29}$ & $96.73 \pm 0.45$ & $490.8$ \\
  & Paired $\Delta$ (C4 $-$ C2) & $+0.05 \pm 0.15$ ($p{=}0.52$) & $+0.04 \pm 0.14$ & $-0.04 \pm 0.03$ & $-0.00 \pm 0.19$ & $+0.12 \pm 0.12$ & $-0.04 \pm 0.13$ & $+120.0$ \\
\cmidrule(lr){2-9}
  & WAVE-CRE (AAAI 2025, lit.) & --- & $\sim 78.7$ & --- & --- & --- & --- & --- \\
  & WAVE++ (Neurocomputing 2026, lit.) & --- & $\sim 82.5$ & --- & --- & --- & --- & --- \\
\midrule
\multirow{3}{*}{TACRED ($10\times 4$)}
  & JCLR-C2 (\texttt{indep}, $p_q=1536, p_z=256$) & $75.87 \pm 0.69$ & $75.90 \pm 0.67$ & $85.13 \pm 1.04$ & $10.28 \pm 0.62$ & $\mathbf{77.91 \pm 0.54}$ & $95.57 \pm 1.32$ & $\mathbf{185.4}$ \\
  & JCLR-C4 (\texttt{paired}, $p_q=1536, p_z=256$) & $\mathbf{75.98 \pm 0.40}$ & $\mathbf{76.00 \pm 0.39}$ & $\mathbf{85.20 \pm 1.16}$ & $\mathbf{10.15 \pm 0.51}$ & $77.86 \pm 0.48$ & $\mathbf{95.95 \pm 1.11}$ & $245.4$ \\
  & Paired $\Delta$ (C4 $-$ C2) & $+0.10 \pm 0.65$ ($p{=}0.74$) & $+0.10 \pm 0.65$ & $+0.06 \pm 0.28$ & $-0.13 \pm 0.38$ & $-0.05 \pm 0.36$ & $+0.38 \pm 0.55$ & $+60.0$ \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

---

## Table 2: Architectural & Router Progression on 10-Task FewRel (`seed=2021`, `420-shot`)

### Markdown
| Configuration | `pq / pz` | Router Head / Stage-4 Fixes | **T10 Clean** | **AIA** | **Fgt@10** | **Route@10** | **Oracle@10** | **NLL / ECE** | InfoMem (`Indep`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ORTH256_REL_C0` | `256 / 256` | No replay (`none`) | `9.82%` | `28.44%` | `96.60%` | `10.00%` | `9.82%` | `14.766 / 0.715` | `40.2 MiB` |
| `ORTH256_REL_C7` | `256 / 256` | Diagonal cov, unbalanced, `scale=10` | `41.12%` | `68.84%` | `61.01%` | `39.29%` | `94.69%` | `3.050 / 0.432` | `40.2 MiB` |
| `ORTH256_REL_C2` | `256 / 256` | Marginal cov, unbalanced, `scale=10` | `42.47%` | `70.09%` | `59.53%` | `39.32%` | `95.77%` | `2.739 / 0.393` | `40.2 MiB` |
| `ORTH256_REL_T3_C4` | `256 / 256` | Paired cov, unbalanced, `scale=10` | `43.83%` | `70.96%` | `58.06%` | `39.38%` | `96.04%` | `2.451 / 0.359` | `40.2 MiB` |
| `FIX_ORTH768_RIDGE_C8_T10` | `768 / 256` | Closed-form Ridge (`linear`, `rel_max`) | `76.78%` | `86.07%` | `8.94%` | `79.01%` | `95.46%` | `3.795 / 0.742` | `160.5 MiB` |
| `FIX_ORTH768_MLP512_C2_T10` | `768 / 256` | 1:1 balance + MLP512 + `scale=20` + reinit (`C2`) | `82.04%` | `88.60%` | `9.89%` | `83.63%` | `96.19%` | `1.078 / 0.113` | `100.5 MiB` |
| `FIX_ORTH768_MLP512_C4_T10` | `768 / 256` | 1:1 balance + MLP512 + `scale=20` + reinit (`C4`) | `82.23%` | `88.96%` | `10.06%` | `83.94%` | `96.20%` | `1.071 / 0.117` | `160.5 MiB` |
| `OPT_ORTH768_DROP03_C4_T10` | `768 / 256` | + `dropout=0.3` + `cosine LR` + `ls=0.05` (`C4`) | `83.78%` | `89.95%` | `8.15%` | `85.59%` | **`96.56%`** | `0.919 / 0.052` | `160.5 MiB` |
| **`OPT_IDQ1536_DROP03_C2_T10`** | `1536 id / 256` | Full-query `q` + regularized MLP (`C2`) | `84.52%` | `90.38%` | **`7.61%`** | `86.35%` | `96.25%` | `0.871 / **`0.045`**` | `370.8 MiB` |
| **`OPT_IDQ1536_DROP03_C4_T10`** | `1536 id / 256` | Full-query `q` + regularized MLP (`C4`) | **`84.53%`** | **`90.40%`** | **`7.61%`** | **`86.36%`** | `96.27%` | **`0.862 / 0.046`** | `490.8 MiB` |

### LaTeX (`booktabs`)
```latex
\begin{table}[t]
\centering
\caption{Diagnostic progression on 10-task FewRel 420-shot (dev seed $2021$, clean test). Fixing Stage-4 1:1 class balance, routing capacity, and regularization lifts T10 accuracy from $43.83\%$ to $84.53\%$.}
\label{tab:jclr_fewrel_progression}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
Configuration & $p_q / p_z$ & T10 (\%) & AIA (\%) & Fgt@10 (\%) & Route@10 (\%) & NLL / ECE \\
\midrule
C0 (No replay) & 256 / 256 & 9.82 & 28.44 & 96.60 & 10.00 & 14.77 / 0.715 \\
C7 (Diag, unbalanced) & 256 / 256 & 41.12 & 68.84 & 61.01 & 39.29 & 3.05 / 0.432 \\
C2 (Marginal, unbalanced) & 256 / 256 & 42.47 & 70.09 & 59.53 & 39.32 & 2.74 / 0.393 \\
C4 (Paired, unbalanced) & 256 / 256 & 43.83 & 70.96 & 58.06 & 39.38 & 2.45 / 0.359 \\
\midrule
C8 (Analytic Ridge) & 768 / 256 & 76.78 & 86.07 & 8.94 & 79.01 & 3.80 / 0.742 \\
C2 + Bal + MLP512 & 768 / 256 & 82.04 & 88.60 & 9.89 & 83.63 & 1.08 / 0.113 \\
C4 + Bal + MLP512 & 768 / 256 & 82.23 & 88.96 & 10.06 & 83.94 & 1.07 / 0.117 \\
C4 + Bal + MLP512 + Reg & 768 / 256 & 83.78 & 89.95 & 8.15 & 85.59 & 0.92 / 0.052 \\
\midrule
C2 + Bal + MLP512 + Reg & 1536 / 256 & 84.52 & 90.38 & \textbf{7.61} & 86.35 & 0.87 / \textbf{0.045} \\
C4 + Bal + MLP512 + Reg & 1536 / 256 & \textbf{84.53} & \textbf{90.40} & \textbf{7.61} & \textbf{86.36} & \textbf{0.86} / 0.046 \\
\bottomrule
\end{tabular}%
}
\end{table}
```

---

## Table 3: Component Isolation (`T1..T5` Router Fixes & `T1/T2` Projection/Granularity, `seed=2021`)

| Experiment | Variant / Component | Baseline Acc | Improved Acc | Delta | Mechanism Finding |
|---|---|---:|---:|---:|---|
| `I02b` (`T1/T2`, 100-shot) | `T1-PCA 128` $\rightarrow$ `Orthonormal 128` (`C4`) | `Fgt 24.91%` | `Fgt 12.59%` | `-12.32%` Fgt | `T1-PCA` induces severe $T_1 \leftrightarrow T_2$ router bias; orthonormal projection eliminates it |
| `I02c` (`T1/T2`, 100-shot) | `Task-level` $\rightarrow$ `Relation LogSumExp` (`C2`) | `86.74%` | `89.38%` | `+2.64%` | Relation-level scoring captures multi-relation clusters inside each task |
| `Phase 2b` (`T1..T5`, 420-shot) | `Unbalanced` $\rightarrow$ `1:1 Balance + Scale=20` (`pq=256`) | `73.24%` | `85.49%` | `+12.25%` | Eliminates `4.2×` real-vs-synthetic current-task bias |
| `Phase 2b` (`T1..T5`, 420-shot) | `+ MLP512 Router Trunk` (`pq=256`, same memory) | `85.49%` | `88.94%` | `+3.45%` | Cuts router train CE `0.365 -> 0.019`, `Fgt@5` `13.00% -> 5.74%` |
| `Phase 2b` (`T1..T5`, 420-shot) | `+ pq=768` (`50%` EVR_q) | `88.94%` | `90.18%` | `+1.24%` | Richer query geometry raises `Route@5` to `91.73%` |
| `Phase 2d` (`T1..T10`, 420-shot) | `+ Dropout 0.3 + Cosine LR + LS 0.05` (`pq=768`) | `82.23%` | `83.78%` | `+1.55%` | Halves `ECE` (`0.117 -> 0.052`) at zero extra memory |
| `Phase 3b` (`TACRED T1..T10`) | `epochs_prompt 10 -> 25` (`C2`, `pq=1536`) | `77.66%` | `77.98%` | `+0.32%` | Lifts `Oracle@10` (`94.04% -> 94.75%`) on smaller TACRED splits |

---

## Verified Result Bundles (SHA-256)
- `jclr_i02_smoke_results.zip`: `fa05a175626793ff5f7c74bd43f054b4a59c7a2c70100dfd343d882d92d21dca`
- `jclr_i02b_diag_results.zip`: `d9d2ca932cb22651c3848a5b358a5ca3c0af3693f197c13764270bac4ae4739c`
- `jclr_i02c_high_perf_results.zip`: `0d8bb025f439d4d46ae641b41d18a51b6fa848248db803e352efd9dee7b365c2`
- `jclr_10task_fewrel_seed2021_results.zip`: `63145b250e4af99c614db0b487fea7afe36b22c9d808d6fdf812bd9fb7aa6e04`
- `jclr_router_fix_t5_results.zip`: `c0e4400d74a0606a007cdc22716a507001b711ab3b29c14036e9a18a19cccabd`
- `jclr_router_fix_10task_results.zip`: `3c109c950a212cfa3debdd31390c2bf7b429712711815a03a2554d5cc456f253`
- `jclr_router_opt_10task_results.zip`: `030f54b67c2fbc2057cf0a1aecc303e70c0dcb301d29f90cbabc72687c136957`
- `jclr_tacred_10task_seed2021_results.zip`: `746dccfc77ef803c258c51159947a141c161a6b9d088dac918ca1e60db519837`
- `jclr_tacred_ep25_10task_results.zip`: `7eb04d9092344b909286b18434b72165ef826f01f76ccac884f1b96498801ada`
- `jclr_multiseed_tacred_results.zip`: `9165e35babac6e2e4e4781af0ab2762454bf0b3abc734bd7206f5e895d0c2066`
- `jclr_multiseed_fewrel_results.zip`: `633aba320bd7a0c6bfd9b6c38a0ca1571c082f90171d78389a26e241c3c5bad8`
