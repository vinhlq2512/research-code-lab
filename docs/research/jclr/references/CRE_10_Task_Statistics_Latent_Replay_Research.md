# CRE 10-Task Statistics-Based Latent Replay Research Specification

> **Document Provenance Notice (ADR-001 Replacement Under Owner Decision Option 2):**
> Compiled on `2026-12-02` directly from primary published sources, official repository audits (`paper-reproductions/WAVE-CRE/`), verified local repository specs, and web-grounded primary literature searches. This replacement document is explicitly marked as newly synthesized under Owner Decision Option 2 because the prior external draft was not present on disk; unresolved repository line-by-line checks for external repos without local clones are explicitly tagged `[UNVERIFIED_CODE_LINE]`.

---

## §1. Problem Scope & 10-Task CRE Formulations

### §1.1 Transition from Track A (8-Task Few-Shot) to Track B (10-Task Data-Rich)
On Track A (`FewRel 8×10 5-shot`, `TACRED 41-rel 5-shot`), DynaTree-CRE (`C-CORE-NO-L2` / `SC-K3-SEM + MinMax`, M9.8 Fold 4 seed `2021`) demonstrated `60.00%` final Whole T8 accuracy and `10.00%` forgetting under `M_raw=0, M_feature_replay=0`, but highlighted two structural bottlenecks:
1. Tiny per-class sample budgets (`5-shot`) give noisy within-class dispersion estimates (`Prompted T8 = 47.50%–52.50%`).
2. Route selection operates on unprompted/stationary query embeddings $q = f_0(x)$, while classification operates on prompted representations $z = f(x, P_r)$, creating a route–classifier calibration gap when classifier heads only observe real examples of the current task.

### §1.5 Audited Track B 10-Task Benchmark Realities (`FewRel` & `TACRED`)
Based on primary Continual Relation Extraction (CRE) literature (`WAVE-CRE`, `WAVE++`, `CPL`, `EoE`) and direct local disk inspection of `paper-reproductions/WAVE-CRE/dataloaders/sampler.py`:
- **FewRel 10-Task (`10 × 8 = 80` distinct relations):**
  - Source file `paper-reproductions/WAVE-CRE/datasets/data_with_marker.json` contains `80` relations × `700` samples = `56,000` samples.
  - WAVE-compatible partition creates disjoint 10 tasks of 8 relations with **`420` train / `140` val / `140` test** per relation (`33,600 / 11,200 / 11,200`).
  - **Audited Leakage Finding (`seed=2021`):** Exact marked-token string duplicates exist (`train ∩ val = 10`, `train ∩ test = 6`, `val ∩ test = 1`), alongside normalized plain-text duplicates (`436 / 426 / 146`). Therefore Track B requires immutable pre-training evaluation masks separating `wave_compatible_raw` (benchmark parity) and `clean_marked_test` (primary internal JCLR comparator) without mislabeling every plain-text duplicate as confirmed leakage.
  - **100-Shot Subset:** Nested `100` training samples/relation (`8,000` total) decoupled from task-order RNG, explicitly noted as **not** a standard published 10-task benchmark.
- **TACRED 10-Task (`10 × 4 = 40` positive relations):**
  - Source file `paper-reproductions/WAVE-CRE/datasets/data_with_marker_tacred.json` contains `40` positive relations (`16,322` total), excluding `no_relation` and excluding `per:country_of_death` (present in Track A's `41`-class list).
  - **Audited `WAVE-CRE/dataloaders/sampler.py:140-148` Findings:**
    1. `val_dataset = []` (no official validation partition in WAVE-CRE's TACRED split). Under Owner Decision `ADR-003`, JCLR Track B carves a deterministic stratified `10%` validation split exclusively from `D_t.train` (`>=1` train sample kept, nonempty val when `N_c >= 2`) for current-task tuning only.
    2. Test partition loop uses `count <= 40` before increment, yielding **`41` test samples on `19` high-frequency classes** (`1,259` test total at `seed=2021`). Preserve as `wave_compatible_raw` (`cap-41`) and isolate any `cap-40` correction under a separate protocol ID.
    3. `12 / 40` relations have `< 100` training examples (`min = 20` at `seed=2021` after `320` cap; further reduced by `10%` val carve). Thus `100-shot` TACRED is strictly **capped `min(100, available_train)`** with zero oversampling.
    4. `1` exact marked overlap exists between train and test at `seed=2021`.
    5. Positive-only 40-way CIL accuracy is **not** numerically comparable to original supervised TACRED micro-F1 with `no_relation`.
- **Dimensionality vs Sample-Size Problem:** Concatenated `bert-base-uncased` `[E1]/[E2]` entity-pair vectors have dimension $d_q = d_z = 1536$ (`d_w = 3072` joint), whereas $N_c \in [20, 420]$, making raw unprojected sample covariances severely rank-deficient ($N_c \ll d_w$).

---

## §2. Literature Differentiation & Unexplored Mechanisms

### §2.1 Verified Primary Comparators
1. **WAVE-CRE (Le et al., AAAI 2025, `arXiv:2412.08285`, local repo `paper-reproductions/WAVE-CRE/`, commit `5273b70`):**
   - Verified local symbols: `methods/manager.py:250-274,521-532`, `methods/backbone.py`, `methods/swag.py`.
   - Uses dual representation branches (`x_key` unprompted query and `x_encoded` prompted output), fits **independent** single-component `GaussianMixture(n_components=1)` separately on `x_key` and `x_encoded` ($\operatorname{Cov}(q, z) = 0$), and trains separate heads without coupled routing–classifier divergence loss.
2. **WAVE++ (Dao et al., *Neurocomputing* 2026, `arXiv:2505.13944`, repo `PiDinosauR2804/WAVE-CRE-PLUS-PLUS`):**
   - Extends WAVE-CRE with task-specific prompt pools, label descriptions, **task-pooled covariance** shared across relations within the same prompt pool/task, generative latent replay, and Mahalanobis/cascade voting `[UNVERIFIED_CODE_LINE: full line numbers pending local clone]`. Does **not** jointly model cross-covariance $\operatorname{Cov}(q, z)$ with coupled routing–classifier JS alignment.
3. **HiDe-Prompt (Wang et al., NeurIPS 2023, `thu-ml/HiDe-Prompt`):**
   - Decomposes continual prompt learning into Within-Task Prediction (`WTP`), Task-Identity Inference (`TII`), and Task-Adaptive Prediction (`TAP`), modeling Gaussian mean/covariance statistics for **both uninstructed ($\hat{\mathcal{G}}_c$) and instructed ($\mathcal{G}_c$) representations** for auxiliary TII and classifier alignment `[UNVERIFIED_CODE_LINE: exact sampling coupling between raw and instructed covariances requires line-level audit of thu-ml/HiDe-Prompt/engines/]`.
4. **SLCA (Zhang et al., ICCV 2023, `GengDavid/SLCA`):**
   - Combines differential backbone LR with post-hoc **Classifier Alignment** using class-wise Gaussian mean and covariance $\Sigma_c$ in fine-tuned single representation space (not joint query–prompted routing space).
5. **EoE-CRE (Zhou et al., Findings of ACL 2024, `NLPWM-WHU/EoE-CRE`):**
   - Rehearsal-free TII + WTP cascade ensemble of task experts with discriminative expert training; no joint conditional $(q, z)$ replay with global coupled router–classifier alignment.
6. **AGR (Lu, Zhao, & Wu, *Computing* Sept 2026, `doi:10.1007/s00607-026-01742-w`):**
   - Few-shot CRE using anchored generative replay with semantic mean correction, covariance shrinkage, training-only anchoring-mode selection, and prompt-key learning. No official public GitHub repo indexed `[UNVERIFIED_CODE_LINE: author repo unavailable]`.
7. **FeCAM (Goswami et al., NeurIPS 2023, `dipamgoswami/FeCAM`) & AdaGauss (Rypeść et al., `grypesc/AdaGauss`):**
   - Vision EFCIL methods using shrunk anisotropic Mahalanobis covariances (`FeCAM`) and cross-task covariance adaptation with anti-collapse (`AdaGauss`) in a single feature space rather than coupled two-space $(q, z)$ prompt routing.
8. **DPFM Ambiguity Note:** No verified peer-reviewed Continual Relation Extraction method named `DPFM` was confirmed in primary ACL/AAAI/EMNLP/arXiv search results (`DPFM` maps primarily to *Deep Partial Functional Maps* 3DV 2021, *Uni-DPFM* TMM, or ICLR DPFM Workshop; cf. *DP-CRE* Zhao et al., COLING 2025). Flagged as `[UNVERIFIED / DISAMBIGUATE]`.
9. **RanPAC (McDonnell et al., NeurIPS 2023; local `src/dynatree_cre/analytic.py:IncrementalAnalyticHead`):**
   - Second-order Gram matrix + Ridge analytic classifier (`C8` reference comparator in projected/raw space), zero generative sampling.

### §2.4 Core Research Hypothesis of JCLR-CRE
Existing prompt-based latent replay methods either sample query ($q$) and prompted ($z$) spaces independently (`WAVE-CRE`) or use pooled/single-space statistics without preserving sample-level $(q_i, z_i)$ dependence (`WAVE++`, `SLCA`, `FeCAM`). **Hypothesis `H1`:** Explicitly modeling the regularized **joint covariance** between projected stationary queries $a \in \mathbb{R}^{p_q}$ and projected prompted representations $b \in \mathbb{R}^{p_z}$, drawing conditional pairs $(a, b \mid y=c)$ via Schur complement, and optimizing a **coupled routing–classifier consistency loss** preserves agreement between the query router $g_q(a)$ and relation classifier $g_z(b)$ better than matched independent marginals (`C2`) or within-class shuffled pairs (`C5`).

---

## §3. Joint Conditional Statistical Contract

Let $q = f_0(x) \in \mathbb{R}^{d_q}$ (frozen `eval()`, `no_grad()`) and $z = f(x, P_r) \in \mathbb{R}^{d_z}$ (frozen BERT + active prompt `P_r` in deterministic `eval()` during extraction).

1. **Frozen Global Projection (`FrozenProjection`):**
   - Fit $(U_q \in \mathbb{R}^{d_q \times p_q}, m_{q0})$ and $(U_z \in \mathbb{R}^{d_z \times p_z}, m_{z0})$ **once on $T_1$ training pairs** (default `fixed_t1_pca` with $p_q = p_z = 64$; ablations: `128`, `orthonormal_random`, `identity`), freeze with SHA-256 fingerprint, never fit on dev/test/future tasks, and never center by class label at inference.
   - Define paired projected vectors from the exact same input example $i$:
     $$a_i = U_q^\top (q_i - m_{q0}) \in \mathbb{R}^{p_q}, \qquad b_i = U_z^\top (z_i - m_{z0}) \in \mathbb{R}^{p_z}, \qquad w_i = [a_i; b_i] \in \mathbb{R}^{p_q + p_z}.$$

2. **Float64 Moment Aggregation & Coherent Joint Shrinkage:**
   - Compute empirical mean $\mu = [\mu_a; \mu_b]$ and sample covariance $S$ (`ddof=1`, `float64`; documented floor fallback for $N_c = 1$; fail on $N_c = 0$ or non-finite values).
   - Apply coherent isotropic shrinkage across the **full joint block** (never arbitrary independent jitter to $K_{aa}$ alone without updating marginal coherency):
     $$T = \tau I_p, \quad \tau = \max\left(\frac{\operatorname{tr}(S)}{p},\, \varepsilon_{\text{floor}}\right), \qquad K = (1 - \lambda) S + \lambda T + \varepsilon I_p, \qquad K \leftarrow \frac{1}{2}(K + K^\top).$$
   - Default debug $\lambda = 0.1$; also support `ledoit_wolf` on current paired matrix.

3. **Schur-Complement Conditional Decomposition & Marginal Coherency Invariant:**
   - Partition $K = \begin{bmatrix} K_{aa} & K_{ab} \\ K_{ba} & K_{bb} \end{bmatrix}$:
     $$B = \left(K_{aa}^{-1} K_{ab}\right)^\top \in \mathbb{R}^{p_z \times p_q} \quad (\text{via } \texttt{linalg.solve}), \qquad R = \frac{1}{2}\big((K_{bb} - B K_{ab}) + (K_{bb} - B K_{ab})^\top\big).$$
   - Ensure strict positive-definiteness (`L_a`, `L_R` Cholesky with scale-aware jitter retry and symmetric eigendecomposition clamping fallback). Whenever flooring alters $R \to R_{\text{eff}}$ or $K_{aa} \to K_{aa}^{\text{eff}}$, explicitly define the effective marginal covariance:
     $$K_{bb}^{\text{eff}} = B K_{aa}^{\text{eff}} B^\top + R_{\text{eff}}$$
     and pass $(K_{aa}^{\text{eff}}, K_{bb}^{\text{eff}})$ identically to all matched independent controls (`C1`, `C2`).

4. **Conditional Sampling:**
   For independent $\varepsilon_a \sim \mathcal{N}(0, I_{p_q}), \varepsilon_b \sim \mathcal{N}(0, I_{p_z})$:
   $$a = \mu_a + L_a \varepsilon_a, \qquad b = \mu_b + B(a - \mu_a) + L_R \varepsilon_b.$$
   By construction: $\mathbb{E}[a, b] = [\mu_a; \mu_b]$, $\operatorname{Cov}(a) = K_{aa}^{\text{eff}}$, $\operatorname{Cov}(b) = K_{bb}^{\text{eff}}$, and $\operatorname{Cov}(a, b) = K_{aa}^{\text{eff}} B^\top$.

---

## §4. Coupled Training Objective & Route-Deployment Mismatch

### §4.1 Additive CE Null Property & Coupled Routing–Classifier Alignment (`JS`)
Let seen route posteriors be $p_r = \operatorname{softmax}(g_q(a)) \in \Delta^{R_{\le t}-1}$, global relation posteriors be $p_c = \operatorname{softmax}(g_z(b)) \in \Delta^{C_{\le t}-1}$, and route incidence matrix $A \in \{0,1\}^{R_{\le t} \times C_{\le t}}$ have $A[r, c] = 1$ iff class $c$ belongs to route $r$ (each column sums to $1$). The classifier-induced route distribution is:
$$p_{\text{group}} = p_c A^\top \in \Delta^{R_{\le t}-1}, \qquad m = \frac{1}{2}(p_r + p_{\text{group}}), \qquad \operatorname{JS}(p_r, p_{\text{group}}) = \frac{1}{2}\operatorname{KL}(p_r \| m) + \frac{1}{2}\operatorname{KL}(p_{\text{group}} \| m).$$
Replay alignment objective (computed stably in `float32` outside AMP):
$$\mathcal{L}_{\text{replay}} = \alpha\,\operatorname{CE}(g_z(b_s), y_s) + \beta\,\operatorname{CE}(g_q(a_s), \text{route}_s) + \gamma\,\operatorname{JS}(p_{r,s}, p_{\text{group},s}), \qquad \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{real}} + \rho\,\mathcal{L}_{\text{replay}}.$$

- **Additive Null Theorem:** When $\gamma = 0$, $\mathbb{E}_{(a_s,b_s)}[\mathcal{L}_{\text{replay}}] = \alpha \mathbb{E}_{b_s}[\operatorname{CE}_z] + \beta \mathbb{E}_{a_s}[\operatorname{CE}_q]$ depends **exclusively on marginals** and cannot distinguish $K_{ab} \neq 0$ from $K_{ab} = 0$. Therefore, both `C4 vs C2` ($K_{ab} \neq 0$ vs $K_{ab} = 0$, both with $\gamma > 0$) and `C4 vs C5` (paired vs within-class shuffled draws, both with $\gamma > 0$) are mandatory tests.
- **T1 Single-Route Degeneracy:** At $T_1$, $R_{\le 1} = 1 \implies p_r = p_{\text{group}} = [1.0] \implies \operatorname{JS} \equiv 0$. Multi-route alignment evidence begins at $T_2+$.
- **Gradient Scope:** Synthetic replay features $(a_s, b_s)$ optimize heads `g_q`, `g_z` only — **never** BERT weights or prompt tensors. Real examples update active prompt `P_r` via prompted branch while `q` remains `no_grad()`.
- **Assigned-Route vs Predicted-Route Mismatch:** MVP trains task-$t$ prompt and extracts $(a_i, b_i)$ under assigned task route while primary CIL inference uses `predicted_route` (`flat_predicted`). As router weights evolve across tasks, frozen old prompts can induce mismatch against novel router errors; JCLR tracks `route_accuracy`, `oracle_route_gap`, and `route_classifier_agreement` explicitly.

---

## §5. Memory Accounting, Storage & T4 Feasibility

- **Strict Exemplar-Free Constraint:** $M_{\text{raw}} = 0$, $M_{\text{instance\_feature}} = 0$ across every task boundary.
- **CPU Statistical Bank Footprint:** For $p_q = p_z = 64$ ($p=128$) in `float32`, each class stores mean (`128`), symmetric joint cov (`128×128`), metadata/version tags (`66,048` numeric bytes/class $\approx 5.04\text{ MiB}$ for `80` classes, $\approx 2.52\text{ MiB}$ for `40` classes). Note honestly: **non-zero aggregate second-order storage does not constitute a formal differential privacy guarantee**.
- **Byte Fairness:** Independent controls (`C1`, `C2`, `C7`) must report both **allocated bytes** and true **information-bearing bytes** (e.g., excluding zeroed cross-covariance entries).
- **Compute Budget:** Single NVIDIA T4 (`16 GB`), `fp16` forward for backbone (`bf16` avoided on Turing), `float32/float64` statistical algebra and JS losses on CPU/FP32, microbatch + gradient accumulation tunable uniformly across matched comparators if `max_seq_len = 256` pressures VRAM.

---

## §6. Staged Empirical Verification & Alternate Direction Boundary

1. **Controlled Comparators `C0–C9`:** Current-only (`C0`), independent matched marginals (`C1` $\gamma=0$, `C2` $\gamma>0$), paired conditional (`C3` $\gamma=0$, `C4` primary $\gamma>0$), within-class shuffled same-draw (`C5` $\gamma>0$, `C6` $\gamma=0$), byte-capped diagonal/low-rank (`C7`), closed-form Ridge/analytic (`C8`), task-pooled independent covariance (`C9`).
2. **Rejection & Negative-Result Rule:** Advance through CPU TDD (`U01–U19`, `I01`) $\to$ `T1/T2` real-data mechanism check (`I02`/`I03`, seed `2021`) $\to$ `T1–T3` (`Phase 2`) $\to$ full `10`-task 5-seed `[2121, 2221, 2321, 2421, 2521]` (`Phase 3`) $\to$ gated tree/transport (`Phase 4`). If `C4` fails to improve over `C2` and `C5`, retain and report the negative result honestly; **do not** pivot silently to unrelated extensions (`SHPC` / `RDT`) without explicit researcher authorization.
