# JCLR-CRE — Method Architecture & Mathematical Contract (Phase 0 Draft)

- **Mapping rule:** Integrated inside the existing repository under `src/dynatree_cre/jclr/` (zero parallel top-level frameworks; directly reuses `StableQueryEncoder` and flat prompt/expandable classifier patterns from `src/dynatree_cre/`).
- **Spec status:** Reconciled against replacement primary-source specs in [CRE_10_Task_Statistics_Latent_Replay_Research.md](./references/CRE_10_Task_Statistics_Latent_Replay_Research.md) and [Task-Agnostic Inference Routing.txt](./references/Task-Agnostic%20Inference%20Routing.txt) (`ADR-001`, `2026-12-02`).

---

## 1. MVP Architecture & Tensor Shapes

For an input sequence $x$ with entity markers `[E1]..[/E1]` and `[E2]..[/E2]` (Track B `max_seq_len = 256` per `ADR-003`):

| Component | Module / Symbol | Exact Shape / Behavior | Mutability / Mode |
|---|---|---|---|
| Stationary Query Encoder $f_0$ | `RepresentationExtractor.encode_query` (wraps `StableQueryEncoder.encode_query`) | $q = f_0(x) \in \mathbb{R}^{d_q}$, $d_q = 2 d_{\text{hidden}}$ (`1536` BERT-base, `64` synthetic) | 100% frozen, `eval()`, `torch.no_grad()` |
| Prompted Encoder $f(\cdot, P_r)$ | `RepresentationExtractor.encode_prompted` (wraps `StableQueryEncoder.forward_prompted`) | $z = f(x, P_r) \in \mathbb{R}^{d_z}$, $d_z = 2 d_{\text{hidden}}$ (`1536` BERT-base, `64` synthetic) | Backbone frozen (`eval()`); grads flow ONLY to active `P_r` on real batches |
| Frozen Global Projections | `FrozenProjection` (`src/dynatree_cre/jclr/projection.py`) | $U_q \in \mathbb{R}^{d_q \times p_q}$, $U_z \in \mathbb{R}^{d_z \times p_z}$, offsets $m_{q0}, m_{z0}$; $a = U_q^\top (q - m_{q0}) \in \mathbb{R}^{p_q}$, $b = U_z^\top (z - m_{z0}) \in \mathbb{R}^{p_z}$. Default $p_q = p_z = 64$ (controls: `128`, uncompressed `d`) | Fit **once on $T_1$ train** (after warmup) or seeded orthonormal QR; immutable afterwards with SHA-256 fingerprint |
| Flat Task Router $g_q(a)$ | `JCLRTaskRouter` / linear-or-cosine head | Output logits $\in \mathbb{R}^{R_{\le t}}$ over **seen route IDs**; $p_r = \text{softmax}(g_q(a))$ | Trained on real $a$ + synthetic $a_s$; no ground-truth `task_id` at inference |
| Unified Relation Classifier $g_z(b)$ | `ExpandableCosineClassifier` or linear head in $p_z$ | Output logits $\in \mathbb{R}^{C_{\le t}}$ over **all seen relations**; $p_c = \text{softmax}(g_z(b))$ | Trained on real $b$ + synthetic $b_s$; primary inference uses argmax over all seen relations |
| Prompt Policy (MVP) | Flat per-route prompt (tree disabled: `tree: false`) | Assigned task route prompt used during supervised task-$t$ training & pair extraction; completed prompts **frozen** | Predicted route vs assigned route mismatch explicitly measured in diagnostics |

**Strict prohibition:** Class means $\mu_{a,c}, \mu_{b,c}$ are used **only** inside statistical replay synthesis, **never** to center an input at inference using a true or candidate label without route/inference consistency.

---

## 2. Joint Statistics & Coherent Regularization Contract

For each relation $c$ in current task $t$ (strictly from `D_t.train`, aligned `(a_i, b_i)` from the exact same input example under deterministic `eval()` extraction):

1. Concatenate $w_i = [a_i; b_i] \in \mathbb{R}^{p}$, where $p = p_q + p_z$, count $N_c$:
   - $N_c = 0$: raise `ValueError`. Non-finite inputs: raise `ValueError` / `FloatingPointError`.
   - Exact sample moments computed in **`float64`** (via centered Welford/Chan or batch `float64`):
     $$\mu = \frac{1}{N_c}\sum_{i=1}^{N_c} w_i = [\mu_a; \mu_b], \qquad S = \begin{cases} \frac{1}{N_c - 1}\sum_{i=1}^{N_c} (w_i - \mu)(w_i - \mu)^\top & \text{if } N_c > 1 \\ \mathbf{0}_{p \times p} & \text{if } N_c = 1 \end{cases}$$
2. **Coherent Joint Shrinkage:**
   $$T = \tau I_p, \quad \tau = \max\left(\frac{\operatorname{tr}(S)}{p},\, \varepsilon_{\text{floor}}\right)$$
   $$K = (1 - \lambda) S + \lambda T + \varepsilon I_p, \qquad K \leftarrow \frac{1}{2}(K + K^\top)$$
   Default debug $\lambda = 0.1$ (or Ledoit–Wolf on current paired matrix). Documented $N_c = 1$ fallback uses positive predeclared floor / task variance prior so $K \succ 0$ without dividing by $N_c - 1 = 0$. Persisted in **`float32`**; all Cholesky / solves execute in `float32`/`float64` outside FP16 AMP.
3. **Schur-Complement Conditional Decomposition:**
   Partition $K = \begin{bmatrix} K_{aa} & K_{ab} \\ K_{ba} & K_{bb} \end{bmatrix}$:
   $$B = \left(K_{aa}^{-1} K_{ab}\right)^\top \in \mathbb{R}^{p_z \times p_q} \quad \text{(computed via } \texttt{torch.linalg.solve}\text{ / Cholesky, never explicit inverse)}$$
   $$R = K_{bb} - B K_{ab}, \qquad R \leftarrow \frac{1}{2}(R + R^\top)$$
   - PSD/PD guarantee: Cholesky with deterministic scale-aware jitter retry (`1e-6 * mean_diag * 10^k`), falling back to symmetric eigendecomposition eigenvalue clamping (`eig_min >= floor`), logging exact correction magnitude `||K_eff - K||_F` and event count.
   - **Coherency invariant:** If PSD clamping modifies $R$ into $R_{\text{eff}}$, the implied effective marginal on $b$ is explicitly $K_{bb}^{\text{eff}} = B K_{aa} B^\top + R_{\text{eff}}$, and matched independent controls (`C1`, `C2`) MUST use $(K_{aa}^{\text{eff}}, K_{bb}^{\text{eff}})$ rather than an unadjusted marginal!
4. **Conditional Sampling (`eps_a ~ N(0, I_pq)`, `eps_b ~ N(0, I_pz)`):**
   $$a = \mu_a + L_a \varepsilon_a, \qquad b = \mu_b + B(a - \mu_a) + L_R \varepsilon_b, \qquad L_a L_a^\top = K_{aa}^{\text{eff}},\; L_R L_R^\top = R_{\text{eff}}$$
   By construction: $\mathbb{E}[a, b] = [\mu_a; \mu_b]$, $\operatorname{Cov}(a) = K_{aa}^{\text{eff}}$, $\operatorname{Cov}(b) = K_{bb}^{\text{eff}}$, and $\operatorname{Cov}(a, b) = K_{aa}^{\text{eff}} B^\top = K_{ab}^{\text{eff}}$.

---

## 3. Coupled Objective & Gradient-Scope Proof

Let route incidence matrix $A \in \{0, 1\}^{R \times C}$ satisfy $\sum_{r} A[r, c] = 1$ for every seen class $c$ (columns sum to 1), $p_r = \text{softmax}(g_q(a))$, $p_c = \text{softmax}(g_z(b))$, and classifier-induced route posterior $p_{\text{group}} = p_c A^\top$:
$$m = \frac{1}{2}(p_r + p_{\text{group}}), \qquad \operatorname{JS}(p_r, p_{\text{group}}) = \frac{1}{2}\operatorname{KL}(p_r \| m) + \frac{1}{2}\operatorname{KL}(p_{\text{group}} \| m)$$
$$\mathcal{L}_{\text{replay}} = \alpha\,\operatorname{CE}(g_z(b_s), y_s) + \beta\,\operatorname{CE}(g_q(a_s), \text{route}_s) + \gamma\,\operatorname{JS}(p_{r,s}, p_{\text{group},s})$$
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{real}} + \rho\,\mathcal{L}_{\text{replay}}$$

**Key theoretical property (`U09–U10`):** With $\gamma = 0$, expected $\mathcal{L}_{\text{replay}}$ decomposes additively into $\mathbb{E}_{a_s}[\beta \operatorname{CE}_q(a_s)] + \mathbb{E}_{b_s}[\alpha \operatorname{CE}_z(b_s)]$, which depends **solely on marginals** $(K_{aa}, K_{bb})$ and has zero dependence on $K_{ab}$. Only a genuinely coupled nonlinear objective ($\gamma > 0$) makes paired joint covariance $(K_{ab} \neq 0)$ mathematically identifiable in expected loss and head gradients. Synthetic-only batches **never** backpropagate into BERT or prompt parameters (`U13`).

---

## 4. Target Module Mapping (`src/dynatree_cre/jclr/`)

| File | Responsibility | Status |
|---|---|---|
| `src/dynatree_cre/jclr/__init__.py` | Public JCLR API exports | Planned |
| `src/dynatree_cre/jclr/projection.py` | `FrozenProjection` (T1 PCA / seeded orthonormal, hash verification) | Phase 1 minimal core |
| `src/dynatree_cre/jclr/statistics.py` | `JointStatsEstimator`, coherent shrinkage, Schur complement `(B, R)`, PSD checks | Phase 1 minimal core |
| `src/dynatree_cre/jclr/memory.py` | `StatisticalMemoryBank` (CPU-side storage, byte accounting, forbidden-key guard, serialization) | Phase 1 minimal core |
| `src/dynatree_cre/jclr/sampler.py` | `ConditionalLatentSampler` (`paired_conditional`, `independent_marginal`, `shuffled_within_class`) | Phase 1 minimal core |
| `src/dynatree_cre/jclr/losses.py` | `RoutingClassifierAlignmentLoss` (FP32 stable CE + JS + optional detach) | Phase 1 minimal core |
| `src/dynatree_cre/jclr/model.py` | `RepresentationExtractor`, flat `JCLRTaskRouter`, global classifier wrapper | Phase 2 (after U01–U11) |
| `src/dynatree_cre/jclr/trainer.py` | `JCLRTrainer` 6-phase `T1..T10` state machine + atomic resume | Phase 2 (after U01–U20) |
