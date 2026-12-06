# JCLR-CRE — Phase 0 Repository Discovery & Audit

- **Repository root:** `/Users/vinhlq2512/code/research-code-lab`
- **Inspected commit:** `d4f7bee9fa8e46f4a036535d519545b8ffb947aa` (branch `feat/dynatree-cre`, preserving uncommitted M9.8 docs: `docs/research/m9/M9_8_COMBINATION.md`, `experiments/registry.yaml`, `workflow/EXPERIMENT_REGISTRY.md`, `workflow/STATUS.md`).
- **Environment:** Python 3.11 (`.venv/bin/python`), PyTorch, HuggingFace `transformers`, `pytest`, `numpy`, `scipy`, `scikit-learn`. Local macOS host has no NVIDIA T4; all benchmark GPU runs follow `Colab-Only` policy.
- **Reference Documents (`ADR-001` Resolved via Owner Decision Option 2, `2026-12-02`):**
  1. [JCLR_CRE_Implementation_Agent_Prompt.md](./JCLR_CRE_Implementation_Agent_Prompt.md) — extracted verbatim (`40,341` chars) from session Master Prompt.
  2. [CRE_10_Task_Statistics_Latent_Replay_Research.md](./references/CRE_10_Task_Statistics_Latent_Replay_Research.md) — synthesized replacement backed by verified local WAVE-CRE code (`5273b70`) and primary-source searches (`WAVE++`, `HiDe-Prompt`, `SLCA`, `EoE`, `AGR`, `FeCAM`, `AdaGauss`).
  3. [Task-Agnostic Inference Routing.txt](./references/Task-Agnostic%20Inference%20Routing.txt) — reconstructed replacement context from verified local DynaTree-CRE specs (`RD-008`, `METHOD_SPEC.md`, `MATHEMATICAL_FORMULATION.md`, `M9_8_COMBINATION.md`).
  4. `vibe-research-workflow` skill — **MISSING** in `.agents/skills/`; active repo conventions come from [AGENTS.md](../../../AGENTS.md), [workflow/STATUS.md](../../../workflow/STATUS.md), and `docs/research/`.
  5. Detailed external novelty checks tracked in [LITERATURE_NOVELTY_MATRIX.md](./LITERATURE_NOVELTY_MATRIX.md).

---

## 1. Capability Audit Table

| Capability | Exact Path / Symbol | Status | Evidence | Reuse or Change for JCLR-CRE | Existing Tests | Risk |
|---|---|---|---|---|---|---|
| Immutable query + prompted BERT encoder | `src/dynatree_cre/query_encoder.py`: `StableQueryEncoder`, `SyntheticMarkerTokenizer`, `encode_query`, `forward_prompted` | Implemented | Lines 16–240; freezes 100% BERT weights (`requires_grad=False`, `eval()`), `rep_dim = 2 * hidden_size` (`1536` for `bert-base-uncased`, `64` for `synthetic_tiny`) | **Reuse directly** (preserve `1536-d` `[E1]/[E2]` entity-pair interface; confirm marker tokens `[E1]..[/E2]` vs WAVE `[E11]..[/E22]`) | `tests/dynatree_cre/test_*` (93 passed prior to M9.9) | Truncation `128` vs WAVE `256` affects long TACRED sentences |
| Dataset Track A (8×10 few-shot) | `src/data/protocol_v1_loader.py`: `ProtocolV1Dataset`, `insert_entity_markers` | Implemented | `data/protocol_v1/{fewrel,tacred}/CFRLdata_10_100_10_5` (`train_0.txt`: 1,350 FewRel / 775 TACRED) | **Preserve untouched** for Track A compatibility | Protocol v1 tests | `valid_0.txt == test_0.txt` in CFRL splits; 5 marked overlaps in FewRel |
| Scalable / 10-task FewRel + TACRED files | `src/data/scalable_fewrel_loader.py`; `paper-reproductions/WAVE-CRE/dataloaders/sampler.py` | Partial | `WAVE-CRE/datasets/data_with_marker.json` (80 rels × 700 = 56,000), `data_with_marker_tacred.json` (40 rels, 16,322 samples) | **Wrap cleanly in Track B 10-task loader** reusing marker normalization & zero-leakage manifest | None for 10-task Track B | `ScalableFewRelDataset` hardcodes 8 tasks; `WAVE-CRE` TACRED drops `val` and has `<=40` off-by-one test count (`41` on 19 classes) |
| Task-level router + Gaussian diagonal replay | `src/models/task_router.py`: `TaskRouter.fit_learned_router`, `P5TaskRouter` (`src/models/p5_router.py`) | Implemented (legacy P2/P5) | `TaskRouter` lines 48–210 stores stationary `relation_subcentroids` & diagonal `relation_variances`; `P5TaskRouter` computes whitening `W = U Lambda^{-1/2}` | **Reference / Concept reuse only** — no `q–z` joint covariance, no JS coupling | `experiments/tests/test_p5_modules.py` | Old P2b/P5 uses `num_tasks=8` fixed buffers; do not mutate |
| Global expandable cosine classifier + NCM | `src/dynatree_cre/classifier.py`: `ExpandableCosineClassifier` | Implemented | Lines 15–222; preserves `old_weights`, expands new slots without future leakage | **Reuse or wrap** for projected `pz` head (`gz(b)`) | Covered across `tests/dynatree_cre/` | Old weights invariant under freeze must adapt cleanly for synthetic head alignment |
| Analytic second-order / RanPAC comparator | `src/dynatree_cre/analytic.py`: `IncrementalAnalyticHead` | Implemented | Lines 1–162 (`gram_matrix` `[M,M]` float64 + `class_sums`, closed-form Ridge) | **Reuse** for `C8` analytic statistical baseline (`raw_q` or projected `[a;b]`) | `tests/dynatree_cre/test_m7_5_improvements.py` | Memory grows $O(M^2)$ (`M=4096` ≈ 64 MB fp32); unsuitable for dense `1536×2` GPU cov |
| Joint `q–z` statistics, shrinkage & conditional sampler | `src/dynatree_cre/jclr/` | **Missing** | `grep` confirmed no `cross_cov`, `cholesky`, or `joint_shrinkage` anywhere in `src/` | **Build new scoped subpackage** `src/dynatree_cre/jclr/` | To write (`U01–U20`, `I01`) | Ill-conditioned $S$ when $N_c \le p_q+p_z$ (especially TACRED `min=20`) |
| Coupled objective `CE_z + CE_q + gamma*JS` | `src/dynatree_cre/losses.py` | Partial (has `candidate_margin`, `leaf_l2`) | No `JS(p_r, p_c A^T)` routing–classifier alignment loss exists | **Implement `RoutingClassifierAlignmentLoss`** in `src/dynatree_cre/jclr/losses.py` | To write (`U09–U11`) | Must verify gradient scope stops before prompt/encoder on synthetic batches |
| WAVE-CRE baseline comparator | `paper-reproductions/WAVE-CRE/methods/{manager,swag,backbone,prompt}.py` | Implemented (paper repo) | Commit noted in `configs/b5_wave_cre_fewrel_author_seed2021.yaml`: `5273b70` (`AdaptivePromptingCRE`); fits independent `GaussianMixture` on `x_key` & `x_encoded` (`manager.py:265-266`) | **Anchor comparator** (`C1/C2/C9` inspect mechanism vs JCLR) | Upstream run notebooks; blocked 10-task B5 (`docs/reproductions/wave-b5-blocker-report-2026-11-15.md`) | Unfreezes word embeddings for special tokens & uses `max_length=256`, `[E11]..[E22]` markers |
| Closest literature (`WAVE++`, `HiDe-Prompt`, `SLCA`, `EoE`, `AGR`, `DPFM`, `FeCAM/AdaGauss`) | `docs/research/RELATED_WORK.md`, `M8_RELATED_WORK.md` | Documented only (code **Missing** locally) | Mentioned in review tables (`RELATED_WORK.md:21,28,29,44,50`) | **No fabricated integration**; cite only verified local code (`WAVE-CRE`, `ConPL`, `CPL`, `DT-C0..C4.4`, `RanPAC`) and mark missing repos as unverified locally | N/A | Novelty vs `WAVE++` / `HiDe-Prompt` / `AGR` / `DPFM` remains provisional until external audit + missing doc arrival |
| Evaluation matrices & continual metrics | `src/dynatree_cre/metrics.py` + `dataset-pipelines/continual-relation-extraction/src/evaluation/{metrics,performance_matrix,evaluator}.py` | Implemented | Lines 1–140; computes AIA, forgetting, macro/micro accuracy, confusion | **Reuse & extend** for 10×10 matrix, NLL, ECE, route–classifier JS | Verified in `tests/dynatree_cre/` | Keep TACRED positive-only accuracy distinct from official no-relation micro-F1 |

---

## 2. Baseline Registry & Raw-Memory Mapping

Existing baseline IDs in [experiments/registry.yaml](../../../experiments/registry.yaml) and [configs/](../../../configs/) are preserved untouched:
- `E001 / B0` (Sequential FT, $M=0$): `configs/b0_sequential_ft_fewrel_5shot_seed2021.yaml`
- `E002 / Upper Bound` (Joint training): `configs/upper_bound_joint_fewrel_5shot_seed2021.yaml`
- `B5 / WAVE-CRE` ($M_{\text{raw}}=0$, independent GMM `x_key` + `x_encoded` + SWAG classifier): `paper-reproductions/WAVE-CRE/`, `configs/b5_wave_cre_fewrel_author_seed2021.yaml`
- `ConPL` ($M_{\text{raw}}=1$), `CPL` ($M_{\text{raw}}\ge 1$ + GPT-3.5 text replay): `paper-reproductions/ConPL/`, `paper-reproductions/CPL/`
- `DT-C0..DT-C4.4` (Track A $M_{\text{raw}}=0, M_{\text{feature\_replay}}=0$): `configs/dynatree_cre/`
- New **JCLR-CRE Track B comparators** use separate non-colliding IDs **`C0..C9`** under `JCLR-CRE`.

---

## 3. Novelty & Mechanism Risk Assessment

1. **Already in `WAVE-CRE` (`paper-reproductions/WAVE-CRE/methods/manager.py:250-274,521-532`):** Uses dual spaces `x_key` (`q`) and `x_encoded` (`z`), fits per-class `GaussianMixture(n_components=1)` **independently** on each space (`Cov(q,z) = 0`), samples independently to train `classifier(q)` and `prompted_classifier(z)`, with **no coupled JS loss**.
2. **Genuine distinction tested by JCLR-CRE:** Storing coherent regularized **joint `(q, z)` covariance** $K = \begin{bmatrix} K_{aa} & K_{ab} \\ K_{ba} & K_{bb} \end{bmatrix}$, sampling exact Schur-complement conditionals `(a, b)`, and training `g_q(a)` and `g_z(b)` jointly with $L_{\text{replay}} = \alpha\,\text{CE}_z + \beta\,\text{CE}_q + \gamma\,\text{JS}(p_r, p_c A^\top)$.
3. **Novelty blockers currently open:**
   - Missing `CRE_10_Task_Statistics_Latent_Replay_Research.md` (`§1.5, §2.4, §3, §4.1, §5, §6`).
   - Absence of local source audits for `WAVE++`, `HiDe-Prompt`, `EoE`, `AGR`, `DPFM`, `SLCA`, `AdaGauss/FeCAM` (cross-block covariance or conditional replay may exist in one of those; do **not** claim world-first novelty).
   - Theoretical null risk (`U09`): without genuine nonlinear coupling ($\gamma > 0$), paired vs independent sampling has identical expected CE gradient, so `C4` must beat both `C2` (JS + independent marginals) and `C5` (JS + within-class shuffled pairs) to prove paired dependence actually helps.
