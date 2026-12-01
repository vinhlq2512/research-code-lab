# JCLR-CRE — Verification & Definition of Done Checklist

Status values: `NOT STARTED` | `IN PROGRESS` | `PASS` | `FAIL` | `BLOCKED`

---

## 1. Phase 0 — Audit, Protocol Lock & Documentation

| Criterion | Status | Evidence / Blocker |
|---|---|---|
| Read `CRE_10_Task_Statistics_Latent_Replay_Research.md` (`§1.5, §2.4, §3, §4.1, §5, §6`) | `BLOCKED` | File not found in repository, Knowledge Hub, Downloads, Desktop, or Documents |
| Read `Task-Agnostic Inference Routing.txt` | `BLOCKED` | File not found; closest local equivalent audited at `docs/research/decisions/RD-008-task-agnostic-hierarchical-soft-routing.md` |
| Repository capability & closest baseline audit (`JCLR_REPOSITORY_AUDIT.md`) | `PASS` | Audited `src/`, `paper-reproductions/WAVE-CRE/`, `configs/`, `experiments/`; uncommitted M9.8 edits untouched |
| 10-task split counts, SHA-256 hashes & overlap manifest (`protocol_track_b_manifest.json`) | `PASS` (dataset facts verified; owner protocol lock pending) | FewRel `56,000` (`420/140/140`, marked overlap `10/6/1`); TACRED `40` classes (`16,322`, `per:country_of_death` excluded, `12` classes `<100` train, `val=[]` bug logged) |
| Architecture design, experiment plan, decisions & progress drafts | `PASS` | Written under `docs/research/jclr/` |

---

## 2. Numerical, Protocol & End-to-End CPU TDD Suite (`U01–U20`) & Integration (`I01–I03`)

| ID | Criterion | Status | Evidence |
|---|---|---|---|
| `U01` | Known bivariate Gaussian (+/- correlation, 50k MC tolerance) | `PASS` | `tests/dynatree_cre/jclr/test_sampler.py::test_u01_bivariate_gaussian_moments_and_sign` |
| `U02` | Conditional moments (`mu_b + B(a - mu_a)` & Schur residual `R`) | `PASS` | `tests/dynatree_cre/jclr/test_sampler.py::test_u02_conditional_moments_exactness` |
| `U03` | Small-sample edge cases (`N=1, N=2, N<d`, identical vectors; reject `N=0`, NaN/Inf) | `PASS` | `tests/dynatree_cre/jclr/test_statistics.py::test_u03_small_sample_edges_and_rejection` |
| `U04` | Unequal dimensions `p_q != p_z` (shape, transpose, Schur complement) | `PASS` | `tests/dynatree_cre/jclr/test_statistics.py::test_u04_u05_u06_unequal_dims_streaming_and_psd_coherency` |
| `U05` | Streaming vs batch empirical mean/covariance invariance | `PASS` | `tests/dynatree_cre/jclr/test_statistics.py::test_u04_u05_u06_unequal_dims_streaming_and_psd_coherency` |
| `U06` | Coherent joint shrinkage + PSD floor consistency (`Kbb_eff = B Kaa B^T + R_eff`) | `PASS` | `tests/dynatree_cre/jclr/test_statistics.py::test_u04_u05_u06_unequal_dims_streaming_and_psd_coherency` |
| `U07` | Independent control (`Kab = 0`, identical `Kaa_eff, Kbb_eff`) | `PASS` | `tests/dynatree_cre/jclr/test_sampler.py::test_u07_u08_independent_and_shuffled_controls_preserve_marginals` |
| `U08` | Shuffled control (within-class `b` permutation preserving exact draw multiset) | `PASS` | `tests/dynatree_cre/jclr/test_sampler.py::test_u07_u08_independent_and_shuffled_controls_preserve_marginals` |
| `U09` | No-coupling theorem (additive CE gradients invariant under within-class shuffle) | `PASS` | `tests/dynatree_cre/jclr/test_losses.py::test_u09_no_coupling_theorem_full_batch_ce_invariance` |
| `U10` | Coupled JS loss (`0` on identical posteriors, `>0` asymmetric, changes under shuffle) | `PASS` | `tests/dynatree_cre/jclr/test_losses.py::test_u10_coupled_js_behavior_and_pairing_sensitivity` |
| `U11` | Route incidence matrix `A` (columns sum to 1, `p_group = p_c A^T`, T1 `JS=0`) | `PASS` | `tests/dynatree_cre/jclr/test_losses.py::test_u11_route_incidence_and_t1_zero_js` |
| `U12` | Frozen projection (`T1` PCA / orthonormal, fingerprint immutable, no inference class centering) | `PASS` | `tests/dynatree_cre/jclr/test_statistics.py::test_u12_u17_frozen_projection_and_memory_bank_compliance` |
| `U13` | Gradient scope (synthetic grads reach heads only; real grads reach prompt, never BERT) | `PASS` | `tests/dynatree_cre/jclr/test_inference.py::test_u13_u14_u15_gradient_scope_extraction_and_cil_mask` |
| `U14` | Paired extraction determinism & sample alignment (`eval()`, zero dropout) | `PASS` | `tests/dynatree_cre/jclr/test_inference.py::test_u13_u14_u15_gradient_scope_extraction_and_cil_mask` |
| `U15` | CIL evaluation mask (all seen classes, no oracle `task_id` / true label) | `PASS` | `tests/dynatree_cre/jclr/test_inference.py::test_u13_u14_u15_gradient_scope_extraction_and_cil_mask` |
| `U16` | Data access guard (no old train/dev or future tasks read during task `t`) | `PASS` | `tests/dynatree_cre/jclr/test_protocol.py::test_u16_track_b_data_access_guard_and_marker_normalization` |
| `U17` | Memory compliance (`M_raw=0`, no per-instance arrays serialized, buffers cleared) | `PASS` | `test_statistics.py::test_u12_u17...` + `test_resume.py::test_i01_u17_u18...` (`last_extracted_pairs is None`) |
| `U18` | Checkpoint & task-boundary resume parity | `PASS` | `tests/dynatree_cre/jclr/test_resume.py::test_i01_u17_u18_tiny_3task_pipeline_resume_and_controls` |
| `U19` | Continual 10×10 metric matrix (macro/micro, AIA, signed forgetting, ECE/NLL) | `PASS` | `tests/dynatree_cre/jclr/test_protocol.py::test_u19_triangular_matrix_aia_negative_forgetting_and_calibration` |
| `U20` | Optional affine transport (`Identity`, affine covariance transform, version guard) | `NOT STARTED` | Deferred until post-MVP Phase 4 |
| `I01` | Tiny 3-task CPU end-to-end synthetic pipeline (`C0–C6` + resume) | `PASS` | `tests/dynatree_cre/jclr/test_resume.py::test_i01_u17_u18_tiny_3task_pipeline_resume_and_controls` |
| `I02` | Real `T1/T2` `bert-base-uncased` smoke run (`--max-tasks 2`) | `BLOCKED` | Ready CLI `experiments/run_jclr_cre.py`, blocked pending Colab/real-run permission & `ADR-003`/`ADR-004` lock |
| `I03` | Colab T4 GPU smoke (peak reserved/allocated VRAM & wall time) | `BLOCKED` | Blocked on `I02` + Colab GPU authorization |
