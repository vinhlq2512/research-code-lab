# JCLR-CRE — Unit & Integration Test Report

- **Execution Date:** `2026-12-02`
- **Python Environment:** `/Users/vinhlq2512/code/research-code-lab/.venv/bin/python3.11` (`pytest 9.1.1`, CPU offline host; no NVIDIA T4 attached)

---

## 1. Exact Executed Commands & Outcomes

| Scope | Exact Command | Exit Code | Result | Notes |
|---|---|---:|---|---|
| JCLR CPU Suite (`U01–U19`, `I01`, `ADR-003/004`, `C0–C9`) | `.venv/bin/pytest tests/dynatree_cre/jclr -v` | `0` | **`16 passed in 3.95s`** | `0` failed, `0` skipped, `0` warnings |
| Full DynaTree-CRE + JCLR Regression Suite | `.venv/bin/pytest tests/dynatree_cre -q` | `0` | **`109 passed in 14.06s`** | `93` Track A regression tests + `16` JCLR tests (`0` regressions) |
| Track B Runner CLI Entrypoint | `.venv/bin/python experiments/run_jclr_cre.py --help` | `0` | **`CLI_OK`** | Exits cleanly with `--eval-protocol`, `--replay-mode` (`C0-C9`), `--max-tasks`, `--resume-from` |
| Track B Config YAML Validation | Validated via `JCLRConfig.from_dict` / `save_yaml` | `0` | **`12 / 12` valid** | `C0–C9` FewRel full + `C4` FewRel 100-shot (`I02`) + `C4` TACRED 100-shot |
| Real BERT `T1/T2` Smoke (`JCLR-I02`) | `NOT RUN` (Colab GPU required) | — | **`BLOCKED / NOT RUN`** | Per `Colab-Only` rule & host lack of T4 GPU |
| Target T4 Hardware Smoke (`JCLR-I03`) | `NOT RUN` (Colab GPU required) | — | **`BLOCKED / NOT RUN`** | Per host lack of T4 GPU |

---

## 2. Detailed Case Coverage (`tests/dynatree_cre/jclr/`)

- `test_sampler.py`: `U01` (`+0.85` / `-0.8` 50k bivariate Gaussian moments), `U02` (conditional Schur moments), `U07/U08` (independent marginals & within-class multiset-preserving shuffle), `C7/C9` (`independent_diag` diagonal variance match & `task_pooled_independent` shape/pooling).
- `test_statistics.py`: `U03` (`N=1, N=2, N<d`, identical rows, `N=0`/NaN rejection), `U04–U06` (`pq != pz`, streaming Chan/Pebay vs batch, coherent shrinkage `Kbb_eff = B Kaa B^T + R_eff`), `U12/U17` (`FrozenProjection` fingerprint + `diagnose()` EVR/MSE/rank + `StatisticalMemoryBank` byte accounting including `diagonal_info_bytes` & `task_pooled_info_bytes`).
- `test_losses.py`: `U09` (no-coupling additive CE invariance theorem), `U10` (coupled JS positivity & pairing sensitivity), `U11` (route incidence matrix `A`, `T1` zero JS).
- `test_inference.py`: `U13–U15` (synthetic gradients heads-only, real prompt gradients prompt-only with frozen BERT, `eval()` determinism, full seen-class CIL masking without Task ID).
- `test_protocol.py`: `U16` (current-task train/val guard + `eval_protocol` slicing + marker normalization), `U19` (10×10 lower-triangular matrix, macro/micro, AIA, unclipped negative forgetting, NLL/ECE), `ADR-003/ADR-004` (`build_seed_manifest`, TACRED `wave_cap41` vs `corrected_cap40`, stratified `10%` current-train val, FewRel `3` evaluation protocols).
- `test_resume.py`: `I01`, `U17`, `U18` (`C0–C9` end-to-end 3-task synthetic CPU runs, atomic `.pt` + `.sha256` checkpoint resume at `after_T1`, buffer release `last_extracted_pairs is None`, `protocol_macros`, `seed_manifest`, `projection_diag`).
