# Research Project Status (STATUS.md)

**Master's Thesis Project**: Continual Relation Extraction with Task-Aware Prompt Adaptation (TAPTA / TAPA-CRE)  
**Active Proposed Method within TAPTA (since 2026-11-27)**: DynaTree-CRE (`DT-C4.4` is `ACTIVE_REFERENCE`; M8 `TA-DynaTree-CRE` concluded at Gate A / `Case E`)  
**Execution Policy**: 100% Real-Data Experiments on Google Colab GPU (`device: cuda`)  
**Last Updated**: 2026-12-01  
**Current Phase**: M9.0–M9.8 Dev Fold 4 Screening Closed (`SC+MM` & `L2+MM` hit `60,00%` T8 / `10,00%` Fgt / `69,57%` Cond, clearly beating Enhanced Flat `57,50%` & `18,57%` Fgt; `P-SEM` rejected from combo) -> Next: **`M9.9 / Confirm` Multi-Seed Benchmark (`Seeds 2021–2023`, `RD-019`)**  
**Active Branch**: `feat/dynatree-cre` (`d4f7bee`)  
**Source of Truth**: `docs/research/README.md` · `docs/research/m8/README.md` · `docs/research/m9/README.md`  

---

## 1. Executive Summary

- Curated project-relevant research skills ecosystem (35 core skills covering PLM/PEFT, Continual Learning, EMA Distillation, Statistical Testing, MLOps, and Paper Writing) installed locally in `.agents/skills` and symlinked to `.codex/skills`. All 150+ unrelated domain skills (wet-lab, genomics, chemistry, astronomy) pruned to keep agent context focused.
- Environment discovery verified on macOS 15.5 (`arm64`), Python 3.14, Node v22.22.0.
- Existing baselines preserved: Baseline B0 (Sequential FT, Run E001) and Upper Bound Joint Training.
- Shared workspace structure (`research/`, `workflow/`, `docs/`) fully established.
- Formal file-based handoff mechanism active between AGY and Codex.

---

## 2. Research Pipeline Progress

| Stage | Stage Name | Owner | Status | Gate Requirement |
| :--- | :--- | :--- | :--- | :--- |
| **R1** | Literature Review | AGY | 🟡 In Progress | Gate 1: Human scope confirmation |
| **R2** | Gap Identification | AGY | ⚪ Pending R1 | Automatic verification |
| **R3** | Hypothesis Generation | AGY | ⚪ Pending R2 | Gate 2: Hypothesis approval |
| **R4** | Methodology Design | AGY | ⚪ Pending R3 | Gate 3: Math & architecture approval |
| **R5** | Baseline Implementation | Codex | 🟢 Completed | Validated (`experiments/run_sequential_ft.py`) |
| **R6** | Proposed Method Code | Codex | ⚪ Pending R4 | Gate 4: Code review approval |
| **R7** | Experiment Execution | Codex | ⚪ Pending R6 | Gate 5: Compute & GPU execution approval |
| **R8** | Evaluation & Ablation | Codex + AGY | ⚪ Pending R7 | Automatic metric verification |
| **R9** | Scientific Writing | AGY | ⚪ Pending R8 | Gate 6: Pre-submission human review |

---

## 3. Active Handoff

- **Active Handoff ID**: `HO-001`
- **From**: AGY (Research Planning & Setup)
- **To**: Codex (Smoke Test & Engineering Validation)
- **Status**: 🟢 Completed (Logged in `reports/smoke-test-codex.log`)
- **Next Transition**: AGY initiates Stage R1 Literature Review (`workflow/TASKS.md` Task `T-003`)
- **Artifact**: `workflow/HANDOFF.md`

---

## 4. Current Blockers & Risks

- **Compute Gating**: Any full multi-task GPU run (e.g. 8-task FewRel Track A with full BERT backbone) must receive explicit human confirmation prior to invocation.
- **Dependency Drift**: PyTorch and HuggingFace Transformers versions must be pinned in `.venv` to prevent subtle changes in random seeding across tasks.
