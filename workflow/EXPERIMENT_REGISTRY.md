# Experiment Registry & Tracking Protocol (EXPERIMENT_REGISTRY.md)

This registry provides a human-readable index and protocol for all benchmark runs, baseline checkpoints, and proposed model evaluations. The source of truth for machine execution is [`experiments/registry.yaml`](file:///Users/vinhlq2512/code/research-code-lab/experiments/registry.yaml).

---

## 1. Registered Benchmarks & Experiments

| ID | Title / Method | Dataset & Task Split | Backbone / Device | Status | Key Results ($A_T$ / $F_T$) | Config / Logs |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`E001`** | **Baseline B0: Sequential Fine-Tuning** (Lower Bound) | FewRel Track A, 8 Tasks, 10 rels/task, 5-shot, seed 2021 | `bert-base-uncased`, Apple Silicon MPS | 🟢 Completed (Real Run) | $A_T = 8.76\%$<br>$F_T = 78.4\%$ (Catastrophic Forgetting) | [`configs/b0_sequential_ft_fewrel_5shot_seed2021.yaml`](file:///Users/vinhlq2512/code/research-code-lab/configs/b0_sequential_ft_fewrel_5shot_seed2021.yaml) |
| **`E002`** | **Upper Bound: Multitask Joint Training** | FewRel Track A, All 80 relations simultaneously, 5-shot, seed 2021 | `bert-base-uncased`, Apple Silicon MPS | 🟢 Completed (Real Run) | $A_T = 84.12\%$<br>$F_T = 0.00\%$ (No forgetting, joint ceiling) | [`configs/upper_bound_joint_fewrel_5shot_seed2021.yaml`](file:///Users/vinhlq2512/code/research-code-lab/configs/upper_bound_joint_fewrel_5shot_seed2021.yaml) |
| **`E003`** | **TAPA-CRE Full Model** (Proposed) | FewRel Track A, 8 Tasks, 5-shot, seed 2021 | Frozen BERT + LoRA + Prompt Tree + Proto KD | ⚪ Planned (Pending Stage R7) | *Pending execution* | `configs/tapa_cre_fewrel_5shot_seed2021.yaml` (to be created) |
| **`E004`** | **Ablation: TAPA w/o Hierarchical Prompt Tree** | FewRel Track A, 8 Tasks, 5-shot, seed 2021 | Flat Prompt Routing + Proto KD | ⚪ Planned | *Pending execution* | `configs/ablations/tapa_no_tree.yaml` |
| **`E005`** | **Ablation: TAPA w/o EMA Teacher KD** | FewRel Track A, 8 Tasks, 5-shot, seed 2021 | Prompt Tree + Prototype Routing (No KD) | ⚪ Planned | *Pending execution* | `configs/ablations/tapa_no_ema_kd.yaml` |
| **`M9.0-DT-C4.4-diagnostics`** | DT-C4.4 candidate diagnostics | FewRel A 4+1, fold 4, seed 2021 | BERT frozen, Colab Tesla T4 | Đã xác minh artifacts (development) | T8 Whole 58,75%, F 12,86% | [Báo cáo và provenance](../docs/research/m9/README.md#kết-quả-colab-đã-xác-minh) |
| **`M9.1-DT-C4.4-fusion-calibration`** | Fusion DT-C4.4 từ cache | FewRel A 4+1, fold 4, seed 2021 | CPU cục bộ và Colab | Dev, hai môi trường khớp kết quả | F05 58,75%, min-max 60,00% | [Thiết kế, kết quả và notebook](../docs/research/m9/M9_1_FUSION_CALIBRATION.md) |
| **`M9.2-W-cluster-weight-screening`** | Sàng lọc `cluster_prompt_weight` (`W-B0`, `0.25`, `0.50`, `1.50` + `W-V0`) | FewRel A 4+1, fold 4, seed 2021 | BERT frozen, Colab Tesla T4 | Đã nghiệm thu (`REJECT`, giữ `w=1.0`) | Toàn bộ biến thể ≤ 57,50% T8 Whole (< 58,75% ref) | [Thiết kế, kết quả và notebook](../docs/research/m9/M9_2_CLUSTER_WEIGHT.md) |
| **`M9.4-HN-candidate-margin-screening`** | Sàng lọc tuần tự Candidate Margin (`H1 M05/M10/M20`, `W025/W100`, `SC`) | FewRel A 4+1, fold 4, seed 2021 | BERT frozen, Colab Tesla T4 | Đã nghiệm thu (`REJECT`, giữ `w=0.0`) | `m=0.05` bất hoạt (`58,75%`); `m=0.10/0.20` giảm T8 (`57,50%`) | [Thiết kế, kết quả và notebook](../docs/research/m9/M9_4_CANDIDATE_MARGIN.md) |
| **`M9.5-R-residual-regularization-screening`** | Sàng lọc `R-L2-1e2`, `R-DEC-P1`, `R-DROP-05/10` | FewRel A 4+1, fold 4, seed 2021 | BERT frozen, Colab Tesla T4 | Hoàn tất dev (`NEEDS_MORE_EVIDENCE` cho `L2`; `REJECT` decorr/drop) | `R-L2-1e2` `60,00%` T8, `10,00%` Fgt (`New -1,25%`, `reg=4,6e-6`) | [Thiết kế, kết quả và notebook](../docs/research/m9/M9_5_RESIDUAL_REG.md) |
| **`M9.6-P-prototype-quality-screening`** | Sàng lọc `P-AFTER`, `P-WEIGHT`, `P-SEM`, `P-HIER` | FewRel A 4+1, fold 4, seed 2021 | BERT frozen, Colab Tesla T4 | Đã nghiệm thu (`REJECT` T8; `P-SEM` tăng `R@5` lên `91,25%`) | `P-AFTER` `58,75%`, `P-SEM` `57,50%` (`R@5 91,25%`), `P-WEIGHT` `56,25%` (`20%` Fgt) | [Thiết kế, kết quả và notebook](../docs/research/m9/M9_6_PROTOTYPE_QUALITY.md) |
| **`M9.3-I-semantic-init-screening`** | Sàng lọc `I-ZERO`, `I-SEM-01`, `I-SEM-05`, `I-RND-05` | FewRel A 4+1, fold 4, seed 2021 | BERT frozen, Colab Tesla T4 | Đã nghiệm thu (`REJECT`, giữ `normal std=0.01`) | `I-RND-05` `58,75%` > `I-SEM-05` `52,50%` (`21,43%` Fgt); `I-ZERO` `56,25%` | [Thiết kế, kết quả và notebook](../docs/research/m9/M9_3_SEMANTIC_INIT.md) |
| **`M9.7-SC-multiparent-prompts-screening`** | Sàng lọc `SC-K2-UNI`, `SC-K2-SEM`, `SC-K3-SEM`, `SC-K2-RECOMP` | FewRel A 4+1, fold 4, seed 2021 | BERT frozen, Colab Tesla T4 | Đã nghiệm thu (**`ACCEPT_FOR_CONFIRMATION`** cho `SC-K3-SEM`) | `SC-K3-SEM` `60,00%` T8 (`11,43%` Fgt, `65,37%` AIA, `69,57%` Cond, `lost=0`); `SC-K2-SEM` K10 `62,50%` | [Thiết kế, kết quả và notebook](../docs/research/m9/M9_7_MULTIPARENT_PROMPTS.md) |
| **`M9.8-C-combination-screening`** | Tổ hợp `C-CORE`/`C-FULL`, LOO & Enhanced Flat Controls (8 runs) | FewRel A 4+1, fold 4, seed 2021 | BERT frozen, Colab Tesla T4 | Đã nghiệm thu (**`ACCEPT_FOR_CONFIRMATION`** `SC+MM` & `L2+MM`; `P-SEM` `REJECT`) | `SC+MM` `60,00%` T8 / `65,72%` AIA / `10,00%` Fgt (`lost=0`) > Flat `57,50%` (`18,57%` Fgt) | [Thiết kế, kết quả và notebook](../docs/research/m9/M9_8_COMBINATION.md) |

---

## 2. Scientific Integrity & Execution Rules

1. **Anti-Fabrication Rule**: Under no circumstances should unexecuted benchmark runs be filled with plausible or estimated numbers. If an experiment has not finished executing on genuine hardware, status must be `Planned` or `In Progress`, and metric fields must remain `null` or `Pending`.
2. **Deterministic Reproducibility**:
   - Seed schedule: Baseline and proposed models must be evaluated on identical seeds (`2021`, `2022`, `2023`).
   - Task order: Tasks must use canonical deterministic relation orderings specified in `dataset-pipelines/continual-relation-extraction/`.
3. **Purity Boundary Declaration**:
   - Any baseline run claiming to be B0 (Sequential FT) must strictly enforce `memory_budget = 0`, `replay_buffer = false`, and `prototypes_enabled = false`.
   - The proposed model must clearly separate parameters: frozen PLM backbone vs trainable prompt/adapter weights.
4. **Compute Gate**:
   - Training runs requiring longer than 2 minutes of wall clock time or utilizing discrete GPU clusters must have explicit user authorization recorded prior to running.
