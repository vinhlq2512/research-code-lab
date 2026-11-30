# M9.8 / C — Tổ hợp Thành phần, Leave-One-Out & Đối chứng Enhanced Flat

## 1. Động cơ và Giả thuyết

- **Tổng kết các tín hiệu dương từ sàng lọc M9.1–M9.7 (Fold 4, Seed 2021):**
  1. **`SC-K3-SEM` (M9.7 — `ACCEPT_FOR_CONFIRMATION`):** Multi-parent semantic mixture (`top_k_semantic`, `K=3`, `tau=0,2`, `freeze_old=True`) đạt `60,00%` Whole T8 (`+1,25%`), `11,43%` Fgt (`-1,43%`), `65,37%` AIA (`+1,43%`), `69,57%` Cond T8 (`lost=0`).
  2. **`R-L2-1e2` (M9.5 — `NEEDS_MORE_EVIDENCE`):** Regularization $L_2$ lên leaf prompt đang học ($\lambda=0{,}01$) đạt `60,00%` Whole T8, `10,00%` Fgt (`-2,86%`), `69,57%` Cond T8.
  3. **`MinMax` Fusion (M9.1 — Positive offline rescoring):** `rerank_score_norm: "minmax"` cải thiện phân tách ứng viên trên `DT-C4.4` (`58,75% -> 60,00%`).
  4. **`P-SEM` Retrieval (M9.6 — `NEEDS_MORE_EVIDENCE` ở retrieval):** Trộn `description_weight = 0,25` vào retrieval nâng `R@5` từ `86,25% -> 91,25%` (`GoldAbs: 11 -> 7`), nhưng khi đứng riêng thiếu `SC`/`L2`/`MinMax` làm `Cond T8` tụt (`68,12% -> 63,01%`).
- **Giả thuyết M9.8 / C:**
  1. Tổ hợp các thành phần đã chứng minh tín hiệu dương (`C-CORE`: `SC + L2 + MinMax`, và `C-FULL`: `SC + L2 + P-SEM + MinMax`) có tác dụng cộng hưởng hoặc bổ trợ lẫn nhau để vượt từng thành phần đơn lẻ và vượt `DT-C4.4`.
  2. Thành phần cây phân cấp + multi-parent (`root` + `SC-K3-SEM` + `hybrid_tree_routing`) đóng góp thực chất vượt **cả 2 đối chứng Enhanced Flat**:
     - **Natural Enhanced Flat (`C-FLAT-CORE-NAT`):** `DT-C2.1` (`flat_soft_topk`, `gamma=0`, không `root`/không `cluster`) nhưng được hưởng **cùng `L2 + MinMax`**.
     - **Retrieval-Matched Enhanced Flat (`C-FLAT-CORE-RM`, `C-FLAT-FULL-RM`):** Flat prompts (không `root`/không `cluster`) dùng **đúng cùng Top-K candidates (`hybrid_tree_routing`, `gamma=0,25`, cùng/không `P-SEM`)** và cùng `L2 + MinMax`, cô lập thuần túy đóng góp của **hierarchical prompt composition**.
- **$H_0$:** Enhanced Flat ngang bằng hoặc vượt Combined Hierarchy, hoặc các thành phần triệt tiêu nhau (negative transfer) khiến tổ hợp không vượt thành phần đơn lẻ / baseline.

---

## 2. Thiết kế Thí nghiệm Đóng băng (`8` runs trên Fold 4, Seed 2021)

Toàn bộ 8 config dùng chung `seed=2021`, `support_holdout_index=4`, `epochs=15`, `rerank_score_norm=minmax` (kèm đối chứng offline `zscore` từ `candidate_diagnostics.jsonl.gz` để đủ toàn bộ **Leave-One-Out** cho cả `MinMax`).

| Mã biến thể | Config YAML | Role | Hierarchy Prompts | `SC-K3-SEM` | `L2 (0.01)` | `P-SEM (0.25)` | Routing |
|---|---|---|---:|---:|---:|---:|---|
| **`C-CORE`** *(Run 1)* | `m9_8_c_core_fewrel_fold4_seed2021.yaml` | Core Combo | Yes | Yes | Yes | No | `hybrid (0.25)` |
| **`C-CORE-NO-SC`** *(Run 2)* | `m9_8_c_core_no_sc_fewrel_fold4_seed2021.yaml` | LOO-SC (`C-CORE`) | Yes | **No** | Yes | No | `hybrid (0.25)` |
| **`C-CORE-NO-L2`** *(Run 3)* | `m9_8_c_core_no_l2_fewrel_fold4_seed2021.yaml` | LOO-L2 (`C-CORE`) | Yes | Yes | **No** | No | `hybrid (0.25)` |
| **`C-FLAT-CORE-NAT`** *(Run 4)* | `m9_8_c_flat_core_nat_fewrel_fold4_seed2021.yaml` | Natural Flat (`C-CORE`) | **No** | **No** | Yes | No | `flat_soft_topk (0.0)` |
| **`C-FLAT-CORE-RM`** *(Run 5)* | `m9_8_c_flat_core_rm_fewrel_fold4_seed2021.yaml` | Retrieval-Match Flat (`C-CORE`) | **No** | **No** | Yes | No | `hybrid (0.25)` |
| **`C-FULL`** *(Run 6)* | `m9_8_c_full_fewrel_fold4_seed2021.yaml` | Full Combo | Yes | Yes | Yes | **Yes** | `hybrid (0.25)` |
| **`C-FULL-NO-SC`** *(Run 7)* | `m9_8_c_full_no_sc_fewrel_fold4_seed2021.yaml` | LOO-SC (`C-FULL`) | Yes | **No** | Yes | Yes | `hybrid (0.25)` |
| **`C-FLAT-FULL-RM`** *(Run 8)* | `m9_8_c_flat_full_rm_fewrel_fold4_seed2021.yaml` | Retrieval-Match Flat (`C-FULL`) | **No** | **No** | Yes | Yes | `hybrid (0.25)` |

*(Các config đơn lẻ `R-L2-1e2`, `SC-K3-SEM`, `P-SEM`, `DT-C4.4` với `zscore` đã có kết quả Colab xác minh tại M9.0/M9.5/M9.6/M9.7.)*

---

## 3. Tiêu chí nghiệm thu (DoD)

- **Gate 0 ([test_m9_8_combination.py](../../../tests/dynatree_cre/test_m9_8_combination.py)):**
  - CLI `--rerank-score-norm`, 8 config đóng băng đồng bộ tham số training/seed trước khi chạy Colab.
  - Bất biến **Retrieval-Match Control**: trên cùng task stream, `C-FLAT-CORE-RM` tạo Top-K retrieval candidates giống hệt `C-CORE` (`retrieval_all_top1_acc` và `recall@5` bằng nhau tuyệt đối).
  - Enhanced Flat (`use_root_prompt=False`, `use_cluster_prompts=False`) tương thích hoàn toàn với `leaf_l2_lambda=0.01`, `minmax`, `prompt_statistics`, `error_analysis` và checkpoint resume.
- **Colab Notebook:** [m9_8_colab_combination_seed2021.ipynb](../../../notebooks/m9_8_colab_combination_seed2021.ipynb) chạy 8 runs kèm `--rerank-sweep`, diagnostics và đối chiếu `MinMax` vs `Z-score`, xuất `m9_8_colab_results.zip`.

---

## 4. Kết quả thực nghiệm trên Colab

*(Chờ chạy trên Colab T4 từ notebook [m9_8_colab_combination_seed2021.ipynb](../../../notebooks/m9_8_colab_combination_seed2021.ipynb) và đồng bộ `m9_8_colab_results.zip`.)*
