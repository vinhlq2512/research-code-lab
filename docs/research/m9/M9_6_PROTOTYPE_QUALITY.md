# M9.6 / P — Cải thiện Chất lượng Prototype (Retrieval & Prompted NCM)

## 1. Động cơ và Giả thuyết

- **Vấn đề trong `DT-C4.4`:**
  1. Trên Dev Fold 4, mỗi quan hệ chỉ có **4 support shots** (`5` ở confirmation). Hiện tại cả `SemanticPrototypeBank` (retrieval) lẫn `ExpandableCosineClassifier.ncm_prototypes` (prompted NCM) đều dùng chung 1 phép gộp đơn giản: chuẩn hóa L2 từng mẫu rồi lấy trung bình (`mean`: normalized-before-mean).
  2. Trung bình đều 4 mẫu dễ bị nhiễu bởi mẫu ngoại lai (outlier shot) hoặc phương sai ước lượng lớn -> gây **`11/80` lỗi `gold_absent` (`R@5 = 86,25%`)** ở retrieval và **`22/80` lỗi rerank (`Cond = 68,12%`)** ở nhánh prompted NCM.
- **Giả thuyết:** Nâng chất lượng prototype đúng không gian (tách biệt retrieval space và prompted NCM space, **bảo toàn tuyệt đối các prototype cũ / zero centroid drift**) sẽ cải thiện `Recall@5` hoặc `Conditional Accuracy` và `Whole T8`.
- **$H_0$:** Không tăng `Recall@5` hoặc `Conditional Accuracy` ở đúng không gian biểu diễn so với `mean-only`.

---

## 2. Thiết kế Screening (`4` biến thể trên Fold 4, Seed 2021)

| Mã biến thể | Config YAML | Retrieval Space | Prompted NCM Space | Freeze / Memory Policy |
|---|---|---|---|---|
| **`M9.0` (Ref)** | `m7_4_dt_c4_4_tree_rerank_fewrel_5shot_seed2021.yaml` | `mean` (before-mean) | `mean` (`alpha = 0`) | Baseline |
| **`P-AFTER`** *(Run 1)* | `m9_6_p_after_fewrel_fold4_seed2021.yaml` | `after_mean` | `after_mean` | `0` extra bytes, old frozen |
| **`P-WEIGHT`** *(Run 2)* | `m9_6_p_weight_fewrel_fold4_seed2021.yaml` | `weighted_support` ($\tau=4$) | `weighted_support` ($\tau=4$) | `0` extra bytes, old frozen |
| **`P-SEM`** *(Run 3)* | `m9_6_p_sem_fewrel_fold4_seed2021.yaml` | `mean` + `0,25` text desc (M7.5) | `mean` | Encode `relation_names` lúc train task, bỏ ngay sau registration (`0` extra bytes) |
| **`P-HIER`** *(Run 4)* | `m9_6_p_hier_fewrel_fold4_seed2021.yaml` | `mean` | Shrink $\alpha=0,20$ về cluster NCM | Chỉ sửa row mới `current_relation_ids`, **old `ncm_prototypes` bất biến tuyệt đối** (`0` drift) |

*(Sẵn sàng thêm config [P-WSHR](../../../configs/dynatree_cre/m9_6_p_wshrink_fewrel_fold4_seed2021.yaml) cho shrinkage về `learned_weight` nếu `P-HIER` cho tín hiệu dương.)*

---

## 3. Tiêu chí nghiệm thu (DoD)

- **Gate 0 ([test_m9_6_prototype_quality.py](../../../tests/dynatree_cre/test_m9_6_prototype_quality.py)):** Default `mean / alpha=0` khớp tuyệt đối `DT-C4.4`; old NCM/retrieval prototypes bất biến bit-for-bit qua các task (zero centroid drift); bộ nhớ `persistent_prototype_bytes` không đổi.
- **Colab Notebook:** [m9_6_colab_prototype_quality_seed2021.ipynb](../../../notebooks/m9_6_colab_prototype_quality_seed2021.ipynb) chạy 4 lượt sàng lọc kèm `--rerank-sweep` & diagnostics, xuất `m9_6_colab_results.zip`.
