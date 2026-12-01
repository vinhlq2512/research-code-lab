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

---

## 4. Kết quả thực nghiệm trên Colab (Tesla T4, Fold 4, Seed 2021)

- **Nguồn bundle:** `m9_6_colab_results.zip` (`SHA-256: c363e45515a2f0adf19a142065123e8a30247aadeeddaee87572a3e5939caeae`), code commit `cbdaae4`, `dataset_fingerprint: 9d4ade6ae0`, toàn bộ 4 lượt chạy đạt `reference_parity = True` ở cả 8 stages.

| Variant | Whole T8 | AIA | Fgt | New-Arrival | T8 Old / New | R@5 | GoldAbs | MRR | Cond T8 | Prompted T8 | WithinErr | ProtoMem | K3/5/10 Fusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`DT-C4.4` (Ref)** | **`58,75%`** (`47/80`) | `63,94%` | **`12,86%`** | `70,00%` | **`58,57%`** `/ 60,00%` | `86,25%` | `11` | `0,7053` | **`68,12%`** | **`52,50%`** | `22` | `966,0 KB` | — |
| **`P-AFTER`** (`20261129T160911Z`) | **`58,75%`** (`47/80`) | `63,94%` | **`12,86%`** | `70,00%` | `58,57% / 60,00%` | `86,25%` | `11` | `0,7053` | **`68,12%`** | **`52,50%`** | `22` | `966,0 KB` | `58,8 / 58,8 / 55,0` |
| **`P-WEIGHT`** (`20261129T161248Z`) | `56,25%` (`45/80`) | **`67,52%`** | `20,00%` | **`72,50%`** | `55,71% / 60,00%` | `83,75%` | `13` | `0,6949` | `67,16%` | `46,25%` | `29` | `966,0 KB` | `56,2 / 56,2 / 55,0` |
| **`P-SEM`** (`20261129T161632Z`) | `57,50%` (`46/80`) | `65,42%` | `15,71%` | `70,00%` | `57,14% / 60,00%` | **`91,25%`** | **`7`** | **`0,7104`** | `63,01%` | `48,75%` | **`21`** | `966,0 KB` | `57,5 / 57,5 / 56,2` |
| **`P-HIER`** (`20261129T162016Z`) | `57,50%` (`46/80`) | `63,57%` | **`12,86%`** | `68,75%` | `57,14% / 60,00%` | `86,25%` | `11` | `0,7053` | `66,67%` | `51,25%` | `24` | `966,0 KB` | `56,2 / 57,5 / 55,0` |

- **Support Gap không đổi:** Cả 4 biến thể đều đạt `100,00%` fit vs `60,00%` holdout tại `T8`.

---

## 5. Phân tích & Kết luận M9.6 (`REJECT` standalone / `NEEDS_MORE_EVIDENCE` cho retrieval `P-SEM`)

1. **`P-AFTER` (`REJECT`):** Trùng khớp tuyệt đối với `DT-C4.4` (`gained=[], lost=[]`) do biểu diễn entity-pair từ BERT đóng băng đã gần chuẩn đơn vị.
2. **`P-WEIGHT` (`REJECT`):** Đẩy mạnh `T1–T3` (`80%/75%/80%`, `AIA = 67,52%`, `New-Arrival = 72,50%`), nhưng làm Forgetting vọt lên **`20,00%`** (`+7,14` pp > Gate 2), giảm `R@5` (`83,75%`) và tụt `Whole T8` xuống `56,25%`.
3. **`P-HIER` (`REJECT`):** Giữ nguyên Forgetting (`12,86%`, chứng minh 0 centroid drift trên old NCM), nhưng kéo prototype mới về trung bình cụm làm nhòe phân biệt cùng cụm (`PromptedMargins all: +0,024 -> +0,018`, `WithinErr: 22 -> 24`, `Whole T8: 57,50%`).
4. **`P-SEM` (`NEEDS_MORE_EVIDENCE` cho nhánh retrieval / `REJECT` đứng riêng):** Nâng `R@5` từ `86,25% -> 91,25%` (`+5,00%`, giảm `gold_absent` từ `11 -> 7`) và tăng `AIA` (`+1,48%`), nhưng 4 mẫu khó mới được kéo vào Top-5 bị nhánh prompted NCM đánh sai (`rerank_failed` tăng `22 -> 27`, `Cond T8` giảm `68,12% -> 63,01%`, `Fgt` lên `15,71%`, `Whole T8 = 57,50%`).

