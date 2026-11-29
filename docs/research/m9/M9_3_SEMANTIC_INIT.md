# M9.3 / I — Khởi tạo Residual Semantic Prompt & Đối chứng Norm-Matched

## 1. Động cơ và Giả thuyết

- **Vấn đề trong `DT-C4.4` (`normal`, std `0,01`):**
  1. Trong nhánh residual tree prompt $p_{\text{eff}}(c) = p_{\text{root}} + p_{\text{cluster}}(k) + p_{\text{leaf}}(c)$, leaf prompt mới $p_{\text{leaf}}(c)$ hiện được khởi tạo ngẫu nhiên (`normal`, std `0,01`, kỳ vọng chuẩn L2 $\approx 0{,}784$ với shape `(8, 768)`).
  2. Do mỗi quan hệ mới ở Fold 4 chỉ học qua `15` epoch trên **4 support shots**, khởi tạo ngẫu nhiên có thể làm hội tụ đầu kỳ chậm hoặc hướng tối ưu ban đầu lệch khỏi ngữ nghĩa tên quan hệ — hoặc ngược lại, nếu norm khởi tạo lớn giúp bước tối ưu ban đầu ổn định hơn mà không cần ngữ nghĩa.
- **Giả thuyết:**
  1. Khởi tạo **causal semantic description residual (`semantic_desc`)**: trích frozen BERT word embeddings cho tên quan hệ thuộc **seen relations** của task hiện tại (tránh mọi rò rỉ tương lai), tiling/lấy trung bình thành `(L_leaf, d)`, trừ centroid của các description đã thấy (`seen_desc_sum / seen_desc_count`, trừ trước/sau cập nhật một cách nhân quả theo seen stream) để tránh hướng chung đè lên $p_{\text{root}} + p_{\text{cluster}}$, chuẩn hóa đơn vị rồi nhân hệ số scale $\eta \cdot \text{target\_norm}_{\text{normal}}$ ($\eta \in \{0{,}01, 0{,}05, 0{,}10\}$).
  2. So sánh công bằng qua 2 đối chứng bắt buộc:
     - `zero_leaf`: triệt tiêu mọi nhiễu khởi tạo ở lá ($p_{\text{leaf}} = 0$).
     - `random_norm_matched`: hướng ngẫu nhiên chuẩn hóa có **đúng cùng chuẩn L2** với `semantic_desc` ở $\eta$ tương ứng, tách bạch tác động của **hướng ngữ nghĩa** khỏi **độ lớn chuẩn khởi tạo**.
- **$H_0$:** Tín hiệu `semantic_desc` không vượt `normal` / `zero_leaf` / `random_norm_matched` về tốc độ hội tụ, `Conditional Accuracy`, `Prompted T8`, hay `Whole T8`.

---

## 2. Thiết kế Triển khai & Screening (`4` runs trên Fold 4, Seed 2021)

- **Kiến trúc & Bảo toàn nhân quả (`prompt_bank.py`, `trainer.py`):**
  - Không gian `WordEmbeddings` (`768-d`) khác với `BERT Entity-Pair Hidden` (`1536-d`), nên tách hẳn `seen_desc_sum` / `seen_desc_count` trong `HierarchicalPromptBank` (`extra_state`) để dùng đúng frozen token embedding `word_embedding_weight` (`768-d`), **chỉ cập nhật từ seen relations của task hiện tại** và lưu/khôi phục nguyên vẹn qua checkpoint (`checkpoint.py`).
  - Chuẩn tham chiếu: $\text{target\_norm} = 0{,}01 \times \sqrt{L_{\text{leaf}} \cdot d}$ (với `(8, 768)` $\Rightarrow 0{,}78384$).
    - $\eta = 0{,}01 \Rightarrow \|p_{\text{leaf}}^{(0)}\| \approx 0{,}784$ (bằng đúng kỳ vọng `normal` std `0,01`).
    - $\eta = 0{,}05 \Rightarrow \|p_{\text{leaf}}^{(0)}\| \approx 3{,}919$.
    - $\eta = 0{,}10 \Rightarrow \|p_{\text{leaf}}^{(0)}\| \approx 7{,}838$.
  - Theo dõi trước/sau trong `metrics.json`: `leaf_init_stats` (`strategy`, `eta`, `mean_init_norm`, `mean_post_norm`, `mean_init_to_post_cosine`) và `epoch_losses` (`e0 -> e4 -> e14`).

| Mã biến thể | Config YAML | `init_strategy` | `semantic_init_eta` | Ghi chú đối chứng |
|---|---|---|---:|---|
| **`M9.0` (Ref)** | `m7_4_dt_c4_4_tree_rerank_fewrel_5shot_seed2021.yaml` | `normal` | `—` | Baseline std `0,01` ($\|p_{\text{leaf}}^{(0)}\| \approx 0{,}784$) |
| **`I-ZERO`** *(Run 1)* | `m9_3_i_zero_leaf_fewrel_fold4_seed2021.yaml` | `zero_leaf` | `—` | Không nhiễu khởi tạo ở lá ($\|p_{\text{leaf}}^{(0)}\| = 0$) |
| **`I-SEM-01`** *(Run 2)* | `m9_3_i_sem_01_fewrel_fold4_seed2021.yaml` | `semantic_desc` | `0.01` | Semantic cùng norm với `normal` ($\approx 0{,}784$) |
| **`I-SEM-05`** *(Run 3)* | `m9_3_i_sem_05_fewrel_fold4_seed2021.yaml` | `semantic_desc` | `0.05` | Semantic scale $5\times$ ($\approx 3{,}919$) |
| **`I-RND-05`** *(Run 4)* | `m9_3_i_rnd_05_fewrel_fold4_seed2021.yaml` | `random_norm_matched` | `0.05` | **Đối chứng ngẫu nhiên đúng bằng norm** ($\approx 3{,}919$) |

*(Các config bổ sung nếu cần follow-up: [I-ESTATS](../../../configs/dynatree_cre/m9_3_i_estats_fewrel_fold4_seed2021.yaml), [I-SEM-10](../../../configs/dynatree_cre/m9_3_i_sem_10_fewrel_fold4_seed2021.yaml), [I-RND-10](../../../configs/dynatree_cre/m9_3_i_rnd_10_fewrel_fold4_seed2021.yaml).)*

---

## 3. Tiêu chí nghiệm thu (DoD)

- **Gate 0 ([test_m9_3_semantic_init.py](../../../tests/dynatree_cre/test_m9_3_semantic_init.py)):**
  - Config & checkpoint compatibility với M7/M8/M9.
  - Causal centroid subtraction chỉ dùng seen relations (tập trung kiểm tra không phụ thuộc unseen future tasks; tổng 2 leaf cùng thấy bằng `0` sau trừ centroid).
  - `random_norm_matched` khớp exact norm với `semantic_desc` ở cùng $\eta$.
  - Ghi nhận `leaf_init_stats` (norm trước/sau, cosine dịch chuyển) và `epoch_losses` qua từng task; resume checkpoint khôi phục `seen_desc_sum`/`seen_desc_count` cho parity tuyệt đối.
- **Colab Notebook:** [m9_3_colab_semantic_init_seed2021.ipynb](../../../notebooks/m9_3_colab_semantic_init_seed2021.ipynb) chạy 4 runs (`I-ZERO`, `I-SEM-01`, `I-SEM-05`, `I-RND-05`) kèm `--rerank-sweep` & diagnostics, xuất `m9_3_colab_results.zip`.

---

## 4. Kết quả thực nghiệm trên Colab (Tesla T4, Fold 4, Seed 2021)

- **Nguồn bundle:** `m9_3_colab_results.zip` (`SHA-256: b2770a497b9c5cd15c2243aa6314fe693be1c3fde9e9e6a9097a6d84b7a04dc3`), code commit `0b2ad1e7d32fb55d46125d19d040d5a2b9945f87`, `dataset_fingerprint: 9d4ade6ae0`, toàn bộ 4 lượt chạy đạt `matches_saved_aggregate = True` ở cả 8 stages và có `0` bước/lá bị zero-grad (`train_zero_prompt_grad_steps = 0`, `zero_grad_new_leaf_count = 0`).

| Variant | Whole T8 | AIA | Fgt | NewArr | T8 Old / New | Cond T8 | Prompted T8 | Within / Cross | Init $\to$ PostNorm (mean / T8) | InitCos (T8) | MeanLoss ($e_0 \to e_4 \to e_{14}$) | K3/5/10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| **`DT-C4.4` (Ref)** | **`58,75%`** (`47/80`) | `63,94%` | **`12,86%`** | `70,00%` | **`58,57%`** `/ 60,00%` | **`68,12%`** | **`52,50%`** | `22 / 11` | `~0,784` (`std=0.01`, normal) | `—` | `—` | — |
| **`I-ZERO`** (`20261129T164815Z`) | `56,25%` (`45/80`) | **`64,84%`** | `18,57%` | **`71,25%`** | `55,71% / 60,00%` | `65,22%` | `47,50%` | `25 / 10` | `0,000 -> 1,771` / `1,876` | `N/A` | `0,0771 -> 0,0265 -> 0,0083` | `56,2 / 56,2 / 55,0` |
| **`I-SEM-01`** (`20261129T165140Z`) | `52,50%` (`42/80`) | `62,06%` | `20,00%` | `70,00%` | `51,43% / 60,00%` | `60,87%` | `47,50%` | `28 / 10` | `0,784 -> 1,952` / `2,079` | `0,394` | `0,0836 -> 0,0282 -> 0,0082` | `52,5 / 52,5 / 51,2` |
| **`I-SEM-05`** (`20261129T165512Z`) | `52,50%` (`42/80`) | `64,13%` | `21,43%` | **`71,25%`** | `51,43% / 60,00%` | `60,87%` | `51,25%` | `29 / 9` | `3,919 -> 4,329` / `4,396` | `0,869` | `0,0916 -> 0,0368 -> 0,0135` | `55,0 / 52,5 / 52,5` |
| **`I-RND-05`** (`20261129T165845Z`) | **`58,75%`** (`47/80`) | `64,54%` | `14,29%` | `70,00%` | `57,14%` / **`70,00%`** | **`68,12%`** | `48,75%` | `24 / 9` | `3,919 -> 4,304` / `4,347` | `0,898` | `0,1006 -> 0,0335 -> 0,0107` | `57,5 / 58,8 / 58,8` |

- **Retrieval invariant:** Do khởi tạo leaf prompt không đổi `SemanticPrototypeBank`, cả 4 lượt đều giữ nguyên `R@5 = 86,25%`, `GoldAbs = 11`, `MRR = 0,7053`.
- **Whole trajectory (`T1 -> T8`) & `gained/lost` so với `DT-C4.4` (`47/80`):**
  - `DT-C4.4 (Ref)`: `[70.00, 65.00, 73.33, 62.50, 60.00, 63.33, 58.57, 58.75]`
  - `I-ZERO`: `[70.00, 70.00, 76.67, 62.50, 60.00, 63.33, 60.00, 56.25]` (`gained=0, lost=2` ở Task 2)
  - `I-SEM-01`: `[70.00, 70.00, 73.33, 60.00, 58.00, 58.33, 54.29, 52.50]` (`gained=0, lost=5` ở T0/T1/T2)
  - `I-SEM-05`: `[80.00, 65.00, 70.00, 62.50, 64.00, 63.33, 55.71, 52.50]` (`gained=1` ở T5, `lost=6` ở T0/T2/T4/T5)
  - `I-RND-05`: `[70.00, 65.00, 73.33, 62.50, 62.00, 63.33, 61.43, 58.75]` (`gained=1` ở T7, `lost=1` ở T2; `Support Holdout T8 = 70,00%` vs `60,00%`)
- **T8 Epoch Loss (`e0 -> e4 -> e14`):** `I-ZERO` `0,1447 -> 0,0701 -> 0,0220`, `I-SEM-01` `0,1626 -> 0,0708 -> 0,0200`, `I-SEM-05` `0,1488 -> 0,0843 -> 0,0309`, `I-RND-05` `0,1784 -> 0,0849 -> 0,0279`.

---

## 5. Phân tích & Kết luận M9.3 (`REJECT`)

1. **Đối chứng Norm-Matched bác bỏ giả thuyết ngữ nghĩa:** Tại cùng độ lớn $\eta = 0{,}05$ ($\|p_{\text{leaf}}^{(0)}\| = 3{,}919$), biến thể ngẫu nhiên **`I-RND-05` đạt `58,75%` (`Fgt = 14,29%`, `Cond T8 = 68,12%`)**, vượt **`I-SEM-05` (`52,50%`, `Fgt = 21,43%`, `Cond T8 = 60,87%`)** tới **`+6,25` điểm phần trăm (`+5` mẫu)**.
2. **Tại sao `semantic_desc` có hại (`-6,25` pp ở cả $\eta = 0{,}01$ lẫn $0{,}05$):**
   - `word_embedding_weight` (`768-d`) nằm khác không gian với biểu diễn entity-pair ẩn của BERT đóng băng. Khởi tạo các quan hệ bằng vector word-embedding tên quan hệ tạo tương quan đầu kỳ giữa các quan hệ cùng chủ đề/từ khóa, đẩy `WithinErr` tăng từ `22` lên `28–29` và khiến Forgetting trên task cũ vọt lên **`20,00%–21,43%`**.
   - Với $\eta = 0{,}05$, leaf norm bị neo gần hướng khởi tạo (`InitCos T8 = 0,869`), khiến loss hội tụ chậm hơn (`e14 = 0,0309` so với `0,0200` của `I-SEM-01`) mà vẫn giữ sai lệch cùng cụm.
3. **`zero_leaf` & `normal`:** `I-ZERO` giảm loss train nhanh nhất (`MeanLoss e0 = 0,0771 -> e14 = 0,0083`) nhưng chỉ đạt `56,25%` (`Fgt = 18,57%`, `Prompted T8 = 47,50%`), chứng tỏ nhiễu đẳng hướng nhỏ `normal` (`std = 0,01`, $\approx 0{,}784$) giúp phá đối xứng tốt hơn `0` để bảo toàn phân biệt cũ (`Fgt = 12,86%`, `Prompted T8 = 52,50%`).
4. **Quyết định:** **`REJECT`** M9.3 (giữ nguyên `init_strategy: "normal"`, `init_std: 0.01` của `DT-C4.4`; dừng không cần chạy thêm `I-ESTATS` hay `eta=0.10`).
