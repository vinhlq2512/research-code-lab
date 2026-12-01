# M9.7 / SC — Tổ hợp Multi-Parent Soft Cluster Prompt (DAG Composition)

## 1. Động cơ và Giả thuyết

- **Vấn đề trong `DT-C4.4` (`hard parent`):**
  1. Mỗi leaf prompt $p_{\text{leaf}}(r)$ chỉ cộng duy nhất một cluster prompt cha cứng $p_{\text{cluster}}(k^*(r))$: $p_{\text{eff}}(r) = p_{\text{root}} + p_{\text{cluster}}(k^*(r)) + p_{\text{leaf}}(r)$.
  2. Các quan hệ ở biên cụm hoặc mang đa ngữ nghĩa (ví dụ giao thoa giữa 2–3 cụm ngữ nghĩa gần nhau) không tận dụng được tri thức từ các cụm lân cận, đồng thời 22/80 lỗi ở T8 rơi vào nhóm `rerank_failed` (`18` lỗi nằm ngay trong cùng cụm).
- **Giả thuyết:**
  1. Mở rộng cây thành cấu trúc **DAG ở mức relation prompt** (khác với query-level `soft_mix` của M5 vốn trộn không phân biệt theo query): mỗi quan hệ $r$ giữ một vector trọng số thưa chuẩn hóa $\sum_{j=1}^{K'} \alpha_{r,j} = 1$ ($\alpha_{r,j} \ge 0$, tối đa $K$ cha gồm cha chính $k^*(r)$ và tối đa $K-1$ cụm lân cận gần nhất tính theo cosine trên `seen` clusters tại thời điểm xuất hiện của $r$):
     $$p_{\text{eff}}(r) = p_{\text{root}} + w_c \sum_{j=1}^{K'} \alpha_{r,j}\, p_{\text{cluster}}(k_j) + p_{\text{leaf}}(r)$$
  2. Lưu `relation_parent_mixtures` và `relation_parent_mixture_version` vào `extra_state` của checkpoint (`checkpoint.py` tương thích ngược với M7/M8/M9).
  3. Đối chứng **Freeze vs Recompute**: mặc định `freeze_old_parent_mixtures = True` giữ nguyên mixture của quan hệ cũ khi cụm mới xuất hiện để tránh trôi biểu diễn so với NCM đã lưu; đối chứng `freeze_old_parent_mixtures = False` đánh giá tác động khi cho phép recompute mixture cũ qua các cụm mới tích lũy.
- **$H_0$:** Multi-parent mixture không vượt `hard parent` (`DT-C4.4`) trên `Whole T8` / `Cond T8` hoặc làm tăng `Forgetting`.

---

## 2. Thiết kế Screening (`4` runs trên Fold 4, Seed 2021)

| Mã biến thể | Config YAML | `cluster_parent_mode` | `top_k` | `freeze_old_parent_mixtures` | Ghi chú |
|---|---|---|---:|---:|---|
| **`M9.0` (Ref)** | `m7_4_dt_c4_4_tree_rerank_fewrel_5shot_seed2021.yaml` | `hard` | `1` | `true` | Baseline `1` cha cứng ($w=1{,}0$) |
| **`SC-K2-UNI`** *(Run 1)* | `m9_7_sc_k2_uni_fewrel_fold4_seed2021.yaml` | `top_k_uniform` | `2` | `true` | Top-2 cụm đồng đều ($0{,}5 / 0{,}5$) |
| **`SC-K2-SEM`** *(Run 2)* | `m9_7_sc_k2_sem_fewrel_fold4_seed2021.yaml` | `top_k_semantic` | `2` | `true` | Top-2 theo softmax cosine ($\tau=0{,}2$) |
| **`SC-K3-SEM`** *(Run 3)* | `m9_7_sc_k3_sem_fewrel_fold4_seed2021.yaml` | `top_k_semantic` | `3` | `true` | Top-3 theo softmax cosine ($\tau=0{,}2$) |
| **`SC-K2-RECOMP`** *(Run 4)* | `m9_7_sc_k2_recomp_fewrel_fold4_seed2021.yaml` | `top_k_semantic` | `2` | `false` | **Đối chứng recompute** mixture cũ |

---

## 3. Tiêu chí nghiệm thu (DoD)

- **Gate 0 ([test_m9_7_multiparent_prompts.py](../../../tests/dynatree_cre/test_m9_7_multiparent_prompts.py)):**
  - Validation `cluster_parent_mode`, `top_k >= 1`, `temperature > 0` và backward compatibility khi load checkpoint M7/M8/M9.
  - Bất biến DAG: `1 <= len(mix) <= K`, trọng số $\ge 0$ và $\sum \alpha = 1$, hard parent giữ bit-for-bit parity với `DT-C4.4`, `get_effective_prompt` khớp `compose_for_relation_ids`.
  - Lịch sử ổn định: `freeze_old_parent_mixtures=True` bảo toàn mixture cũ bất biến khi cụm mới sinh ra; `False` cập nhật hợp lệ; roundtrip checkpoint khôi phục nguyên vẹn `relation_parent_mixtures` & version + parity sau resume.
- **Colab Notebook:** [m9_7_colab_multiparent_prompts_seed2021.ipynb](../../../notebooks/m9_7_colab_multiparent_prompts_seed2021.ipynb) chạy 4 runs kèm `--rerank-sweep` & diagnostics, xuất `m9_7_colab_results.zip`.

---

## 4. Kết quả thực nghiệm trên Colab (Tesla T4, Fold 4, Seed 2021)

- **Nguồn bundle:** `m9_7_colab_results.zip` (`SHA-256: 652f21e590820084a24d5f3e641d02244a7e280d08bce3deae0cc532a2491c5f`), code commit `bab67f72421dd6ef2d515ada1fa5ff4d594fbd86`, `dataset_fingerprint: 9d4ade6ae0`, toàn bộ 4 lượt chạy đạt `matches_saved_aggregate = True` ở cả 8 stages, `0` bước zero-grad (`train_zero_prompt_grad_steps = 0`), và bộ nhớ tham số giữ nguyên `ProtoKB = 966,0 KB`, `PromptKB = 2.040,0 KB`.

| Variant | Whole T8 | AIA | Fgt | NewArr | T8 Old / New | Cond T8 | Prompted T8 | Within / Cross | Top1W / Entropy | MetaBytes | Train / T8 Lat | K3/5/10 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **`DT-C4.4` (Ref)** | `58,75%` (`47/80`) | `63,94%` | `12,86%` | `70,00%` | `58,57% / 60,00%` | `68,12%` | **`52,50%`** | `22 / 11` | `1,000 / 0,000` | `0 B` | `161,3s / 21,63ms` | — |
| **`SC-K2-UNI`** (`20261130T152811Z`) | `58,75%` (`47/80`) | `65,14%` | `12,86%` | `70,00%` | `58,57% / 60,00%` | `68,12%` | `50,00%` | `23 / 10` | `0,500 / 0,693` | `4.151 B` | `145,2s / 21,82ms` | `58,8 / 58,8 / 56,2` |
| **`SC-K2-SEM`** (`20261130T153132Z`) | **`60,00%`** (`48/80`) | `66,97%` | `14,29%` | `70,00%` | **`60,00%`** `/ 60,00%` | **`69,57%`** | `48,75%` | `22 / 10` | `0,859 / 0,366` | `6.611 B` | `166,3s / 22,16ms` | `58,8 / 60,0 /` **`62,5`** |
| **`SC-K3-SEM`** (`20261130T153519Z`) | **`60,00%`** (`48/80`) | `65,37%` | **`11,43%`** | `70,00%` | **`60,00%`** `/ 60,00%` | **`69,57%`** | `47,50%` | `22 / 10` | `0,805 / 0,566` | `9.663 B` | `166,1s / 21,89ms` | `56,2 / 60,0 / 60,0` |
| **`SC-K2-RECOMP`** (`20261130T153903Z`) | **`60,00%`** (`48/80`) | **`67,36%`** | `14,29%` | `70,00%` | **`60,00%`** `/ 60,00%` | **`69,57%`** | `48,75%` | `22 / 10` | `0,814 / 0,449` | `6.597 B` | `166,2s / 22,16ms` | `58,8 / 60,0 / 60,0` |

- **Retrieval & Support Gap:** Cả 4 lượt đều giữ nguyên `R@5 = 86,25%` (`GoldAbs = 11`, `MRR = 0,7053`) và `Support Gap = 100,00% fit / 60,00% holdout` ở T8.
- **Whole trajectory (`T1 -> T8`) & `gained/lost` so với `DT-C4.4` (`47/80`):**
  - `DT-C4.4 (Ref)`: `[70.00, 65.00, 73.33, 62.50, 60.00, 63.33, 58.57, 58.75]`
  - `SC-K2-UNI`: `[70.00, 65.00, 73.33, 62.50, 62.00, 66.67, 62.86, 58.75]` (`gained=1 (T1)`, `lost=1 (T2)`)
  - `SC-K2-SEM`: `[70.00, 70.00, 80.00, 65.00, 66.00, 63.33, 61.43, 60.00]` (`gained=1 (T1)`, **`lost=0`**)
  - `SC-K3-SEM`: `[70.00, 65.00, 73.33, 62.50, 64.00, 66.67, 61.43, 60.00]` (`gained=1 (T1)`, **`lost=0`**)
  - `SC-K2-RECOMP`: `[70.00, 70.00, 80.00, 65.00, 66.00, 65.00, 62.86, 60.00]` (`gained=1 (T1)`, **`lost=0`**)
- **Prompted score margins (`69` in-Top5 samples):** `SC-K3-SEM` đạt `mean_gold_margin = +0,0290`, `mean_correct_margin = +0,0671` (`RerankFail` giảm `22 -> 21`, `CrossErr` giảm `11 -> 10`).

---

## 5. Phân tích & Kết luận M9.7 (`ACCEPT_FOR_CONFIRMATION`)

1. **`SC-K3-SEM` (`K=3`, `top_k_semantic`, `tau=0.2`, `freeze_old=True`) đạt chuẩn toàn bộ Gate 0–3:**
   - **Gate 1:** Tăng `Whole T8` (`58,75% -> 60,00%`, `+1,25%`, `lost = 0`), tăng `AIA` (`63,94% -> 65,37%`, `+1,43%`), tăng `Cond T8` (`68,12% -> 69,57%`, `+1,45%`).
   - **Gate 2:** Giảm `Forgetting` xuống **`11,43%`** (`-1,43` pp tốt hơn `DT-C4.4`) và giữ nguyên `New-Arrival = 70,00%` (`0` suy giảm).
   - **Gate 3:** Latency gần như bất biến (`21,63ms -> 21,89ms/mẫu`, chỉ `1,012×`, dưới trần `1,5×`); metadata bổ sung chỉ `9,66 KB`.
2. **Tác dụng của trọng số ngữ nghĩa (`top_k_semantic` vs `top_k_uniform`):** `SC-K2-UNI` chia đều `0,5/0,5` làm loãng cha chính, tăng `WithinErr` (`22 -> 23`) và kẹt ở `58,75%` (`lost=1`); ngược lại, `top_k_semantic` giữ trọng số cha chính `0,805–0,859` nhưng vẫn chia sẻ tri thức từ 1–2 cụm lân cận để giảm `CrossErr` (`11 -> 10`) và đạt `lost = 0`.
3. **Freeze vs Recompute (`SC-K2-SEM` vs `SC-K2-RECOMP`):** Cả hai cùng đạt `60,00%` (`lost = 0`) và `Fgt = 14,29%`, với `SC-K2-RECOMP` có `AIA` cao nhất (`67,36%`) nhờ trộn thêm cụm mới. Tuy nhiên, **`SC-K2-SEM` với `K=10` fusion đạt tới `62,50%` (`50/80`)**, còn `SC-K3-SEM` (`freeze_old = True`) vừa đảm bảo `0` drift hỗn hợp cũ vừa giảm Forgetting xuống `11,43%`.
4. **Quyết định:** **`ACCEPT_FOR_CONFIRMATION`** (ưu tiên **`SC-K3-SEM`** làm thành phần chính cho **`M9.8 / C`** ghép cùng các ứng viên triển vọng khác như `R-L2-1e2`, `P-SEM` retrieval, và `MinMax` fusion trước khi chạy Confirmation Multi-Seed `M9.9`).
