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

## 4. Kết quả thực nghiệm trên Colab

*(Chờ chạy trên Colab T4 từ notebook [m9_7_colab_multiparent_prompts_seed2021.ipynb](../../../notebooks/m9_7_colab_multiparent_prompts_seed2021.ipynb) và đồng bộ `m9_7_colab_results.zip`.)*
