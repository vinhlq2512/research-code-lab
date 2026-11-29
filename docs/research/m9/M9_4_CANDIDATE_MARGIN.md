# M9.4 / HN — Candidate Margin & Hard-Negative Discrimination Loss

## 1. Động cơ và Giả thuyết

- **Vấn đề từ M9.0 & M9.2:** `DT-C4.4` đạt `100%` trên 320 support fit nhưng chỉ `60%` trên 80 holdout (`T8`), và `22/33` lỗi ở `T8` xảy ra dù gold đã nằm trong Top-5 (`18/22` nhầm quan hệ **cùng cụm**). Kết quả M9.2 cho thấy chỉnh tỷ lệ `cluster_prompt_weight` không cải thiện được T8, chứng tỏ hàm mất mát `0,5 L_global + 0,5 L_candidate` (Softmax CE thuần túy) chưa ép đủ biên phân biệt giữa quan hệ đúng và hard negatives cùng cụm.
- **Công thức bổ sung (trên cosine chưa nhân `scale=20`):** Với ứng viên huấn luyện $[r^+, r^-_1, \dots, r^-_{M-1}]$ lấy từ retrieval không gradient, ký hiệu $s^+ = \cos(z^+, w_{r^+}),\ s^-_j = \cos(z^-_j, w_{r^-_j}) \in [-1, 1]$:
  $$\mathcal{L}_{\text{margin}} = \text{Aggregate}_{j \in S}\big(\max(0,\, m - (s^+ - s^-_j))\big)$$
  $$\mathcal{L} = 0{,}5\,\mathcal{L}_{\text{global}} + 0{,}5\,\mathcal{L}_{\text{cand}} + \lambda_{\text{margin}}\,\mathcal{L}_{\text{margin}}$$
  - Khi $\lambda_{\text{margin}} = 0$, đường huấn luyện khớp **tuyệt đối** với `DT-C4.4` gốc (zero-weight parity).
  - Hỗ trợ 6 chiến lược $S$: `hardest_1` (ưu tiên sàng lọc trước), `top_2`, `same_cluster`, `old`, `mixed`, `focal` — xử lý an toàn khi thiếu negative (`K=1`, `T1` cho `old`, hoặc singleton cho `same_cluster`).
- **Giả thuyết:** Ép biên cosine dương giữa positive và hard-negative trong candidate set giúp tăng `conditional_accuracy`, nới `prompted_score_margins` và giảm `within_cluster` confusions so với CA-CE thuần túy.
- **$H_0$:** Bổ sung candidate margin không cải thiện `conditional_accuracy` và `Within-Cluster` confusions trên holdout.

---

## 2. Kế hoạch tìm kiếm tuần tự (Không tích Descartes — Tối đa 6 lượt shortlist)

Theo [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md), chạy tuần tự `margin -> weight -> strategy` trên **FewRel A, Fold 4, Seed 2021** (`320 fit / 80 holdout`, `F05`, `--rerank-sweep` cho `K ∈ {1, 3, 5, 10}`):

| Bước | Biến thể | `strategy` | `margin` ($m$) | `weight` ($\lambda$) | Vai trò |
|---|---|---|---:|---:|---|
| **Ref (M9.0)** | `DT-C4.4` | — | — | `0.0` | Chuẩn đối chứng `58,75%` Whole T8, `68,12%` Cond |
| **Step 1 (Run 1–3)** | `HN-H1-M05`, `M10`, `M20` | `hardest_1` | `0.05 / 0.10 / 0.20` | `0.50` | Tìm `m*` tốt nhất ở `weight = 0.50` |
| **Step 2 (Run 4–5)** | `HN-H1-W025`, `HN-H1-W100` | `hardest_1` | `m*` | `0.25 / 1.00` | Tìm `λ*` tốt nhất tại `m*` (đã có `0.50` từ Step 1) |
| **Step 3 (Run 6)** | `HN-SC` | `same_cluster` | `m*` | `λ*` | Kiểm tra tập trung negative cùng cụm tại `(m*, λ*)` |

*(Ngoài 6 lượt shortlist chuẩn, code và CLI hỗ trợ sẵn `top_2`, `old`, `mixed`, `focal` nếu cần kiểm chứng thêm sau khi có tín hiệu.)*

---

## 3. Tiêu chí nghiệm thu (DoD)

- **Gate 0 (đã pass qua [test_m9_4_candidate_margin.py](../../../tests/dynatree_cre/test_m9_4_candidate_margin.py)):** Zero-weight parity, freeze old prompts/classifier & zero replay trên tất cả strategies (`hardest_1`, `same_cluster`, `old`, `focal`, `top_2`, `mixed`), xử lý an toàn `K=1`/empty negatives, ghi nhận `candidate_margin` train stats & `prompted_score_margins`.
- **Colab Evaluation:** Theo dõi đầy đủ `Whole T8`, `AIA`, `Forgetting`, `New-Arrival`, `Conditional Acc`, `Prompted Score Margins`, `K ∈ {3, 5, 10}` (`rerank_sweep.json`), `Within-Cluster Errors` và chi phí compute.
- **Notebook Colab:** [m9_4_colab_candidate_margin_seed2021.ipynb](../../../notebooks/m9_4_colab_candidate_margin_seed2021.ipynb).
