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

---

## 4. Kết quả thực nghiệm trên Colab (Tesla T4, Fold 4, Seed 2021)

- **Nguồn bundle:** `m9_4_colab_results.zip` (`SHA-256: 54d97f1d0dc3317e40e463a0a2e6ab4906eee483294db7df0f3c9529ff213113`), code commit `bd90549`, `dataset_fingerprint: 9d4ade6ae0`, toàn bộ 6 lượt đều đạt `reference_parity = True` ở mọi stage `T1..T8`.

| Variant | Strat | $m$ | $\lambda$ | Whole T8 | AIA | Fgt | Cond T8 | Prompted T8 | WithinErr | GoldMargin (all / fail) | TrainMargin $m_{\text{hard}}$ (viol%) | K3/5/10 Fusion | TrainTime |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| **`DT-C4.4` (M9.0 Ref)** | — | — | `0.00` | **`58,75%`** | `63,94%` | **`12,86%`** | **`68,12%`** | **`52,50%`** | **`22`** | — | — | — | `161s` |
| **`HN-H1-M05`** (`20261129T110225Z`) | `hardest_1` | `0.05` | `0.50` | **`58,75%`** | `63,94%` | **`12,86%`** | **`68,12%`** | **`52,50%`** | **`22`** | `+0,024 / -0,068` | `0,1974` (`1,53%`) | `58,8 / 58,8 / 55,0` | `155s` |
| **`HN-H1-M10`** (`20261129T110557Z`) | `hardest_1` | `0.10` | `0.50` | `57,50%` | `64,21%` | `12,86%` | `66,67%` | `47,50%` | `24` | `+0,026 / -0,063` | `0,1965` (`7,78%`) | `57,5 / 57,5 / 56,2` | `168s` |
| **`HN-H1-M20`** (`20261129T110945Z`) | `hardest_1` | `0.20` | `0.50` | `57,50%` | **`64,86%`** | `14,29%` | `66,67%` | `52,50%` | `24` | `+0,026 / -0,049` | `0,1921` (`50,97%`) | `57,5 / 57,5 / 58,8` | `169s` |
| **`HN-H1-W025`** (`20261129T111337Z`) | `hardest_1` | `0.05` | `0.25` | `58,75%` | `63,94%` | `12,86%` | `68,12%` | `52,50%` | `22` | `+0,023 / -0,068` | `0,1978` (`1,53%`) | `58,8 / 58,8 / 55,0` | `169s` |
| **`HN-H1-W100`** (`20261129T111725Z`) | `hardest_1` | `0.05` | `1.00` | `58,75%` | `63,94%` | `12,86%` | `68,12%` | `52,50%` | `22` | `+0,024 / -0,068` | `0,1975` (`1,25%`) | `58,8 / 58,8 / 55,0` | `169s` |
| **`HN-SC`** (`20261129T112113Z`) | `same_cluster` | `0.05` | `0.50` | `58,75%` | `63,94%` | `12,86%` | `68,12%` | `52,50%` | `22` | `+0,024 / -0,068` | `0,1978` (`0,73%`) | `58,8 / 58,8 / 55,0` | `168s` |

- **Retrieval cố định ở mọi biến thể:** `R@5 = 86,25%` (`69/80`), `gold_absent = 11`, `MRR = 0,7053`.
- **Support Gap không đổi:** Mọi biến thể đều đạt `100,00%` trên support fit vs `60,00%` trên holdout tại `T8`.

---

## 5. Phân tích & Kết luận M9.4 (`REJECT`)

1. **Nguyên nhân biên `m = 0,05` gần như bất hoạt:** Bản thân `0,5 L_global + 0,5 L_cand` (cosine scale `20`) đã đẩy margin cosine trên tập train 4-shot lên `~0,197`. Vì vậy `m = 0,05` chỉ vi phạm ở `0,73%–1,53%` số step (`mean_loss = 0,0002–0,0004`), khiến `HN-H1-M05`, `HN-H1-W025`, `HN-H1-W100` và `HN-SC` gần như trùng kết quả `DT-C4.4` (`58,75%`).
2. **Khi `m` đủ lớn để tạo gradient thật (`m = 0,10` với `7,78%` viol; `m = 0,20` với `50,97%` viol):**
   - `HN-H1-M20` tăng nhẹ `AIA` (`+0,92%` lên `64,86%`), tăng `K=10` Fusion (`55,00% -> 58,75%`) và co nhẹ phần biên lỗi âm (`-0,068 -> -0,049`), **nhưng** làm `Whole T8` giảm `-1,25%` (`57,50%`), `Cond T8` giảm `-1,45%` (`66,67%`), `WithinErr` tăng `22 -> 24`, và `Forgetting` xấu đi `+1,43` pp (`14,29%`, vượt ngưỡng `+0,5` pp của Gate 2).
   - `HN-H1-M10` cũng giảm `Whole T8` (`57,50%`), `Cond T8` (`66,67%`), `Prompted T8` (`47,50%`) và tăng `WithinErr` (`24`).
3. **Quyết định:** Đóng **M9.4 / HN** với trạng thái **`REJECT`** (`H0` không bị bác bỏ; giữ `candidate_margin_weight = 0.0` cho `DT-C4.4`). Bằng chứng tổng hợp từ M9.0–M9.4 chỉ rõ nút thắt nằm ở **overfitting 4-shot trên prompt/head (`100%` fit vs `60%` holdout)** chứ không phải thiếu lực đẩy tách mẫu trên tập train -> đề xuất chuyển sang kiểm tra **`M9.5 / R` (Residual Regularization / Dropout)** hoặc đi thẳng **`M9.9 / M7.6` Confirmation**.

