# M7.5 Step 4 Empirical Results Analysis — Learned Contrastive Query Adapter

**Nguồn dữ liệu:** [`runs/m7_5_adapter_colab_results/`](../../../runs/m7_5_adapter_colab_results) (giải nén từ `m7_5_adapter_colab_results.zip`, 9/9 runs hoàn tất trên Colab CUDA, `seed=2021`).

---

## 1. Bảng kết quả Retrieval-Only Controls (`DT-C0.6a` & `DT-C0.6b`)

| Tập | Variant | Mode & Memory Policy | Whole Acc | OldRet@1 | NewRet@1 | Forgetting | Max Drift L2 | Mem |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **FewRel** | *`DT-C0 Raw` (Control)* | Frozen BERT Raw Cosine (`strict zero pseudo-replay`) | **60.08%** | **61.27%** | **51.70%** | **11.80%** | 0.0000 | **0.94 MB** |
| **FewRel** | `DT-C0.6a` | `t1_frozen` (`rehearsal_free_strict_zero_pseudo_replay`) | 23.52% | 23.67% | 22.50% | 11.56% | **0.0000** | 3.95 MB |
| **FewRel** | `DT-C0.6b` | `continual_anchor_preserved` ($\lambda_{\text{drift}}=5.0$) | 46.75% | 46.57% | 48.00% | 20.34% | **0.0669** (T8: 0.0658) | 3.95 MB |
| **FewRel** | `DT-C0.6b-noDrift` | `continual_anchor_preserved` ($\lambda_{\text{drift}}=0.0$) | 46.84% | 46.84% | 46.80% | 19.43% | 0.7149 | 3.95 MB |
| **TACRED** | *`DT-C0 Centered`* | Frozen BERT $T_1$-Centered | **41.85%** | — | — | 16.22% | 0.0000 | **0.94 MB** |
| **TACRED** | `DT-C0.6a` | `t1_frozen` | 14.99% | 15.12% | 13.85% | **10.99%** | **0.0000** | 3.50 MB |
| **TACRED** | `DT-C0.6b` | `continual_anchor_preserved` ($\lambda_{\text{drift}}=5.0$) | 33.55% | 33.63% | 32.90% | 22.03% | 0.0859 | 3.50 MB |

---

## 2. Kết quả tích hợp với DynaTree Candidate Reranking (`DT-C4.6`)

| Tập / Phân phối | Retrieval Baseline (`DT-C0.6b` / `R@1`) | `DT-C4.6` (`K=5 Fusion`) | `DT-C4.6` (`K=10 Fusion`) | `R@5` / `R@10` | `prompted_only` (`K=3`) | NCM F | Drift L2 |
|---|---|---:|---:|---|---:|---:|---:|
| **FewRel Std** | 47.79% (`Old 47.8% / New 47.5%`) | **52.09%** | **52.64%** | 75.61% / 85.00% | 49.16% | 19.53% | 0.0569 |
| **Exp B (Homog.)** | 46.06% (`Old 43.4% / New 64.8%`) | **51.23%** | **52.15%** | 71.59% / 81.20% | 49.74% | **17.49%** | 0.0584 |
| **Exp C (Disp.)** | 44.34% (`Old 43.6% / New 49.5%`) | **49.79%** | **50.94%** | 73.96% / 84.06% | 48.39% | 22.47% | 0.0587 |
| **TACRED (41)** | 29.45% (`Old 29.7% / New 27.7%`) | **34.26%** | **35.06%** | 66.02% / 83.27% | 32.61% | 26.17% | 0.0759 (T8: 0.0750) |

---

## 3. Kết luận dứt khoát cho M7.5 (Tất cả 4 hướng cải tiến Retrieval)

1. **`ResidualQueryAdapter` bị overfitting nghiêm trọng trong chế độ 5-shot (`Bác bỏ`):**
   - `t1_frozen` chỉ học trên 50 mẫu của $T_1$ với `~788K` tham số khiến độ chính xác tổng quát sang $T_2..T_8$ sụp đổ còn **`23.52%`** (FewRel) và **`14.99%`** (TACRED).
   - `continual_anchor_preserved` giữ `representation_drift_l2` rất nhỏ (`0.009–0.067` so với `0.715` khi không drift loss), nhưng vẫn làm retrieval tụt `-13.3%` trên FewRel (`46.75%` vs `60.08%`) và `-8.3%` trên TACRED (`33.55%` vs `41.85%`) do tỷ lệ tham số/mẫu quá lớn ở 5-shot (`788K` params trên `50` mẫu/task).
   - Tuy nhiên, một lần nữa **`DT-C4.6` (Tree Candidate Reranking)** chứng minh khả năng cứu độ chính xác, nâng cao `+4.8% – +6.6%` vượt chính `retrieval_only` của nó ở cả 4 kịch bản.
2. **Tổng kết quyết định cấu hình sau M7.0–M7.5 (Chuẩn bị bước 10–12: Parameter-Matched & Multi-Seed `M7.6`):**
   - Trong toàn bộ chuỗi cải tiến M7, **kiến trúc tốt nhất cho `DynaTree-CRE` là `DT-C4.4` (Dual-Space `t1_centered_cosine` Tree + `raw_cosine` Hybrid Retrieval $\gamma=0.25$ + Candidate-Aware Prompt Reranking $K=5$, không dùng Analytic Gram `90 MB` và không dùng Query Adapter overfit 5-shot):**
     - **FewRel Std:** `58.43%` (vượt `P4` `57.57%`, `P5` `56.49%`, `DT-C4` MVP `57.23%`, và Flat `DT-C2.1` `56.81%`).
     - **Exp B / Exp C:** `58.65%` / `58.91%` (vượt `DT-C4` MVP `+4.73%` / `+1.25%`).
     - **TACRED:** `42.55%` (vượt `DT-C0 Raw` `41.75%`, `DT-C0 Centered` `41.85%`, `P4/P5` `42.45%`, và `DT-C4` MVP `36.95%`).
     - **Bộ nhớ persistent:** Chỉ **`3.87 MB`**, zero replay, latency `22.8 ms/sample`.
   - **Điểm cần báo cáo trung thực trong luận văn:** Trên FewRel, `DT-C0 Raw` (`60.08%`, không prompt, phân cụm sụp đổ 65% singletons) vẫn cao hơn `DT-C4.4` (`58.43%`, fusion $\lambda=0.5$) khoảng `~1.6%` ở seed 2021 vì `prompted_only` của BERT đóng băng chỉ đạt `~45–51%`; nhưng `DT-C4.4` vượt `P4`, `P5`, và vượt `DT-C0` trên TACRED, đồng thời chứng minh **Tree > Flat** ổn định trên mọi phân phối.
3. **Bước tiếp theo (`M7.6` — Steps 10–12):** Chốt cấu hình **`DT-C4.4` ($L=8$, `522K` params)** so sánh **Parameter-Matched** với **`DT-C2.1` ($L=9$, `553K` params)** và **`DT-C0 Raw` / `DT-C0 Centered`** trên **5 seeds (`2021, 2022, 2023, 2024, 2025`)** qua FewRel & TACRED (+ Exp B/C) để có bảng `mean ± std` chính thức cho luận văn.
