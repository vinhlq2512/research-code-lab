# M8 Experiment Registry (`TA-*`)

**Prefix chính thức cho M8:** `TA` (tách biệt hoàn toàn với `E001–E018` và `DT-C0..C4.6`).  
**Quy tắc trung thực:** Mọi thực nghiệm chưa chạy thật trên Colab GPU (`device: cuda`) giữ trạng thái `PLANNED / NOT_RUN`. Tuyệt đối không điền số liệu ước lượng hoặc kết quả từ dữ liệu giả.

---

## 1. Bảng Danh Mục Thí Nghiệm (`TA-B*`, `TA-G*`, `TA-V*`)

| Experiment ID | Method / Variant | Group | Mục tiêu nghiên cứu | RQs / H | Dataset & Seed Scope | Trạng thái |
|---|---|---|---|---|---|---|
| **TA-B0** | Flat Root + Leaf (`Candidate Rerank`) | Group B | Control không chia sẻ cluster prompt (cùng $P_{\text{root}} + \Delta P_r$) | RQ3, RQ4, H5 | FewRel Std (dev `2021`) | `COMPLETED_REAL` (`57.66%` NCM Whole) |
| **TA-B1** | Random Cluster Tree | Group B | Control chia sẻ tham số ngẫu nhiên (cùng budget cụm) | RQ3, H5 | FewRel Std (dev `2021`) | `COMPLETED_REAL` (`57.84%` NCM Whole) |
| **TA-B2** | Semantic Tree (`DT-C4.4` Matched) | Group B | Mốc đối chiếu tổ chức theo `t1_centered_cosine` cùng retrieval/classifier | RQ3, H5 | FewRel Std (dev `2021`) | `COMPLETED_REAL` (`57.79%` NCM Whole) |
| **TA-G1** | Gradient Alignment Diagnostic ($A_{ij}$) | Group A | So sánh gradient cosine với `raw_cosine` & `t1_centered_cosine` | RQ1, RQ2, H1, H2 | FewRel T1 (dev `2021`) | `COMPLETED_REAL` (`m8_1_gradient_colab_results/`) |
| **TA-G2** | Directional Lookahead Diagnostic ($D_{i\rightarrow j}$) | Group A | Kiểm tra bất đối xứng chuyển giao và xung đột hướng | RQ2, H3 | FewRel T1 (dev `2021`) | `COMPLETED_REAL` (`m8_1_gradient_colab_results/`) |
| **TA-V1** | Direct Transfer Tree (`Full Probe`) | Group A/B | Gán cụm bằng `DirectTransferProbe` (3s/2q, 3 folds, 3 steps + 0-step diag) | RQ1, RQ3, RQ4, H4, H5, H8 | FewRel Std 8 tasks (dev `2021`) | `COMPLETED_REAL` (`Matched 57.96%`, `Hybrid 56.79%` — **Gate A Failed / Case E**) |
| **TA-V2** | Linear Transfer Predictor (`6 -> 1`) | Group C | Baseline tuyến tính học từ direct probe targets | RQ5, H6 | FewRel Std (dev `2021`) | `STOPPED_BY_GATE_A` |
| **TA-V3** | MLP Semantic Predictor (`129p`) | Group C | Cùng kiến trúc MLP nhưng giám sát bằng semantic pseudo-target | RQ5, H6 | FewRel Std (dev `2021`) | `STOPPED_BY_GATE_A` |
| **TA-V4** | MLP Transfer Predictor (`129p`) | Group C | Kiểm chứng dự đoán grouped holdout & prequential trên $T_{\text{abs}}$ | RQ5, H6 | FewRel Std (dev `2021`) | `STOPPED_BY_GATE_A` |
| **TA-V5** | MLP Partial Probing (`25%/50%/75%`) | Group D | So sánh accuracy/compute/regret vs Random & Semantic Top-M | RQ6, H7 | FewRel Std (dev `2021`) | `STOPPED_BY_GATE_A` |
| **TA-V6** | Frozen MLP (Bootstrap $T_2$) | Group E | Kiểm tra tổng quát hóa sang các task/miền về sau mà không update | RQ8, H9 | FewRel Std (dev `2021`) | `STOPPED_BY_GATE_A` |
| **TA-V7** | Continual MLP (No Replay) | Group E | Cập nhật từng task bằng cặp được phép của task hiện tại | RQ8, H9 | FewRel Std (dev `2021`) | `STOPPED_BY_GATE_A` |
| **TA-V8** | Anchored MLP (L2 Anchor) | Group E | Khảo sát L2 anchor (`bootstrap` vs `prev_task` riêng biệt) chống trôi MLP | RQ8, H9 | FewRel Std (dev `2021`) | `STOPPED_BY_GATE_A` |
| **TA-F1..F4** | Confirmatory Benchmark (Frozen Method) | Group F | Chốt toàn bộ tham số, chạy độc lập trên FewRel Std, Exp B, Exp C, TACRED (5-shot + 10-shot opt.) | RQ7, RQ8 | Seeds `2022–2026` *(xác minh chưa đụng trước khi chạy)* | `PLANNED` *(Sau Method Freeze)* |

---

## 2. Nhóm Thí Nghiệm Kiểm Soát (`Experiment Groups A–F`)

- **Group A (Mechanism Validation — Seed 2021):** `TA-G1`, `TA-G2`, và ma trận tương quan với `DirectTransferProbe` trên FewRel (`T1`, `T1–T2`).
- **Group B (Tree Organization Control — Seed 2021):** `TA-B0` vs `TA-B1` vs `TA-B2` vs `TA-V1` cùng retrieval (`raw_cosine`), cùng $L=8$, cùng candidate-aware reranking & classifier (tách riêng bản `Hybrid gamma=0.25` tự nhiên).
- **Group C (Predictor Validation — Seed 2021):** `Semantic Heuristic` vs `TA-V2` vs `TA-V3` vs `TA-V4` (grouped holdout theo `target_relation_id` & prequential).
- **Group D (Compute Trade-off — Seed 2021):** `TA-V1 (100%)` vs `TA-V5 (25%/50%/75%)` vs `Random` / `Semantic Top-M` / `Linear` tại cùng `N_probed`.
- **Group E (Continual MLP Stability — Seed 2021):** `TA-V6` vs `TA-V7` vs `TA-V8`.
- **Group F (Confirmatory Benchmark — Multi-Seed `2022–2026`):** Chạy sau khi đóng băng phương pháp trên FewRel Std, Exp B, Exp C, và TACRED (`41` relations). Báo cáo tách biệt `NCM Whole`, `NCM AA`, `Cosine Whole`, `Forgetting`, `New/Old Acc`, `PTR/NTR`, `Probe Time`, `Total Persistent Memory`.
