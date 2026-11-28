# M8 Empirical Results Analysis (`TA-DynaTree-CRE`)

**Trạng thái hiện tại:** `NO_M8_REAL_RUNS_YET` (`M8.0 — Research Preparation`).  
**Quy tắc:** Không ghi kết quả mô phỏng hay sao chép số liệu chưa chạy thật. Toàn bộ cột kết quả của `TA-*` chỉ được điền sau khi tải bundle xác thực từ Google Colab GPU (`device: cuda`) kèm `manifest.json`, `git commit`, và kiểm tra invariants.

---

## 1. Bảng Mốc Đối Chiếu Hiện Hữu (Verified from M7 Artifacts, Seed 2021 Dev)

| Method | Dataset | Status | NCM Whole | NCM AA | NCM F | Cosine Whole |
|---|---|---|---:|---:|---:|---:|
| `DT-C0 Raw` | FewRel Std | `ACTIVE_BASELINE` | **60.08%** | 60.08% | **11.80%** | 60.08% |
| `DT-C0 Centered` | FewRel Std | `ACTIVE_BASELINE` | 58.61% | 58.61% | 12.44% | 58.61% |
| `DT-C2.1 Flat Rerank` | FewRel Std | `ACTIVE_CONTROL` | 56.81% | 56.81% | 20.24% | 54.51% |
| `DT-C4.4 Tree Rerank` | FewRel Std | `ACTIVE_REFERENCE` | 58.43% | 58.42% | 17.79% | 55.38% |
| `DT-C0 Raw` | TACRED (41) | `ACTIVE_BASELINE` | 41.75% | **43.27%** | **13.55%** | 41.75% |
| `DT-C0 Centered` | TACRED (41) | `ACTIVE_BASELINE` | 41.85% | **43.27%** | 16.22% | 41.85% |
| `DT-C2.1 Flat Rerank` | TACRED (41) | `ACTIVE_CONTROL` | **42.74%** | 41.23% | 25.88% | 41.80% |
| `DT-C4.4 Tree Rerank` | TACRED (41) | `ACTIVE_REFERENCE` | 42.55% | 41.51% | 22.03% | 41.89% |

---

## 2. Kết Quả M8 Theo Milestones (`Chờ Thực Thi`)

- **M8.1 (`TA-G1`, `TA-G2` — FewRel T1 Gradient & Lookahead):** `NOT_RUN`
- **M8.2 (`DirectTransferProbe` — FewRel T1–T2 & Runtime Benchmark):** `NOT_RUN`
- **M8.3 (`TA-B0`, `TA-B1`, `TA-B2`, `TA-V1` — Gate A Viability):** `NOT_RUN`
- **M8.4 (`TA-V2`, `TA-V3`, `TA-V4` — Linear vs MLP Predictors):** `NOT_RUN`
- **M8.5 (`TA-V5`, `TA-V6`, `TA-V7`, `TA-V8` — Partial Probing & Stability):** `NOT_RUN`
- **M8.6 (Confirmatory Multi-Seed `2022–2026`):** `NOT_RUN`
