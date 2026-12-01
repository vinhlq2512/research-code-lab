# M8 Implementation Plan — Staged Milestones, Quality Gates & Proposed Modules

**Nguyên tắc:** Đi tuần tự `M8.0 → M8.6`; **không** gộp MLP, adaptive threshold, cluster splitting hay neural adapter cùng lúc; mọi thí nghiệm dữ liệu thật chạy **100% trên Google Colab GPU (`device: cuda`)**; bảo toàn `DT-C4.4` làm `ACTIVE_REFERENCE`.

---

## 1. Lộ Trình Milestones (`M8.0 – M8.6`)

| Milestone | Tên & Nội dung chính | Quality Gate & Điều kiện dừng | Trạng thái |
|---|---|---|---|
| **M8.0** | Repository Audit, Impact Analysis, Related Work Audit, Spec Toán Học, Registry, Decision Record `RD-017`, Test Plan | **Gate 0 & Gate 1** | `COMPLETED` |
| **M8.1** | `src/dynatree_cre/transfer/` Gradient Affinity (`TA-G1`) & Directional Lookahead (`TA-G2`) + Unit tests + Colab FewRel T1 Diagnostic | Kiểm chứng H1, H2, H3 | `COMPLETED (Colab 3/3 runs)` |
| **M8.2** | `episode_builder.py` + `DirectTransferProbe` (Condition A/B/C, controlled multiclass classifier, 3-fold 3s/2q) + Colab FewRel T1–T2 Smoke & Runtime Benchmark | **Gate 2** | `COMPLETED (Gate 2 Passed; Colab 2/2 runs)` |
| **M8.3** | `TreeAssignmentPolicy` (`Semantic`, `Random`, `DirectTransfer`), `TA-B0`, `TA-B1`, `TA-B2`, `TA-V1` + Full 8-task FewRel Dev Run (`seed=2021`) | **Gate 3 (Gate A Viability)**: Dừng mở rộng MLP nếu `Case E` | `COMPLETED — GATE A = NOT_PASSED (Case E)` |
| **M8.4** | `features.py` (6 features + entity-span pooling) + `predictor.py` (`Linear`, `MLP-Semantic`, `MLP-Transfer` 129p) + Grouped Holdout & Prequential Eval | **Gate 4 (MLP Generalization)** | `STOPPED_BY_GATE_A (Case E)` |
| **M8.5** | `probe_scheduler.py` (`25%/50%/75%/100%` coverage; Random / Semantic Top-M / Predictor-Guided) + Stability Variants (`TA-V6/V7/V8`) + Regret Analysis | **Gate 5 (Compute Benefit)** | `STOPPED_BY_GATE_A (Case E)` |
| **M8.6** | Chuyển trọng tâm về Confirmatory Multi-Seed cho `DT-C4.4` (`ACTIVE_REFERENCE`) + `DT-C0`, `TA-B0`, `DT-C2.1` | **Gate 6 (Final Verification)** | `PENDING (M7.6 / Final Multi-Seed)` |

---

## 2. Thứ Tự Thực Thi Compute & Quản Lý Ngân Sách (`M8 Part 23`)

```text
Offline pytest (synthetic_tiny + unit + invariant + Synthetic Scenarios A-F)
  → Colab FewRel T1 Gradient Diagnostic (TA-G1 / TA-G2)
  → Colab FewRel T1-T2 Direct Probe Smoke & Runtime Benchmark
  → Colab FewRel 8-task Direct Transfer Tree (TA-B0, TA-B1, TA-B2, TA-V1; seed=2021)  [Gate A]
  → Linear vs MLP Predictor & Grouped Holdout (TA-V2, TA-V3, TA-V4; seed=2021)
  → Partial Probing & Continual Stability (TA-V5, TA-V6, TA-V7, TA-V8; seed=2021)
  → TACRED Debug (seed=2021)
  → Method Freeze → Confirmatory Multi-Seed Benchmark (seeds độc lập)
```

*(Nghiêm cấm phóng chạy ma trận lớn trước khi có `runtime_ms` thực tế của `DirectTransferProbe` ở bước T1–T2.)*

---

## 3. Cấu Trúc Mã Nguồn Đề Xuất (`src/dynatree_cre/transfer/`)

```text
src/dynatree_cre/
├── config.py                   # Bổ sung TransferConfig (default enabled=False, không đổi DT-C0..C4.6)
├── prototype_bank.py           # Optional head_span_prototype, tail_span_prototype, dispersion stats
├── query_encoder.py            # Helper span pooling (no_grad) & functional clone probing helpers
├── tree.py                     # Expose TreeAssignmentPolicy / commit_assignments sạch sẽ
├── checkpoint.py               # Backward-compatible export/restore cho transfer states
├── trainer.py                  # Gọi Phase C assignment policy & giải phóng probe state cuối task
└── transfer/                   # Package mới cho M8 (tách rời logic probe tạm khỏi model chính)
    ├── __init__.py
    ├── types.py                # TransferProbeResult, NodeAssignment, ProbeFoldData
    ├── gradient_affinity.py    # M8.1 Shared P^probe & symmetric gradient cosine
    ├── directional_lookahead.py# M8.1 First-order lookahead D_{i->j}
    ├── episode_builder.py      # M8.2 Deterministic support/query folds từ current train_samples
    ├── probe.py                # M8.2 DirectTransferProbe + Controlled Multiclass Probe Classifier
    ├── assignment_policy.py    # M8.3 Semantic / Random / DirectTransfer / MLPTransfer policies
    ├── features.py             # M8.4 Six-feature extractor + entity-span validation
    ├── predictor.py            # M8.4 Linear, MLP-Semantic, 129-param TransferAffinityMLP (+ anchor)
    ├── probe_scheduler.py      # M8.5 Random / Semantic Top-M / Predictor-Guided partial probing
    └── diagnostics.py          # M8 artifacts: CSV matrices, correlation, transfer regret, stability
```

---

## 4. Cổng Kiểm Tra Chất Lượng (`Quality Gates 0–6`)

1. **Gate 0 (Repository Safety):** Bảo toàn code/artifacts M0–M7, không git destructive, pass `118` regression tests hiện tại.
2. **Gate 1 (Scientific Specification):** Research gap, định nghĩa transfer utility, probe classifier, phân biệt directed vs symmetric gradient, memory policy và controls được đặc tả đầy đủ *(hoàn thành tại `M8.0`)*.
3. **Gate 2 (Probe Correctness):** Disjoint support/query, zero test/old leakage, identical adaptation budget, đúng dấu transfer, frozen state bit-identical.
4. **Gate 3 / Gate A (Transfer Tree Viability):** `TA-V1` thắng ít nhất 1 outcome chính trước Semantic & Random controls dưới parameter accounting trung thực.
5. **Gate 4 (MLP Generalization):** Đánh giá grouped target-relation holdout & prequential, thắng `Linear` & `Semantic Predictor` với `0` historical pair replay.
6. **Gate 5 (Compute Benefit):** So cùng `ProbeCoverage` với `Random` & `Semantic Top-M`; đo BERT forward/backward & wall-clock thực.
7. **Gate 6 (Final Verification):** Method freeze trước confirmatory seeds; báo cáo `mean ± std`, paired diff, CI, effect size, win/loss và limitations.
