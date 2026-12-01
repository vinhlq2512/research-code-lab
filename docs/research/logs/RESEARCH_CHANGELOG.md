# Research Changelog (DynaTree-CRE)

## 2026-11-27 — Research Direction Migration: TAPTA → DynaTree-CRE

### Context
Sau khi hoàn thành chuỗi thực nghiệm TAPTA (`E007`–`E018`) và phân tích lỗi `E016`–`E017`, phương pháp tổ chức prompt theo Task ID đạt trần $58.46 \pm 0.45\%$ (FewRel) và $42.91 \pm 0.51\%$ (TACRED), trong khi bản chỉnh sửa `P5` không cải thiện được hiệu năng (`56.49%` FewRel).

### Previous Approach
**TAPTA (Continual Relation Extraction with Task-Aware Prompt Adaptation):** Cây 2 tầng $P^{\text{root}} + P^{\text{leaf}}_t$ gắn theo Task ID, định tuyến theo Task Centroid + Sub-Centroids và Decision-Level Soft Fusion (`P4`).

### New Approach
**DynaTree-CRE (Working Title):** Dynamic Semantic Prompt Trees for Rehearsal-Free Continual Relation Extraction with Task-Agnostic Routing. Cây phân cấp động `Root → Semantic Cluster → Relation`, hình thành tuần tự từ prototype ngữ nghĩa của các quan hệ đã quan sát (tâm hóa tại $T_1$ để kháng anisotropy), chia sẻ cluster prompt xuyên tác vụ, định tuyến mềm phân cấp không cần Task ID.

### Reason for Change
Task split trong CRE phân tán các quan hệ cùng ngữ nghĩa qua nhiều task khác nhau, khiến prompt theo task bị pha loãng ngữ nghĩa, không chia sẻ được tri thức xuyên tác vụ và làm centroid các task chồng lấn (`cos = 0.958`).

### Evidence
- `E012`, `E013`, `E016`, `E017`, `E018` trong `experiments/registry.yaml`.
- Phân bố quan hệ thực tế trong `ProtocolV1Dataset(seed=2021)`.

### Affected Documents
- Đánh dấu `superseded`: `docs/specifications/architecture-freeze-memo.md`, `docs/research/p4-diagnosis/P5_SPECIFICATION.md`.
- Đánh dấu `archived-comparator-spec`: `docs/specifications/p4-hierarchical-prompt-tree-spec.md`.
- Tạo mới: `docs/research/migrations/RESEARCH_DIRECTION_MIGRATION.md`, `RESEARCH_DIRECTION.md`, `RELATED_WORK.md`, `decisions/RD-001`..`RD-012`, `methods/dynatree-cre/*`, `experiments/EXPERIMENT_PROTOCOL.md`.
- Cập nhật trỏ hướng active: `AGENTS.md`, `README.md`, `workflow/STATUS.md`, `workflow/DECISIONS.md`.

### Affected Code
- Bảo tồn nguyên vẹn: `src/models/*`, `experiments/run_p*.py`, `experiments/continual-relation-baselines/*`, `runs/*`, `results/*`.
- Bổ sung mới: `src/dynatree_cre/*`, `tests/dynatree_cre/*`, `configs/dynatree_cre/*`, `experiments/run_dynatree_cre.py`.

### Affected Experiments
- Giữ nguyên toàn bộ ID `E001`–`E018` làm lịch sử đối chứng.
- Dùng prefix mới `DT-C0`..`DT-C6` cho DynaTree-CRE.

### Risks
Anisotropy của BERT đóng băng, bẫy zero-grad khi Top-K routing lúc train, negative transfer trong cụm chưa chuẩn xác, và chi phí compute full 8-task cần Colab GPU (Gate 5).

### Next Actions
Hoàn thành triển khai M1–M6, chạy full unit/invariant/integration test suite và các smoke runs cục bộ dưới 2 phút trên MPS.

---

## 2026-11-29 — M8.0 Research Preparation: TA-DynaTree-CRE (Mở rộng Nghiên cứu, Giữ `DT-C4.4` làm `ACTIVE_REFERENCE`)

### Context
Sau chuỗi cải tiến `M7.0–M7.5` (54 lượt chạy hợp lệ trên Colab GPU `seed=2021`), `DT-C4.4` đạt `58.43%` NCM Whole trên FewRel Std và `42.55%` NCM Whole trên TACRED (`41` relations), vượt `P4`, `P5`, `DT-C4` MVP và vượt `DT-C0` trên TACRED với chỉ `3.87 MB` bộ nhớ. Tuy nhiên, `DT-C4.4` vẫn tổ chức cây dựa trên tương đồng ngữ nghĩa tĩnh (`t1_centered_cosine`), vốn không bảo đảm chuyển giao tích cực giữa frozen cluster prompt và quan hệ mới.

### Proposed Research Branch
**`TA-DynaTree-CRE` (`PROPOSED_EXPERIMENTAL`):** Mở rộng giả thuyết theo hướng Transfer-Aware Dynamic Prompt Trees — đo trực tiếp chuyển giao từ frozen cluster prompts sang quan hệ mới (`M8.1–M8.3`), rồi khảo sát xấp xỉ nhẹ bằng `TransferAffinityMLP` 129 tham số (`M8.4`) và partial probing (`M8.5`) nếu vượt qua Gate A.

### Preservation & Non-Overwriting Policy
- Giữ **`DT-C4.4`** là **`ACTIVE_REFERENCE`** (candidate main method của luận văn) cho tới khi M8 có bằng chứng thực nghiệm đa seed (`M8.6`) vượt trội thực chất.
- Ghi nhận rõ `M7.6` (Parameter-matched `L=8` vs `L=9` & Multi-Seed `2021–2025`) chưa hoàn tất và tách riêng `seed=2021` (dev) khỏi confirmatory multi-seed (`2022–2026`).

### Affected Documents
- Tạo mới bộ đặc tả & kế hoạch kiểm thử: `docs/research/m8/` (`README.md`, `M8_RESEARCH_DIRECTION.md`, `M8_RESEARCH_QUESTIONS.md`, `M8_RELATED_WORK.md`, `M8_METHOD_SPEC.md`, `GRADIENT_AFFINITY_SPEC.md`, `DIRECT_TRANSFER_PROBING_SPEC.md`, `TRANSFER_TREE_SPEC.md`, `TRANSFER_MLP_SPEC.md`, `PARTIAL_PROBING_SPEC.md`, `MEMORY_POLICY.md`, `M8_IMPLEMENTATION_PLAN.md`, `M8_TEST_PLAN.md`, `M8_EXPERIMENT_REGISTRY.md`, `M8_RESULTS_ANALYSIS.md`, `M8_KNOWN_LIMITATIONS.md`).
- Tạo mới Decision Record: `docs/research/decisions/RD-017-m8-transfer-aware-dynatree-cre-scope-and-policy.md`.
- Đồng bộ `workflow/STATUS.md` và ghi chú Knowledge Hub.

### Next Actions
Triển khai `M8.1` (`src/dynatree_cre/transfer/gradient_affinity.py`, `directional_lookahead.py`, unit tests) và chạy Colab diagnostic trên FewRel T1 (`TA-G1`, `TA-G2`).

---

## 2026-11-29 — M8.1–M8.3 Verification & Gate A Decision (`Case E`: Giữ `DT-C4.4`, Dừng `M8.4–M8.5`)

### Findings & Evidence (Colab CUDA, `seed=2021`, FewRel Track A)
- **M8.1–M8.2 (`H1–H4` `PARTIALLY_SUPPORTED`):** Xác nhận trên dữ liệu thật rằng semantic cosine và gradient/probe transfer gần như độc lập ($\rho \in [-0.078, +0.067]$, `42%–53%` gradient conflict, trùng cụm ngữ nghĩa chỉ `3/10` ở `T2`).
- **M8.3 Group B (`5/5` runs, `H5` & `H8` `NOT_SUPPORTED`):** Dù `TA-V1` đo được khác biệt cấp local probe, khi chạy full 8 tasks, `TA-V1 Matched` (`57.96%`) không vượt thực chất `TA-B1 Random` (`57.84%`) / `TA-B2 Semantic` (`57.79%`) và thua về AIA, New-task learning & Forgetting; dưới `Hybrid gamma=0.25`, **`DT-C4.4` (`58.43%`) thắng `TA-V1 Hybrid` (`56.79%`) `+1.64%`** và nhanh hơn `3.2×`. Ngoài ra `TA-B0` (`Root+Leaf`) đạt `49.83%` `prompted_only` (@3) so với `DT-C2.1` (`44.12%`).

### Decision (`RD-018`)
Kích hoạt **Gate A `NOT_PASSED` / `Case E`**: giữ `DT-C4.4` làm `ACTIVE_REFERENCE`, dừng mở rộng `M8.4–M8.5` (`MLP`), ghi nhận kết quả âm trung thực và chuyển sang confirmatory multi-seed (`M7.6`).
