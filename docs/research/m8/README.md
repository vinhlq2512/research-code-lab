# M8 — TA-DynaTree-CRE (MLP-Guided Transfer-Aware DynaTree-CRE)

**Trạng thái hiện tại:** `M8.0 — Research Preparation & Repository Impact Analysis` (`2026-11-29`)  
**Nhánh làm việc (Working Branch):** `feat/dynatree-cre` (commit base: `3b39de6`)  
**Cảnh báo khoa học:** `TA-DynaTree-CRE` là nhánh nghiên cứu mở rộng (`PROPOSED_EXPERIMENTAL`). Phương pháp ứng viên chính của luận văn **vẫn là `DT-C4.4` (`ACTIVE_REFERENCE`)** cho tới khi M8 có bằng chứng thực nghiệm độc lập hợp lệ trên Google Colab GPU.

---

## 1. Bảng Trạng Thái Phương Pháp (Research Status Registry)

| Method | Vai trò / Mô tả | Trạng thái | Nguồn xác minh |
|---|---|---|---|
| **DT-C0 (`Raw` & `Centered`)** | Frozen BERT + Nearest Prototype Control (không prompt, không train) | `ACTIVE_BASELINE` | `runs/dynatree_cre_colab_results/`, `runs/m7_diagnostics_bundle/` |
| **DT-C2.1 (`Flat Rerank`)** | Flat Leaf Prompt + Candidate-Aware Reranking | `ACTIVE_CONTROL` | `runs/m7_4_colab_results/` |
| **DT-C4.4 (`Tree Rerank`)** | Dual-Space Hybrid Tree + Candidate-Aware Prompt Reranking | `ACTIVE_REFERENCE` | `runs/m7_4_colab_results/` |
| **DT-C4.5 (`Analytic`)** | RanPAC Random Projection (`M=4096`, Gram `~90 MB`) + Reranking | `REJECTED_CONFIGURATION` | `docs/research/m7/M7_5_RESULTS_ANALYSIS.md` |
| **DT-C4.6 (`Adapter`)** | Residual Contrastive Query Adapter (`~788K` params, overfit 5-shot) | `REJECTED_CONFIGURATION` | `docs/research/m7/M7_5_ADAPTER_RESULTS_ANALYSIS.md` |
| **TA-DynaTree-CRE (`TA-*`)** | Transfer-Aware Dynamic Prompt Trees (+ Gradient/Probe/MLP) | `PROPOSED_EXPERIMENTAL` | Thư mục này (`docs/research/m8/`) |

---

## 2. Kết Quả Seed 2021 Đã Xác Minh Từ Artifacts (Development Evidence)

> **Quy tắc trình bày (`M8 Part 2.2`):** Tuyệt đối **không trộn** `Whole Accuracy`, `Average Accuracy (AA)`, `NCM Accuracy` và `Cosine Accuracy`. Trên FewRel (`8 × 10 × 100 = 8,000` mẫu test đều nhau), `NCM Whole ≈ NCM AA`; trên TACRED (`41` relations qua `8` tasks, riêng `T7` có `6` relations), `Whole != AA` do số lượng mẫu test khác nhau giữa các task.

| Method | Dataset (Seed 2021) | NCM Whole Acc | NCM Final AA | NCM AIA | NCM Forgetting | Cosine Whole Acc | Artifact Source |
|---|---|---:|---:|---:|---:|---:|---|
| **DT-C0 Raw** | FewRel Std (80) | **60.08%** | 60.08% | 70.42% | **11.80%** | 60.08% | `runs/dynatree_cre_colab_results/` |
| **DT-C0 Centered** | FewRel Std (80) | 58.61% | 58.61% | 68.92% | 12.44% | 58.61% | `runs/dynatree_cre_colab_results/` |
| **DT-C4 MVP** | FewRel Std (80) | 57.23% | 57.23% | 68.06% | 16.71% | 51.18% | `runs/dynatree_cre_colab_results/` |
| **DT-C2.1 Flat Rerank** | FewRel Std (80) | 56.81% | 56.81% | 68.64% | 20.24% | 54.51% | `runs/m7_4_colab_results/` |
| **DT-C4.4 Tree Rerank** | FewRel Std (80) | **58.43%** | 58.42% | **69.71%** | **17.79%** | **55.38%** | `runs/m7_4_colab_results/` |
| **P4** *(comparator cũ)* | FewRel Std (80) | 57.57% | — | — | — | — | `docs/research/p4-diagnosis/ERROR_ANALYSIS.md` |
| **DT-C0 Raw** | TACRED (41) | 41.75% | **43.27%** | **62.85%** | **13.55%** | 41.75% | `runs/m7_diagnostics_bundle/` |
| **DT-C0 Centered** | TACRED (41) | 41.85% | **43.27%** | 61.47% | 16.22% | 41.85% | `runs/m7_diagnostics_bundle/` |
| **DT-C4 MVP** | TACRED (41) | 36.95% | 37.84% | 57.78% | 16.82% | 35.25% | `runs/dynatree_cre_colab_results/` |
| **DT-C2.1 Flat Rerank** | TACRED (41) | **42.74%** | 41.23% | 61.30% | 25.88% | 41.80% | `runs/m7_4_colab_results/` |
| **DT-C4.4 Tree Rerank** | TACRED (41) | 42.55% | **41.51%** | **62.84%** | **22.03%** | **41.89%** | `runs/m7_4_colab_results/` |
| **P4** *(E013)* | TACRED (41) | 42.45% | — | 63.46% | 14.55% | — | `docs/research/migrations/RESEARCH_DIRECTION_MIGRATION.md` |

**Trạng thái M7.6 (Kiểm tra ngày 2026-11-29):**
- **Chưa thực hiện:** Chưa có file cấu hình `*m7_6*` trong `configs/dynatree_cre/` và chưa chạy đối chứng Parameter-Matched (`DT-C4.4` $L=8$ vs `DT-C2.1` $L=9$) hoặc Multi-Seed (`2021–2025`). M8 ghi nhận rõ khoảng trống này và không đánh đồng kết quả dev `seed=2021` là confirmatory evidence.

---

## 3. Kết Quả Kiểm Toán Repository & Phân Tích Tác Động (Impact Analysis)

### 3.1. Hiện trạng Git, Tests, Skills & Dữ liệu
- **Git & Branch:** `feat/dynatree-cre` (synced tới `3b39de6`), có 1 file phân tích chưa commit là `docs/research/m7/M7_5_ADAPTER_RESULTS_ANALYSIS.md`. Không tự động commit theo quy tắc repository.
- **Test Suite:** `.venv/bin/pytest -q` chạy ngày `2026-11-29` đạt **`118 passed in 17.51s`** (trên encoder `synthetic_tiny`).
- **Skills:** `.agents/skills/` có 125 thư mục kỹ năng chuyên ngành (`transformers`, `peft`, `experimental-design`, `hypothesis-generation`, `literature-review`, `statistical-analysis`, `rigor-reviewer`, `0-autoresearch-skill`, v.v.); `vibe-research-workflow` không có sẵn trong repository.
- **Dữ liệu cục bộ & TACRED:** Thư mục `data/protocol_v1/` chưa tải trên máy local (được thiết lập động qua `scripts/setup_protocol_v1_data.py` trên Colab). Xác nhận từ artifact `runs/m7_4_colab_results/**/tacred_5shot/**/metrics.json`: TACRED Track A có **41 relations dương across 8 tasks** (`T1..T6, T8`: 5 rels/task; **`T7`: 6 rels**), khớp với `ProtocolV1Dataset` (`assert self.total_relations in (40, 41, 80)`). Kiểm tra `RD-013` trước đó cũng xác nhận `valid_0.txt == test_0.txt` theo byte trong `CFRLdata_10_100_10_5`, nên nghiêm cấm dùng `valid_0` để tune M8.

### 3.2. Phân Tích Tác Động Mã Nguồn Thực Tế (`src/dynatree_cre/`)

| Module hiện tại | Trách nhiệm thực tế (đã đọc trực tiếp) | Khả năng tái sử dụng & Điểm mở rộng cho M8 |
|---|---|---|
| `src/data/protocol_v1_loader.py` | Load TSV CFRL, chèn marker `[E1]`, `[/E1]`, `[E2]`, `[/E2]`, tách `words`, `head_indices`, `tail_indices` theo từng sample. | Tái sử dụng trực tiếp để tìm token spans giữa `[E1]..[/E1]` và `[E2]..[/E2]` khi tính feature entity-span (`\phi_3, \phi_4`) mà **không cần NER ngoài**, kèm xử lý truncation/invalid span/multiple mentions. |
| `src/dynatree_cre/query_encoder.py` | `StableQueryEncoder`: 100% frozen BERT ở `.eval()`; `encode_query` (`@no_grad`) rút `entity_pair` (`1536-d`), `forward_prompted` nối `[prompt_embeds, word_embeds]` và giữ autograd cho prompt. | Cần mở rộng có kiểm soát: (1) hàm helper rút hidden sequence hoặc aggregate head/tail span vectors (`@no_grad`, trên support batch); (2) hỗ trợ functional forward trên tensor prompt clone/tạm trong M8.1–M8.2 mà không chạm `self.encoder`. |
| `src/dynatree_cre/prototype_bank.py` | Lưu `RelationPrototype` (`raw_prototype_vector` và `prototype_vector` centered từ `anchor_mean` cố định sau $T_1$). | Thêm field tùy chọn (backward-compatible) cho aggregate `head_span_prototype`, `tail_span_prototype`, và `within_relation_dispersion` $\sigma_r$ (tính trong task hiện tại, không giữ per-instance embeddings). |
| `src/dynatree_cre/tree.py` | `DynamicSemanticTree`: dựng cây $T_1$ bằng cosine HAC (average linkage) và mở rộng $T_2..T_8$ qua `insert_task_relations()` với 11 bất biến (`validate_invariants`). | Tách bước ra quyết định gán nút thành abstraction `TreeAssignmentPolicy` (mặc định giữ nguyên semantic rule của `DT-C4.4` để không sai lệch kết quả cũ; các policy M8 gọi `commit_assignments()` qua cùng `_add_leaf_to_cluster` / `_create_cluster_with_leaf`). |
| `src/dynatree_cre/prompt_bank.py` | `HierarchicalPromptBank`: quản lý `root_prompt`, `cluster_prompts`, `leaf_prompts` dạng `[L, 768]`, `compose_for_relation_ids`, `apply_freeze_policy` loại node cũ khỏi optimizer. | Đọc frozen `root_prompt` & `cluster_prompts[cid]` dạng `.detach().clone()` làm nguồn bất biến cho M8.1–M8.2; tuyệt đối không đăng ký temporary probe prompts vào `nn.Module` chính. |
| `src/dynatree_cre/classifier.py` | `ExpandableCosineClassifier` (`old_weights` buffer + `current_weights` param + `ncm_prototypes` buffer). | Không thay đổi trong M8; giữ nguyên lớp làm classifier chính thức và bổ sung probe classifier tạm tách biệt hoàn toàn trong `src/dynatree_cre/transfer/`. |
| `src/dynatree_cre/router.py` & `model.py` | `TaskAgnosticRouter` (`hybrid_tree_routing`, `gamma=0.25`) và `DynaTreeCREModel.forward_candidate_rerank`. | Giữ nguyên hoàn toàn cho M8 MVP để cô lập tác dụng của **tree organization** khỏi cơ chế retrieval/reranking. |
| `src/dynatree_cre/trainer.py` & `checkpoint.py` | Vòng đời Phase A–G, `_train_step_candidate_rerank` (`0.5 * loss_global + 0.5 * loss_cand`), `assert_frozen_unchanged`, checkpoint `state.pt`. | Tích hợp Phase C mở rộng cho `TreeAssignmentPolicy`, cập nhật predictor ở bootstrap/continual task (khi bật), giải phóng sạch trạng thái probe tạm trước Phase D/G, mở rộng checkpoint có tương thích ngược. |
| `src/dynatree_cre/config.py` | Dataclasses `MethodConfig`, `PrototypeConfig`, `TreeConfig`, `PromptConfig`, `RoutingConfig`, `ClassifierConfig`, `MemoryConfig`, `TrainingConfig`. | Thêm `TransferConfig` tùy chọn (`enabled: false` mặc định) để YAML cũ `DT-C0..DT-C4.6` chạy lại 100% y nguyên. |

---

## 4. Mục Lục Tài Liệu M8 (`docs/research/m8/`)

| Tài liệu | Nội dung chính |
|---|---|
| [`M8_RESEARCH_DIRECTION.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/M8_RESEARCH_DIRECTION.md) | Động lực chuyển từ semantic similarity sang transferability, 4 candidate contributions, chính sách Case A–F |
| [`M8_RESEARCH_QUESTIONS.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/M8_RESEARCH_QUESTIONS.md) | Chi tiết `RQ1–RQ8` và `H1–H9` với tiêu chí bác bỏ |
| [`M8_RELATED_WORK.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/M8_RELATED_WORK.md) | Phân tích Taskonomy, TAG, DTVG, Relation Net, PCGrad, Transferability/CL + Ma trận so sánh & Research Gap |
| [`M8_METHOD_SPEC.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/M8_METHOD_SPEC.md) | Kiến trúc tổng thể `TA-DynaTree-CRE`, tích hợp Phase A–G với `DT-C4.4`, Checkpoint & Artifact policy |
| [`GRADIENT_AFFINITY_SPEC.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/GRADIENT_AFFINITY_SPEC.md) | Đặc tả `M8.1`: Shared Probe Prompt, Gradient Cosine Alignment, Directional Lookahead |
| [`DIRECT_TRANSFER_PROBING_SPEC.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/DIRECT_TRANSFER_PROBING_SPEC.md) | Đặc tả `M8.2`: Direct Cluster Inheritance Probing, Support/Query cross-fitting, Singleton capacity control |
| [`TRANSFER_TREE_SPEC.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/TRANSFER_TREE_SPEC.md) | Đặc tả `M8.3`: Cold start T1, Transfer Insertion Rule, Gate A viability |
| [`TRANSFER_MLP_SPEC.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/TRANSFER_MLP_SPEC.md) | Đặc tả `M8.4–M8.5`: 6 features, 129-param MLP, Baselines, Grouped Holdout & Continual MLP Stability |
| [`PARTIAL_PROBING_SPEC.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/PARTIAL_PROBING_SPEC.md) | Chiến lược chọn lọc probe `25%/50%/75%/100%`, Transfer Regret & Compute Fairness |
| [`MEMORY_POLICY.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/MEMORY_POLICY.md) | Quy tắc Strict Rehearsal-Free, Frozen State isolation & Validation Integrity |
| [`M8_IMPLEMENTATION_PLAN.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/M8_IMPLEMENTATION_PLAN.md) | Lộ trình `M8.0–M8.6`, Quality Gates 0–6, Compute execution schedule |
| [`M8_TEST_PLAN.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/M8_TEST_PLAN.md) | Unit tests, Research Invariant tests, và 6 kịch bản tích hợp tổng hợp (`Scenario A–F`) |
| [`M8_EXPERIMENT_REGISTRY.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/M8_EXPERIMENT_REGISTRY.md) | Bảng `TA-B0..B2`, `TA-G1..G2`, `TA-V1..V8` & Groups A–F (trạng thái `PLANNED`) |
| [`M8_RESULTS_ANALYSIS.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/M8_RESULTS_ANALYSIS.md) | Khung ghi nhận kết quả thực nghiệm (chưa có kết quả M8 thật) |
| [`M8_KNOWN_LIMITATIONS.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/m8/M8_KNOWN_LIMITATIONS.md) | Các giới hạn đã biết trước khi thực nghiệm và kế hoạch kiểm soát |
