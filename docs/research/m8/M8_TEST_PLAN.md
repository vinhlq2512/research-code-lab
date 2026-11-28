# M8 Test Plan — Unit, Research Invariants & Synthetic Integration Scenarios

Thư mục kiểm thử dự kiến: `tests/dynatree_cre/transfer/` (chạy offline trên CPU với `backbone_name: synthetic_tiny`, bên cạnh bộ `118` regression tests hiện hữu của `M0–M7`).

---

## 1. Unit Tests (`M8.1 – M8.5`)

1. **`test_gradient_affinity.py` & `test_directional_lookahead.py` (`M8.1`):**
   - Gradient cosine đối xứng ($A_{ij} = A_{ji}$) và đường chéo bằng $1.0$ khi gradient khác zero.
   - Đúng dấu alignment cho hai gradient cùng hướng vs ngược hướng; không dùng single-class CE làm gradient = 0.
   - Xử lý zero-gradient (`||g|| < eps`) và `NaN`/`Inf` (đánh dấu `valid=False`, không gán mặc định thành `0.0`).
   - Directional lookahead tạo được trường hợp bất đối xứng $D_{i \rightarrow j} \neq D_{j \rightarrow i}$ trên dữ liệu tổng hợp.
   - Cloned `P^probe` bị giải phóng sạch, `root_prompt` và `query_encoder` không đổi từng bit.
2. **`test_episode_builder.py` & `test_probe.py` (`M8.2`):**
   - Support và local-query tách rời tuyệt đối (`support ∩ query == ∅`), deterministic theo seed.
   - Local-query hoàn toàn bị loại khỏi bước tạo support prototypes và adaptation updates.
   - Controlled multiclass probe classifier dùng cùng tập negative classes và cùng leaf initialization giữa Condition A (`Root + Leaf`), Condition B (`Root + Cluster + Leaf`), và Condition C (`Root + New Cluster + Leaf`).
   - Kiểm chứng trường hợp tổng hợp positive transfer ($T_{\text{abs}} > 0$) và negative transfer ($T_{\text{abs}} < 0$).
   - `assert_frozen_unchanged` pass, `main_optimizer` không bị chạm, không đăng ký parameter tạm vào `DynaTreeCREModel`.
3. **`test_assignment_policy.py` (`M8.3`):**
   - Bao phủ: all-positive candidates, all-negative candidates (bắt buộc tạo cụm mới, không chọn cụm ít âm nhất), near-zero candidates, invalid scores fallback, chỉ có 1 cụm, 0 cụm, tie-break deterministic theo `cluster_id`, old parent assignments không bao giờ đổi.
4. **`test_features.py` (`M8.4`):**
   - Đầu ra chính xác 6 chiều theo đúng thứ tự $[\phi_1..\phi_6]$ và hữu hạn.
   - Pooling chính xác span `[E1]...[/E1]` và `[E2]...[/E2]` theo offsets của `protocol_v1_loader.py` (kể cả multi-token, truncated span, không phụ thuộc NER ngoài).
   - $\phi_5 = \sigma_C - \sigma_r$ có hướng ($A \rightarrow B \neq B \rightarrow A$); $\phi_6$ chỉ dùng $R_{\text{seen}}$.
   - Serialization round-trip của aggregate entity-span prototypes & dispersions khớp bit/float.
5. **`test_predictor.py` (`M8.4` & `M8.5`):**
   - `TransferAffinityMLP` có **chính xác `129` trainable parameters** (`6×16+16 + 16×1+1`), đầu ra signed (không bị ép qua Sigmoid), có gradient flow, deterministic init và checkpoint round-trip.
6. **`test_probe_scheduler.py` (`M8.5`):**
   - Tuân thủ chính xác ngân sách `ProbeCoverage`, cấm truy cập ô bị che, tách grouped target-relation holdout (không split cùng `target_relation_id` vào cả train lẫn holdout), không probe trùng cặp và tính đúng runtime/BERT forwards.

---

## 2. Research Invariant Tests (`test_no_replay.py`, `test_frozen_state.py`)

- [ ] `exemplar_budget == 0`, zero historical raw/feature replay, zero historical `(C, r, T)` pair replay trong checkpoint và `trainer`.
- [ ] Zero access tới future tasks, `test_0`, hoặc `valid_0`.
- [ ] Inference hoàn toàn task-agnostic (`use_task_id=False`, `use_gold_relation=False`).
- [ ] `query_encoder`, `root_prompt` (sau $T_1$), old `cluster_prompts`, old `leaf_prompts`, old classifier weights, và old `ncm_prototypes` giữ nguyên bất biến (`torch.equal`) qua mọi bước probe và train.
- [ ] Checkpoint/resume qua ranh giới task không sinh duplicate tree nodes và khôi phục nguyên vẹn `TransferAffinityMLP` + statistics.
- [ ] Toàn bộ `118` tests & configs `DT-C4.4` hiện tại tiếp tục pass không đổi kết quả.

---

## 3. Synthetic Integration Scenarios (`test_integration.py`)

*(Chỉ kiểm chứng logic hệ thống, **không** dùng kết quả synthetic làm bằng chứng accuracy trên dữ liệu thật).*

- **Scenario A (Semantic cao / Transfer âm):** Semantic similarity $\approx 0.9$, direct/synthetic transfer $T < 0$ $\Rightarrow$ từ chối kế thừa, tạo cluster mới.
- **Scenario B (Semantic trung bình / Transfer dương):** Semantic similarity $\approx 0.4$, $T > \delta_{\text{abs}}$ $\Rightarrow$ chấp nhận kế thừa đúng cụm nguồn.
- **Scenario C (Directional asymmetry):** $C_A \rightarrow r_B$ dương nhưng chiều đảo âm $\Rightarrow$ 6-feature MLP phân biệt được hai chiều.
- **Scenario D (Toàn bộ cụm đều âm):** Mọi $T(C \rightarrow r) < 0$ $\Rightarrow$ bắt buộc tạo cụm mới (chống bẫy Z-score).
- **Scenario E (Hai cụm dương ngang nhau):** $T(C_1 \rightarrow r) \approx T(C_2 \rightarrow r) > \delta_{\text{abs}}$ $\Rightarrow$ vẫn insert vào cụm thắng (tie-break deterministic) khi `use_margin_gate = false`.
- **Scenario F (Resume qua task boundary):** Lưu checkpoint sau $T_k$ và resume $\Rightarrow$ khớp tree state, MLP weights và logits.
