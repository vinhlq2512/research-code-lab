# M8 Memory Policy, Frozen-State & Experimental Integrity

Tài liệu này khóa các ràng buộc bất biến của M8 theo **Part 5**, **Part 22**, **Part 24** của đặc tả nghiên cứu và kế thừa `RD-004`, `RD-009`, `RD-013`.

---

## 1. Chính Sách Bộ Nhớ Tuyệt Đối Không Replay (Rehearsal-Free Policy)

Tại bước học task $T_t$, toàn bộ thành phần của `TA-DynaTree-CRE` **chỉ được phép truy cập**:
1. Tập `train_samples` của task hiện tại $T_t$ (strict 5-shot).
2. Local validation/support-query episodes tạo **nội bộ từ `train_samples` của $T_t$**.
3. Backbone `bert-base-uncased` đóng băng 100%.
4. Các thống kê tổng hợp cấp quan hệ / cấp cụm đã lưu trong trạng thái mô hình:
   - `raw_prototype_vector` & `prototype_vector` (`t1_centered_cosine`).
   - Aggregate `head_span_prototype` & `tail_span_prototype` ($u_r^h, u_r^t$, không lưu từng instance).
   - Aggregate relation dispersion $\sigma_r$ & cluster dispersion stats.
   - Cây `DynamicSemanticTree`, các `HierarchicalPromptBank` prompts đã freeze, trạng thái `ExpandableCosineClassifier`.
   - Trọng số `TransferAffinityMLP` (129 params) và anchor/scaler stats nếu bật.

**Nghiêm cấm tuyệt đối:**
- Load raw text samples của các task $T_1..T_{t-1}$ trong lúc train task $T_t$ hoặc train MLP.
- Replay cached instance embeddings hoặc entity-span embeddings từng câu của task cũ.
- Dùng generator sinh lại dữ liệu hoặc pseudo-features lịch sử.
- Truy cập future tasks ($T_{t+1}..T_8$), future relation labels, `test_0.txt`, hoặc `valid_0.txt` (do đã xác minh `valid_0 == test_0` ở `RD-013`) để tạo probe targets, học MLP, hoặc chỉnh ngưỡng $\delta_{\text{abs}}, \gamma, \lambda, K$.
- Lưu giữ **historical pairwise transfer training pairs** từ $T_{<t}$ để retrain MLP ở các task sau. *(Nếu có nghiên cứu thử một variant replay các cặp affinity cũ, phải tách thành auxiliary replay variant riêng biệt, không nằm trong nhóm rehearsal-free chính).*

Mọi dữ liệu tạm phục vụ probing (`P^probe`, gradient $g_i$, support/query episode tensors, cặp `(C, r, T)` của task hiện tại) **bắt buộc phải giải phóng khỏi mô hình trước khi bước sang task tiếp theo** và không lưu trong `state.pt`.

---

## 2. Chính Sách Bất Biến Trạng Thái Đóng Băng (Frozen-State Policy)

Không được thay đổi hoặc cho rò rỉ gradient vào:
1. Toàn bộ tham số `StableQueryEncoder` (`bert-base-uncased`).
2. `root_prompt` sau $T_1$.
3. Toàn bộ `cluster_prompts` thuộc các task trước.
4. Toàn bộ `leaf_prompts` thuộc các task trước.
5. `ExpandableCosineClassifier.old_weights` và `ncm_prototypes` cũ.

**Cơ chế bảo vệ kỹ thuật bắt buộc cho Probe (`M8.1` & `M8.2`):**
- Mọi probe chỉ hoạt động trên **cloned tensors** (`prompt.detach().clone()`) hoặc tham số chức năng hoàn toàn nằm ngoài `model.named_parameters()` và `main_optimizer`.
- Sau mỗi probe phase, bắt buộc kiểm tra:
  1. `assert_frozen_unchanged(...)` toàn bộ state cũ vẫn bit-identical (`torch.equal`).
  2. Không có tham số tạm nào bị đăng ký vào `prompt_bank`, `classifier`, hoặc `model`.
  3. Không tồn tại `.grad` còn sót lại trên các node chính của mô hình.
  4. State của main RNG (`random`, `numpy`, `torch`) không bị probe làm nhiễu ngoài chính sách xác định.

---

## 3. Chính Sách Task-Agnostic Inference & Benchmark Protocol

- **Inference (`Phase F`):** Tuyệt đối không dùng `task_id`, `gold_relation_id`, `gold_cluster`, hoặc provenance của tập train để lọc ứng viên.
- **FewRel Track A:** `8` tasks × `10` rels/task = `80` relations, strict `5-shot` ngay từ $T_1$.
- **TACRED Track A:** `41` relations dương trên `8` tasks theo file thứ tự chuẩn (`T1..T6, T8`: 5 rels; `T7`: 6 rels). **Không** tự hardcode `8 × 5 = 40`.
- **Chia tách Development vs Confirmatory:** `seed=2021` là **dev seed**. Sau khi đóng băng phương pháp & toàn bộ siêu tham số ở `M8.6`, kiểm tra đa seed độc lập (ưu tiên `2022–2026` nếu xác minh chưa từng sử dụng để tune) và báo cáo đầy đủ `mean ± std`, paired diff, CI, effect size và win/loss counts.
