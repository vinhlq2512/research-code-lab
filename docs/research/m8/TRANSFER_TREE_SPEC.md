# M8.3 Specification — Direct Transfer Tree (`TA-V1` & Gate A)

**Mục tiêu:** Kiểm chứng **RQ3, RQ4, RQ7** và **H5, H8** — xác định xem việc dùng `DirectTransferProbe` để quyết định gắn cụm hay tách cụm mới (`DirectTransferAssignmentPolicy`) có vượt trội hơn `SemanticTree` (`TA-B2` = `DT-C4.4` topology) và `RandomTree` (`TA-B1`) khi giữ nguyên hoàn toàn phần retrieval/reranking hay không.

---

## 1. Cold Start Tại $T_1$ & Expansion Ở $T_2..T_8$

- **Tại $T_1$ (`task_id == 0`):** Chưa có cluster prompt lịch sử nào được huấn luyện $\Rightarrow$ giữ nguyên `T1 semantic clustering` (`t1_centered_cosine`, average-linkage HAC, `t1_quantile = 0.70`) của `DT-C4.4`, huấn luyện candidate-aware đầy đủ rồi đóng băng `root` và `T1` cluster/leaf prompts.
- **Tại $T_t \ge 2$ (`task_id >= 1`):**
  1. Snapshot tập `existing_trained_clusters` $\mathcal{C}_{<t}$ và frozen `cluster_prompts` ngay đầu task (**không** xem cụm mới vừa tách trong chính task $T_t$ là nguồn tri thức đã học cho các quan hệ còn lại của $T_t$).
  2. Tính prototypes mới (`raw`, `centered`, `head/tail span`, `dispersion`).
  3. Đánh giá $T(C \rightarrow r)$ từ $\mathcal{C}_{<t}$ tới từng $r \in \mathcal{R}_t$.
  4. Áp dụng quy tắc chèn để quyết định gắn $r$ vào $C^*$ hay tạo cluster mới.
  5. Commit toàn bộ gán nút vào `DynamicSemanticTree`, đồng bộ `prompt_bank`, kiểm tra invariants, giải phóng state probe tạm, rồi chạy **Phase E Candidate-Aware Training**.

---

## 2. Quy Tắc Gán Cụm & Chống Negative Transfer (Insertion Rule)

Cho một quan hệ mới $r$, tìm cụm nguồn tốt nhất trong các cặp hợp lệ:
$$C^* = \arg\max_{C \in \mathcal{C}_{<t}} T(C \rightarrow r), \qquad T^* = T(C^* \rightarrow r)$$

- **Điều kiện chính (Absolute Utility Gate):**
  $$\text{Nếu } T^* > \delta_{\text{abs}} \implies \text{Insert } r \text{ vào } C^* \text{ (tie-break theo cluster\_id nhỏ nhất).}$$
  $$\text{Ngược lại } (T^* \le \delta_{\text{abs}} \text{ hoặc mọi probe invalid}) \implies \text{Tạo cluster mới cho } r.$$
- **Margin Gate (Tùy chọn phụ, mặc định tắt):** Chỉ dùng làm heuristic phụ khi muốn probe thêm nếu $T^* - T(C^{(2)} \rightarrow r) \le \delta_{\text{gap}}$. **Không** tự động tạo singleton chỉ vì hai cụm đều có transfer dương ngang nhau.
- **Cấm chỉ dùng Z-score ngưỡng:** Nếu mọi cụm đều mang transfer âm ($T < 0$), Z-score chuẩn hóa theo cụm vẫn gán điểm dương cho cụm "ít tệ nhất" $\Rightarrow$ sai nguyên lý chống negative transfer.
- **Biến thể fallback cho quan hệ bị từ chối:** Mặc định MVP tạo singleton cluster riêng; có thể thử gom nhóm các quan hệ mới bị từ chối trong cùng $T_t$ bằng `t1_centered_cosine` ở một variant phụ tách biệt.
- **Ràng buộc đột biến cây:** Chỉ `insert` và `create`; cấm `split`, `merge`, `reparent`, `prune` trên nút cũ.

---

## 3. Abstraction & Thí Nghiệm Kiểm Soát (`TA-B0`, `TA-B1`, `TA-B2`, `TA-V1`)

```python
class TreeAssignmentPolicy(Protocol):
    def assign(
        self,
        task: ProtocolV1Task,
        new_prototypes: dict[int, RelationPrototype],
        tree_snapshot: TreeSnapshot,
        context: AssignmentContext,
    ) -> list[NodeAssignment]: ...
```

Để cô lập hoàn toàn **cấu trúc cây** trong Group B:
- So sánh: **`TA-B0`** (Flat Root + Leaf), **`TA-B1`** (Random Tree cùng budget số cụm tham chiếu), **`TA-B2`** (Semantic Tree = `DT-C4.4` topology), **`TA-V1`** (Direct Transfer Tree).
- **Cố định đồng nhất giữa 4 nhánh:** `raw_cosine` retrieval (hoặc matched retrieval), cùng `top_k = 5`, cùng hard-negative selection (`M = 4`), cùng candidate reranking & fusion $\lambda = 0.5$, cùng $L = 8$, cùng `ExpandableCosineClassifier` + `PromptedNCM`. Hybrid tree routing (`gamma = 0.25`) được đánh giá ở cấu hình tự nhiên tách biệt.

---

## 4. Gate A — Điều Kiện Đi Tiếp Sang `M8.4` (MLP)

Chỉ triển khai đầy đủ `M8.4–M8.5` khi `TA-V1` thỏa:
1. Direct probing đo được sự khác biệt rõ ràng giữa các source clusters (`fold_std` chấp nhận được).
2. Transfer-based assignment **không** lặp lại gần như 100% lựa chọn của Semantic Tree.
3. `TA-V1` cải thiện ít nhất một outcome chính (New Relation Acc, NTR reduction, AIA, hoặc Forgetting) và mức cải thiện không chỉ đến từ việc đẻ thêm singleton làm tăng số `cluster_prompts`.
Nếu không đạt, đánh dấu `Case E`, phân tích nguyên nhân, giữ `DT-C4.4` và không phình thêm độ phức tạp.
