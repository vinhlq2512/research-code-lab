# M8.2 Specification — Direct Cluster Prompt Transfer Probing

**Mục tiêu:** Đo trực tiếp khả năng **frozen cluster prompt $P_C$** hỗ trợ thích nghi một quan hệ mới $r$ (kiểm chứng **RQ1, RQ4** và **H4**). Đây là tín hiệu giám sát gốc cho `DirectTransferTree` (`M8.3`) và `TransferAffinityMLP` (`M8.4`).

---

## 1. Hai Điều Kiện So Sánh Chính & Control Năng Lực Tham Số

Tại task $T_t \ge 2$, với mỗi cặp ứng viên `(existing_cluster C, new_relation r)`:

- **Condition A — No Inheritance (Baseline):**
  $$P_r^{\text{base}} = P_{\text{root}}^{\text{frozen}} + \Delta P_r^{\text{temp}}$$
- **Condition B — Cluster Inheritance:**
  $$P_r^{\text{inherit}(C)} = P_{\text{root}}^{\text{frozen}} + P_C^{\text{frozen}} + \Delta P_r^{\text{temp}}$$
- **Condition C — Singleton Capacity-Controlled Reference *(báo cáo tách riêng)*:**
  $$P_r^{\text{new\_cluster}} = P_{\text{root}}^{\text{frozen}} + P_{C_{\text{new}}}^{\text{temp}} + \Delta P_r^{\text{temp}}$$

Trong Condition A và Condition B, **cùng chỉ có $\Delta P_r^{\text{temp}} \in \mathbb{R}^{L \times 768}$ được cập nhật**, khởi tạo giống hệt nhau từ cùng tensor sinh bởi seed cố định; `P_root` và `P_C` lấy bản clone đóng băng hoàn toàn. Condition C giúp kiểm chứng liệu việc tạo cụm mới thực tế ở Phase D (vốn có thêm `P_{C_new}` trainable) có khác gì so với Condition A (`Root + Leaf`) do chênh lệch số tham số hay không.

---

## 2. Support / Query Cross-Fitting (5-Shot Nội Bộ Task Hiện Tại)

Chỉ sử dụng `5` mẫu train/relation của task $T_t$ hiện tại (`train_samples`), **tuyệt đối không chạm `test_0`, `valid_0`, hay mẫu task cũ**:
- Mặc định MVP: `support_shots = 3`, `query_shots = 2`, `num_folds = 3` (tạo từ tổ hợp deterministic theo seed).
- Trong mỗi fold $k$:
  - `support_samples`: dùng để thích nghi $\Delta P_r^{\text{temp}}$ và dựng support prototypes.
  - `local_query_samples`: hoàn toàn tách rời khỏi support (`disjoint`), dùng tính loss & accuracy sau thích nghi.
  - Mọi source clusters $C$ và Condition A/B/C trên fold $k$ dùng **chính xác cùng support/query split, cùng batch order, cùng negative classes, cùng learning rate, optimizer và số bước tối ưu** (`adaptation_steps = 3` mặc định + chẩn đoán `0-step` để tách *immediate transfer* khỏi *post-adaptation transfer*).

---

## 3. Controlled Multiclass Probe Classifier

Cấm train $\Delta P_r^{\text{temp}}$ chỉ trên 1 lớp vì loss sẽ tầm thường/triệt tiêu khả năng phân biệt:
- Với một target relation $r$ trong fold $k$:
  - Lấy tập negative relations cố định từ các quan hệ khác thuộc **current task $T_t$** (`fixed_current_task_negatives`).
  - Tính prototype cho từng lớp trong tập ứng viên của fold $k$ **chỉ từ support examples của fold đó** trong cùng không gian biểu diễn (`forward_prompted` của baseline / inherited condition hoặc prototype support đồng nhất được ghi rõ).
  - Trong quá trình thích nghi `adaptation_steps`, chỉ cập nhật $\Delta P_r^{\text{temp}}$ trên support loss đa lớp (so với tập negative classes cố định), rồi đánh giá `CrossEntropy` trên `local_query` của $r$.

---

## 4. Định Nghĩa Transfer Utility ($T_{\text{abs}}$ & $T_{\text{rel}}$)

Với mỗi fold $f$, từ `local_query` loss sau adaptation ($\mathcal{L}_r^{\text{base}}$ và $\mathcal{L}_r^{\text{inherit}(C)}$):

$$T_{\text{abs}}^{(f)}(C \rightarrow r) = \mathcal{L}_r^{\text{base}, (f)} - \mathcal{L}_r^{\text{inherit}(C), (f)}$$
$$T_{\text{rel}}^{(f)}(C \rightarrow r) = \frac{\mathcal{L}_r^{\text{base}, (f)} - \mathcal{L}_r^{\text{inherit}(C), (f)}}{\max\big(\mathcal{L}_r^{\text{base}, (f)}, \epsilon\big)}$$

Tổng hợp qua $F$ folds hợp lệ: $\bar{T}_{\text{abs}}(C \rightarrow r) = \frac{1}{|F_{\text{valid}}|} \sum_f T_{\text{abs}}^{(f)}(C \rightarrow r)$ kèm độ lệch chuẩn qua các fold (`fold_std`).
- Mặc định dùng **`T_abs`** làm regression target vì ổn định khi `baseline_loss` nhỏ; lưu cả `T_rel` và `local_query_acc`.
- **Không dùng Sigmoid** làm méo target có dấu (`+` = positive transfer, `0` = neutral, `-` = negative transfer).

---

## 5. Proposed API (`src/dynatree_cre/transfer/probe.py`)

```python
class DirectTransferProbe:
    def evaluate(
        self,
        relation_support: Sequence[ProtocolV1Sample],
        relation_query: Sequence[ProtocolV1Sample],
        source_cluster_prompt: torch.Tensor | None,
        root_prompt: torch.Tensor,
        classifier_context: ProbeClassifierContext,
        config: TransferProbeConfig,
    ) -> TransferProbeResult: ...
```

Schema `TransferProbeResult`: `source_cluster_id`, `target_relation_id`, `fold_id`, `baseline_loss`, `inherited_loss`, `absolute_transfer`, `relative_transfer`, `baseline_accuracy`, `inherited_accuracy`, `adaptation_steps`, `runtime_ms`, `valid`, `failure_reason`.
