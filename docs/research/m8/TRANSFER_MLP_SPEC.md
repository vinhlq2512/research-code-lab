# M8.4 & M8.5 Specification — Six-Feature Extractor, Lightweight Transfer MLP & Continual Stability

**Mục tiêu:** Kiểm chứng **RQ5, RQ8** và **H6, H9** — xây dựng bộ đặc trưng 6 chiều gọn nhẹ, mạng `TransferAffinityMLP` 129 tham số, các baseline đối chứng (`Linear`, `MLP-Semantic`), và cơ chế đánh giá prequential + ổn định liên tục. *(Chỉ mở khóa code chính thức sau Gate A, hoặc chuẩn bị unit/synthetic tests tách riêng).*

---

## 1. Feature Engineering (6 Đặc Trưng Cho Cặp Có Hướng $(C, r)$)

Không đưa vector concat hàng nghìn chiều vào MLP. Mọi cặp `(C: source cluster, r: new target relation)` tạo thành vector đúng 6 chiều, cố định thứ tự và version `v1`:

$$\phi(C, r) = [\phi_1, \phi_2, \phi_3, \phi_4, \phi_5, \phi_6] \in \mathbb{R}^6$$

1. **$\phi_1$ — Raw Cosine:** $\cos(c_C^{\text{raw}}, c_r^{\text{raw}})$ từ saved raw relation prototypes.
2. **$\phi_2$ — Centered Cosine:** $\cos(c_C^{\text{centered}}, c_r^{\text{centered}})$ tái sử dụng không gian `t1_centered_cosine` của `DT-C4.4`.
3. **$\phi_3$ — Head Entity-Span Similarity:** $\cos(u_C^h, u_r^h)$, trong đó với mỗi mẫu $x$ thuộc $r$, lấy hidden states của Frozen BERT ở các token thuộc span `[E1]...[/E1]` (`e_h(x) = Normalize(MeanPool(H_{head-span}))`) và trung bình hóa trên $N_r$ mẫu (`u_r^h = Normalize(\frac{1}{N_r}\sum_i e_h(x_i))`).
4. **$\phi_4$ — Tail Entity-Span Similarity:** $\cos(u_C^t, u_r^t)$ tương tự trên span `[E2]...[/E2]`.
   - *Kiểm tra biên kỹ thuật:* Không dùng NER ngoài; tận dụng `[E1]`, `[/E1]`, `[E2]`, `[/E2]` của `protocol_v1_loader.py`, xử lý an toàn multi-token entities, truncation (`max_seq_length`), multiple mentions hoặc span rỗng (fallback có kiểm soát về token marker tương ứng và ghi cờ chẩn đoán). Không lưu per-instance entity vectors qua task boundary.
5. **$\phi_5$ — Directional Dispersion Difference:** $\sigma_C - \sigma_r$ (đặc trưng **có hướng** phá vỡ đối xứng của cosine), trong đó:
   $$\sigma_r = \frac{1}{N_r} \sum_{i=1}^{N_r} \left[1 - \cos(q_i, c_r^{\text{raw}})\right]$$
   và $\sigma_C$ được tính từ trung bình weighted within-relation dispersion (kèm optional between-relation prototype dispersion của cụm, được đặc tả cố định; **không** gọi nhầm là exact instance-level cluster variance).
6. **$\phi_6$ — Source Cluster Size (Normalized):**
   $$\phi_6 = \frac{\log(1 + |\text{Leaves}(C)|)}{\log(1 + R_{\text{seen}})}$$
   Chỉ dùng số relation đã quan sát $R_{\text{seen}}$ tại thời điểm hiện tại.

### Kê Khai Bộ Nhớ Trung Thực (Memory Accounting)
Không chỉ báo cáo `129` weights của MLP; `resource_metrics.json` phải kê khai toàn bộ: `raw_prototypes` + `centered_prototypes` + `head_span_prototypes` (`768-d/rel`) + `tail_span_prototypes` (`768-d/rel`) + `dispersions` + `cluster aggregate stats` + `MLP weights (129 params)` + `anchor/scaler stats`. Đồng thời thiết kế ablation tắt $\phi_3, \phi_4$ (`no-entity-span`) để đo chi phí vs lợi ích.

---

## 2. Kiến Trúc `TransferAffinityMLP` (`129` Tham Số) & Objective

```python
class TransferAffinityMLP(nn.Module):
    def __init__(self, input_dim: int = 6, hidden_dim: int = 16) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),   # 6 * 16 + 16 = 112 params
            nn.GELU(),
            nn.Linear(hidden_dim, 1),           # 16 * 1 + 1 = 17 params -> total 129
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)
```

- **Target & Loss:** Dự đoán signed score $\widehat{T}(C \rightarrow r) = \text{MLP}_\theta(\phi(C, r))$ (cấm Sigmoid ở đầu ra). Loss chính: **Huber Loss** $\mathcal{L}_{\text{MLP}} = \text{Huber}(\widehat{T}, T_{\text{abs}})$ (MSE / pairwise ranking loss tách experiment ID riêng).
- **3 Baseline Predictors Bắt Buộc:**
  1. `Semantic Cosine Heuristic` (không học, xếp hạng bằng $\phi_1$ hoặc $\phi_2$).
  2. `Linear Transfer Predictor` (`nn.Linear(6, 1)` = 7 params, học trên cùng probe target $T_{\text{abs}}$).
  3. `MLP Semantic Predictor` (cùng 129 params nhưng target là semantic cosine chuẩn hóa thay vì direct transfer utility).

---

## 3. Cold Start, Grouped Holdout & Prequential Evaluation

- **$T_1$:** Chưa có cluster prompt cũ $\Rightarrow$ không train MLP ở $T_1$.
- **$T_2$ (Bootstrap):** Chạy full direct probing để tạo cặp $(C, r, T)$ ở $T_2$ (dùng `DirectTransferTree` quyết định cho $T_2$) và train MLP lần đầu trên $T_2$ (xóa sạch cặp dữ liệu tạm cuối $T_2$).
- **$T_3..T_8$ (Prequential Protocol):**
  1. **Pre-update Eval:** Dùng MLP từ task trước dự đoán toàn bộ cặp của $T_t$ **trước khi cập nhật**.
  2. **Probe Selection & Grouped Holdout:** Trong task có 10 target relations, đánh giá năng lực tổng quát hóa bằng **grouped split theo `target_relation_id`** (ví dụ 7 target relations train MLP / 3 target relations held-out đánh giá ranking cả hàng ứng viên của cùng relation), hoặc Leave-One-Target-Relation-Out. Tuyệt đối **không** random split từng dòng `(C, r)` vì sẽ rò rỉ target relation giữa train và holdout.
  3. **Post-update & Cleanup:** Cập nhật MLP theo policy, đo pre/post MAE, Spearman $\rho$, pairwise ranking accuracy, best-cluster accuracy, transfer regret, và giải phóng ngay cặp probing của $T_t$.

---

## 4. Độ Ổn Định Liên Tục Của MLP (`TA-V6`, `TA-V7`, `TA-V8`)

Kiểm tra **H9** qua 3 biến thể cùng kiến trúc 129 params:
- **`TA-V6` (Frozen MLP):** Train ở bootstrap $T_2$ rồi đóng băng hoàn toàn (`requires_grad = False`).
- **`TA-V7` (Continual MLP):** Cập nhật liên tục ở từng task bằng các cặp mới được phép của task hiện tại (0 replay cặp cũ).
- **`TA-V8` (Anchored MLP):** Cập nhật với L2 anchor regularization:
  $$\mathcal{L} = \mathcal{L}_{\text{Huber}} + \lambda_{\text{anc}} \|\theta - \theta_{\text{anchor}}\|_2^2$$
  Trong đó $\theta_{\text{anchor}}$ là $\theta_{\text{bootstrap}}$ hoặc $\theta_{\text{prev\_task}}$ (hai variant tách riêng; **không** gọi là EWC). Đo thêm độ trôi tham số $\|\theta_t - \theta_{t-1}\|_2$ và độ trôi dự đoán trên lưới đầu vào tổng hợp cố định (`synthetic stability grid`).
