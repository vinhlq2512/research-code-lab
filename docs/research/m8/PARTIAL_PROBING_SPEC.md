# M8.5 Specification — Partial Probing & Compute Efficiency

**Mục tiêu:** Kiểm chứng **RQ6** và **H7** — liệu `TransferAffinityMLP` có giảm mạnh số lượt direct transfer probing (ví dụ 25%–50% budget) mà vẫn giữ chất lượng tree assignment và hiệu năng CRE tiệm cận Full Probing (`100%`) hay không.

---

## 1. Khái Niệm Coverage & Accounting Chi Phí Thực Tế

Với $R_t$ quan hệ mới ở task $T_t$ và $C_t = |\mathcal{C}_{<t}|$ cụm cũ đã train:
- Số cặp full probing tối đa: $N_{\text{full}} = R_t \cdot C_t$.
- Độ phủ (Probe Coverage):
  $$\text{ProbeCoverage} = \frac{N_{\text{probed}}}{N_{\text{full}}} \in \{0.25, 0.50, 0.75, 1.00\}$$

**Quy tắc đo compute trung thực (`M8 Part 13.2 & 13.4`):**
- Không chỉ đếm số cặp `N_probed`; phải log đầy đủ **baseline probes** (`Condition A` theo từng fold), **inherited probes** (`Condition B`), **số folds**, **adaptation steps**, **tổng số BERT forward + backward passes**, và **wall-clock time (ms)**.
- **Không** tuyên bố MLP tiết kiệm compute nếu trong pha chạy thực nghiệm vẫn phải tính gần như đủ `N_full` chỉ để tạo nhãn train MLP. Phải tách rạch ròi:
  1. *Diagnostic offline matrix:* Evaluator tính ma trận đầy đủ để chấm MAE / Regret của predictor; Decision Algorithm chỉ nhìn đúng tập `N_probed` và **cấm** MLP học từ các ô bị che. Báo cáo tách biệt `simulated_deployment_compute` vs `actual_diagnostic_compute`.
  2. *Real partial-probing deployment (`TA-V5`):* Chỉ chạy `DirectTransferProbe` trên đúng các cặp được scheduler chọn, không tính các ô còn lại.

---

## 2. Bốn Chiến Lược Chọn Cặp Probe (Cùng Budget `N_probed`)

1. **`Random` (`Baseline Control`):** Lấy mẫu ngẫu nhiên xác định theo seed trong ngân sách `ProbeCoverage`.
2. **`Semantic Top-M` (`Heuristic Control`):** Với mỗi quan hệ $r$, chỉ probe $M$ cụm có $\phi_1 / \phi_2$ cao nhất.
3. **`Predictor-Guided` (`TA-V5`):** Dùng $\widehat{T}(C \rightarrow r) = \text{MLP}_\theta(\phi(C, r))$ xếp hạng tất cả cụm, chỉ chọn Top-$M$ cụm có điểm dự đoán cao nhất (hoặc qua gating sơ bộ) để xác minh bằng `DirectTransferProbe`.
4. **`Active Heuristic` *(Tùy chọn)*:** Ưu tiên probe các cặp có điểm dự đoán $\widehat{T}$ nằm gần ngưỡng $\delta_{\text{abs}}$ hoặc vùng bất định dự đoán giữa Top-1/Top-2 *(gọi rõ là **heuristic boundary/uncertainty proxy**, không gọi là calibrated Bayesian uncertainty).*

So sánh tại **cùng `N_probed`**: `Random`, `Semantic Top-M`, `Linear Predictor + Top-M`, `MLP + Top-M`, và mốc `Full Direct Probing (100%)`.

---

## 3. Luồng Quyết Định & Transfer Regret

```text
New relation r (với R_t quan hệ trong T_t)
  → Tính 6 đặc trưng φ(C, r) cho mọi cụm đã học C ∈ C_{<t}
  → Predictor dự đoán T_hat(C -> r) cho mọi C
  → ProbeScheduler chọn tập con cặp (C, r) theo ngân sách ProbeCoverage
  → DirectTransferProbe chỉ xác minh các cặp được chọn
  → Hợp nhất kết quả đo thật (đối với cặp đã probe) + dự đoán MLP (đối với cặp chưa probe)
  → Áp dụng Insertion Rule (T* > δ_abs) để Insert hoặc Create Cluster
  → Nếu được phép, update MLP bằng đúng các cặp đã probe hợp lệ (rồi xóa cặp tạm)
```

- **Độ đo Transfer Regret:**
  $$\text{Regret}(r) = \max\!\big(0, \max_{C \in \mathcal{C}_{<t}} T(C \rightarrow r)\big) - T_{\text{selected}}(r)$$
  Trong đó: với quyết định *tạo cụm mới*, `T_selected(r) = 0` khi đánh giá theo chuẩn *no-inheritance reference* (`Root + Leaf`), hoặc lấy giá trị đo tương ứng của *capacity-controlled new-cluster reference* (`Root + New Cluster + Leaf`) và ghi rõ cả hai, tuyệt đối không trộn định nghĩa.
