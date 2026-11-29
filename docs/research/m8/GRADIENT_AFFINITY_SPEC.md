# M8.1 Specification — Gradient Affinity & Directional Lookahead Diagnostics

**Mục tiêu:** Kiểm chứng **RQ1, RQ2** và **H1, H2, H3** — xác định xem tương đồng ngữ nghĩa tĩnh (`raw_cosine`, `t1_centered_cosine`) và độ tương thích tối ưu hóa dựa trên gradient có cung cấp cùng thông tin hay không.  
**Phạm vi:** Giai đoạn chẩn đoán hoàn toàn tách biệt (`TA-G1`, `TA-G2`); chưa dùng để thay đổi cây chính của `DT-C4.4`.

---

## 1. Shared Probe Prompt ($P^{\text{probe}}$)

- **Hình dạng:** $P^{\text{probe}} \in \mathbb{R}^{L \times 768}$, mặc định $L = 8$ khớp `DT-C4.4`.
- **Tại $T_1$:** Khởi tạo rõ ràng một trong hai điểm đo được đặc tả trong config:
  - `init_snapshot`: clone trực tiếp `root_prompt` sau khởi tạo ở $T_1$; hoặc
  - `warmup_snapshot`: clone `root_prompt` sau một warm-up ngắn xác định trước trên $T_1$ (mặc định rõ ràng trong YAML để tái lập).
- **Tại $T_t \ge 2$:** Clone `root_prompt` đã đóng băng (`p_probe = root_prompt.detach().clone().requires_grad_(True)`). Tuyệt đối không mở khóa `root_prompt` hay đăng ký `P^{\text{probe}}` vào `prompt_bank`.

---

## 2. Controlled Probe Loss & Tính Gradient Theo Quan Hệ

Với mỗi quan hệ $r_i$ trong current task $T_t$:
$$g_i = \nabla_{P^{\text{probe}}} \mathcal{L}_i(P^{\text{probe}})$$
Để gradient phản ánh đúng ranh giới phân biệt đa lớp mà không bị suy biến về zero:
- **Reference Classifier Cố Định:** Xây dựng temporary fixed classifier $W_{\text{probe}} \in \mathbb{R}^{|\mathcal{R}_t| \times 1536}$ từ **support prototypes của chính task hiện tại** (trích ở cùng điều kiện `forward_prompted(..., P^{probe})` hoặc từ prototype nhất quán cùng không gian với đại diện truy vấn), dùng cùng hệ số scale $\tau_{\text{cls}} = 20.0$.
- **Không dùng single-class CE:** Luôn tính cross-entropy đa lớp trên toàn bộ tập quan hệ của current task (giữ cố định tập negative classes cho mọi $r_i$).
- **Quy tắc tách Support / Query trong Lookahead:** Khi đo tổng quát hóa chuyển giao theo hướng trên 5 mẫu train của $T_t$, tách rõ `source_support_samples` (dùng để lấy $g_i$ và tạo classifier prototypes) khỏi `target_query_samples` (dùng để tính $\mathcal{L}_j$; không dùng nhãn query tạo prototype).

---

## 3. Symmetric Gradient Alignment ($A_{ij}$)

$$A_{ij} = \frac{g_i^\top g_j}{\|g_i\|_2 \|g_j\|_2 + \epsilon} \in [-1, 1], \qquad \epsilon = 10^{-12}$$

- **Tính chất:** $A_{ij} = A_{ji}$ (tính đối xứng — **không** gọi là directed transfer score).
- **Zero-Gradient & Invalid Handling:** Nếu $\|g_i\|_2 < \tau_{\text{zero}}$ (hoặc chứa `NaN`/`Inf`), đánh dấu cặp là `valid = false` / `low_confidence`; **không** gán mặc định thành `0.0` (neutral transfer) khi tổng hợp thống kê.

---

## 4. Directional First-Order Lookahead ($D_{i \rightarrow j}$)

Thực hiện một bước cập nhật tạm thời cho từng source $r_i$:
$$P'_i = P^{\text{probe}} - \eta \, g_i$$
Đo mức cải thiện loss có hướng trên tập đánh giá của $r_j$:
$$D_{i \rightarrow j} = \frac{\mathcal{L}_j(P^{\text{probe}}) - \mathcal{L}_j(P'_i)}{\mathcal{L}_j(P^{\text{probe}}) + \epsilon}$$
Bất đối xứng chuyển giao:
$$\Delta^{\text{asym}}_{i,j} = D_{i \rightarrow j} - D_{j \rightarrow i}$$
*(Nếu sử dụng normalized gradient $g_i / \|g_i\|_2$ hoặc cập nhật nhiều bước, phải tách thành biến thể `normalized_step` / `multistep` riêng).*

---

## 5. Đối Chiếu Ngữ Nghĩa & Output Artifacts

Cho cùng tập $R_t$ quan hệ ở current task, xuất 4 ma trận kích thước $R_t \times R_t$ dưới `gradient_diagnostics/`:
1. `raw_cosine.csv`
2. `centered_cosine.csv`
3. `gradient_cosine.csv` ($A_{ij}$)
4. `directional_transfer.csv` ($D_{i \rightarrow j}$)
5. `gradient_norms.json`, `correlation_metrics.json` (Pearson $r$, Spearman $\rho$, conflict ratio $A_{ij} < 0$), `conflict_pairs.json` (high-semantic / negative-grad & low-semantic / positive-grad), và biểu đồ trong `figures/`.

*(Lưu ý thống kê: Các cặp $(r_i, r_j)$ cùng chia sẻ đỉnh nên không độc lập thống kê; $p$-value nếu báo cáo phải ghi chú phụ thuộc theo hàng/cột và không coi số cặp $R_t^2$ là số lần chạy thực nghiệm độc lập).*
