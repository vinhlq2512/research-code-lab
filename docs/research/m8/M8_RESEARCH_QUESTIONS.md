# M8 Research Questions & Falsifiable Hypotheses

Mọi giả thuyết bắt đầu ở trạng thái **`NOT_TESTED`**. Không đánh dấu `SUPPORTED` nếu chỉ mới có kết quả từ một seed (`2021`), một tập dữ liệu, hoặc một chẩn đoán cục bộ.  
Thang trạng thái: `NOT_TESTED` · `PARTIALLY_SUPPORTED` · `SUPPORTED` · `NOT_SUPPORTED` · `INCONCLUSIVE`.

---

## 1. Câu Hỏi Nghiên Cứu (`RQ1–RQ8`)

| ID | Nội dung câu hỏi nghiên cứu | Mốc kiểm chứng |
|---|---|---|
| **RQ1** | Semantic similarity (`raw_cosine`, `t1_centered_cosine`) có phản ánh chính xác prompt transfer utility giữa các relation không? | `M8.1`, `M8.2` |
| **RQ2** | Gradient compatibility (cosine alignment & directional lookahead) có dự đoán được positive và negative prompt transfer không? | `M8.1`, `M8.2` |
| **RQ3** | Direct Transfer Tree (`TA-V1`) có tốt hơn Semantic Tree (`TA-B2` / `DT-C4.4`) trong rehearsal-free CRE không? | `M8.3` (Gate A) |
| **RQ4** | Relation mới có được hưởng lợi khi kế thừa frozen cluster prompt $P_C$ so với baseline không kế thừa không? | `M8.2`, `M8.3` |
| **RQ5** | Lightweight MLP (`129` params) có học được cách dự đoán transfer utility từ 6 đặc trưng cấp cụm và cấp quan hệ không? | `M8.4` |
| **RQ6** | MLP có giảm số lượng direct transfer probes (ví dụ coverage 25%–50%) mà vẫn giữ chất lượng tree assignment không? | `M8.5` |
| **RQ7** | Transfer-aware organization có giúp giảm catastrophic forgetting hoặc cải thiện new-relation learning không? | `M8.3`, `M8.6` |
| **RQ8** | Hiệu quả của phương pháp có ổn định trên FewRel, TACRED và các task distributions (`standard`, `homogeneous`, `dispersed`) qua nhiều seed độc lập không? | `M8.6` |

---

## 2. Giả Thuyết Khoa Học & Tiêu Chí Bác Bỏ (`H1–H9`)

| ID | Phát biểu giả thuyết | Tiêu chí kiểm chứng / Bác bỏ | Trạng thái |
|---|---|---|---|
| **H1** | Semantic similarity và prompt transfer utility không tương đương nhau. | Kiểm tra tương quan Spearman/Pearson và phân bố disagreement pairs giữa $\cos(c_C, c_r)$ và $T(C \rightarrow r)$. Bác bỏ nếu tương quan đơn điệu rất cao ($\rho > 0.85$) và thứ hạng parent hầu như trùng khớp. | `PARTIALLY_SUPPORTED` *(FewRel T1 & T1→T2 dev 2021: $\rho \in [-0.078, +0.067]$, trùng parent `3/10`)* |
| **H2** | Gradient cosine alignment $A_{ij}$ cung cấp thông tin bổ sung ngoài semantic similarity. | Đo tương quan riêng phần và số cặp bất đồng high-semantic / negative-gradient. Bác bỏ nếu $A_{ij}$ không tách được xung đột ngoài semantic cosine. | `PARTIALLY_SUPPORTED` *(FewRel T1 dev 2021: 42.2%–53.3% conflict; `sibling vs child` `grad=-0.471`)* |
| **H3** | Directional lookahead $D_{i \rightarrow j}$ phản ánh transfer utility tốt hơn symmetric gradient alignment trong các cặp bất đối xứng. | So sánh khả năng xếp hạng actual probe targets giữa $D_{i \rightarrow j}$ và $A_{ij}$ khi $D_{i \rightarrow j} - D_{j \rightarrow i}$ khác 0. | `PARTIALLY_SUPPORTED` *(bất đối xứng rõ trên T1, $\rho(A_{ij}, D_{ij})=0.25–0.36$; đối chiếu cấp cụm chờ M8.3)* |
| **H4** | Direct inheritance probing ($P_{\text{root}} + P_C + \Delta P_r$ vs $P_{\text{root}} + \Delta P_r$) cung cấp tín hiệu phù hợp hơn gradient alignment cho kiến trúc frozen cluster prompt. | So sánh năng lực chọn cluster cải thiện hiệu năng cây giữa Direct Probe và Gradient Affinity trên cùng `Protocol v1`. | `PARTIALLY_SUPPORTED` *(T1→T2 `shared_probe`: `8/10` dương, `7/10` vượt Condition C singleton; full tree chờ M8.3)* |
| **H5** | Transfer-based cluster assignment (`TA-V1`) cải thiện khả năng học relation mới (hoặc AIA/Forgetting) so với Semantic assignment (`TA-B2`) và Random Tree (`TA-B1`). | Bác bỏ nếu `TA-V1` không cải thiện bất kỳ primary outcome nào trước khi triển khai MLP (Gate A dừng nhánh). | `NOT_SUPPORTED` *(Group B seed 2021: `TA-V1 Matched` `57.96%` $\approx$ `TA-B1` `57.84%`/`TA-B2` `57.79%`, thua `TA-B1` ở AIA/New & thua `TA-B2` ở F; `TA-V1 Hybrid` `56.79%` < `DT-C4.4` `58.43%`)* |
| **H6** | Lightweight MLP (`129` params) có thể dự đoán transfer utility trên các cặp/quan hệ chưa probe (grouped holdout & prequential evaluation). | So với Linear predictor (`TA-V2`) và MLP-Semantic (`TA-V3`) về MAE, Spearman, best-cluster accuracy và transfer regret. | `STOPPED_BY_GATE_A` *(Dừng trước pha MLP theo Case E)* |
| **H7** | MLP-guided partial probing (`25%/50%/75%`) tạo ra đường đánh đổi accuracy/compute tốt hơn full direct probing và các heuristic cùng budget (`Random`, `Semantic Top-M`, `Linear`). | Bác bỏ nếu cùng probe budget mà MLP-guided không vượt `Semantic Top-M` hoặc `Random` về transfer regret / CRE accuracy. | `STOPPED_BY_GATE_A` *(Dừng trước pha MLP theo Case E)* |
| **H8** | Transfer-aware insertion có ngưỡng ($\delta_{\text{abs}}$) giúp giảm negative transfer so với gán cụm bắt buộc theo ngữ nghĩa. | Đo Negative Transfer Ratio ($NTR$) và số lần từ chối kế thừa giúp tránh rớt accuracy mới trên tập cặp xung đột. | `NOT_SUPPORTED` *(Tạo 9–11 cụm nhưng không cải thiện New-relation Acc hay Forgetting toàn cục so với `TA-B2` / `DT-C4.4`)* |
| **H9** | Continual MLP cập nhật tuần tự không replay có thể chịu distribution drift và forgetting giữa các miền tác vụ; L2 anchor (`TA-V8`) kiểm soát được độ trôi trọng số. | Đo pre-update MAE, score drift trên diagnostic probe cố định và assignment stability giữa `TA-V6/V7/V8`. | `STOPPED_BY_GATE_A` *(Dừng trước pha MLP theo Case E)* |
