# M8 Research Direction — TA-DynaTree-CRE

**Working Title:** *TA-DynaTree-CRE: Transfer-Aware Dynamic Prompt Trees for Rehearsal-Free Continual Relation Extraction*  
**Variant với MLP:** *MLP-guided Transfer-Aware DynaTree-CRE* *(tên làm việc, chưa phải tên luận văn chính thức)*

---

## 1. Động Lực Nghiên Cứu (Từ `DT-C4.4` sang `TA-DynaTree-CRE`)

Trong `DT-C4.4` (M7.4), cấu trúc cây `Root → Cluster → Relation` được xây dựng dựa trên độ tương đồng ngữ nghĩa tĩnh từ BERT đóng băng (`t1_centered_cosine`). Tuy nhiên, một giả định ngầm của kiến trúc này cần được kiểm chứng lại:

> **Độ tương đồng ngữ nghĩa ($\cos(\tilde{c}_C, \tilde{c}_r)$) không đồng nghĩa với lợi ích chuyển giao tri thức tích cực ($T(C \rightarrow r)$) khi dùng chung frozen cluster prompt $P_C$.**

Hai quan hệ gần nhau về mặt hình thức hoặc thực thể (ví dụ cặp quan hệ anh em ngược chiều hoặc cạnh tranh trực tiếp) khi dùng chung một `cluster_prompt` $P_C$ đã đóng băng có thể:
1. Giúp học nhanh và tổng quát tốt hơn trên ít mẫu (*positive transfer*),
2. Không tạo khác biệt đáng kể (*neutral transfer*), hoặc
3. Cản trở tối ưu hoặc làm mờ ranh giới phân biệt (*negative transfer*).

Do đó, câu hỏi trung tâm dịch chuyển từ:
- *Cũ (`DT-C4.4`):* "Quan hệ mới giống cluster nào nhất?"
- *Mới (`TA-DynaTree-CRE`):* "Cluster nào chứa tri thức prompt đã học giúp quan hệ mới thích nghi tốt nhất mà không gây negative transfer?"

---

## 2. Bốn Đóng Góp Ứng Viên (Candidate Contributions)

1. **C1 — Transfer-Aware Knowledge Organization:** Đo trực tiếp khả năng chuyển giao tri thức từ các `cluster_prompts` đã đóng băng sang quan hệ mới trong giới hạn rehearsal-free.
2. **C2 — Directional Transfer Affinity Modeling:** Mô hình hóa độ tương hợp chuyển giao **có hướng** $C \rightarrow r$ từ cụm nguồn sang quan hệ đích, thay cho độ đo đối xứng $\cos(c_C, c_r)$.
3. **C3 — Lightweight MLP-Guided Tree Expansion:** Sử dụng MLP siêu nhỏ (`129` tham số) dự đoán transfer utility từ 6 đặc trưng thống kê gọn nhẹ, giúp giảm số lượt direct transfer probing tốn kém.
4. **C4 — Negative Transfer-Aware Insertion:** Chỉ kế thừa `cluster_prompt` khi có bằng chứng vượt ngưỡng lợi ích tối thiểu $\delta_{\text{abs}}$; tách cụm mới khi kế thừa gây hại hoặc không có lợi.

*(Nguyên tắc trung thực: Đây mới là đóng góp ứng viên. Chỉ khẳng định từng đóng góp sau khi đi qua đầy đủ `Gate 0`–`Gate 6` trên dữ liệu thật.)*

---

## 3. Chính Sách Ra Quyết Định Thành Công / Thất Bại (Decision Policy A–F)

| Tình huống thực nghiệm | Hành động bắt buộc |
|---|---|
| **Case A:** Direct Transfer Tree vượt Semantic Tree & Random Tree | Tiếp tục phát triển và kiểm chứng `MLPTransferAssignmentPolicy` + Partial Probing. |
| **Case B:** Direct Transfer Tree tốt hơn, nhưng MLP dự đoán kém | Giữ Direct Transfer Tree làm phương án ứng viên; đánh giá chấp nhận chi phí probe; **không ép** MLP thành đóng góp chính. |
| **Case C:** MLP Partial Probing đạt chất lượng gần Full Probing nhưng giảm mạnh compute | Xem xét đề xuất `MLP-guided Transfer Tree` làm phương án chính của luận văn (chờ M8.6 multi-seed). |
| **Case D:** MLP dự đoán tốt hơn cosine nhưng accuracy CRE toàn cục không tăng | Phân tích độ lệch giữa mục tiêu local probe (support/query loss) và global CRE objective (reranking + NCM). |
| **Case E:** Direct Transfer Tree **không** tốt hơn Semantic Tree | **Giữ nguyên `DT-C4.4`** làm phương pháp chính của luận văn; ghi nhận kết quả âm và bằng chứng đầy đủ. |
| **Case F:** Transfer Tree giảm negative transfer nhưng chưa vượt `DT-C0` | Báo cáo trung thực giá trị về tổ chức tri thức & độ ổn định; không tuyên bố superiority tổng thể. |
