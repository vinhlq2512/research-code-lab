# M8 Known Limitations & Risk Mitigation Register

Tài liệu ghi nhận minh bạch các giới hạn cấu trúc và rủi ro phương pháp luận đã nhận diện ngay từ bước `M8.0`.

1. **Nhiễu 5-shot trong Direct Transfer Probe (`M8.2`):**
   - Mỗi quan hệ chỉ có `5` mẫu train; tách `3` support / `2` query qua `3` folds tạo phương sai cao ở $T_{\text{abs}}$ và $T_{\text{rel}}$. Phải báo cáo variance qua các fold và so sánh thêm `0-step` probing để tách immediate vs post-adaptation transfer.
2. **Độ lệch mục tiêu giữa Local Probe và Global CRE Accuracy (`M8.2` vs `Phase E/F`):**
   - Probe chỉ thích nghi `leaf_prompt` trên local multiclass split nhỏ trong `3` bước ngắn, trong khi hiệu năng cuối phụ thuộc vào `15` epochs Candidate-Aware training ($\mathcal{L}_{\text{global}} + \mathcal{L}_{\text{cand}}$), `Hybrid Router`, và `PromptedNCM` trên toàn bộ $80$ (hoặc $41$) quan hệ. Do đó, thắng trong probe không mặc nhiên kéo theo tăng CRE accuracy toàn cục (*Case D*).
3. **Chi phí Direct Probing có thể chi phối Compute (`M8.2–M8.3`):**
   - Dù `TransferAffinityMLP` chỉ có `129` tham số, việc chạy $R_t \times C_t \times \text{num\_folds} \times \text{steps}$ lượt `forward_prompted` + `backward` làm chi phí dựng cây tăng đáng kể. Phải benchmark runtime T1–T2 trước khi chạy full 8 tasks.
4. **Chi phí Bộ nhớ của Feature Prototype Banks (`M8.4`):**
   - Lưu `head_span_prototype` và `tail_span_prototype` (`2 × 768` floats / relation) tốn bộ nhớ gấp hàng chục lần trọng số `129` của MLP. Phải hạch toán đủ vào `resource_metrics.json` và chạy ablation tắt entity-span features.
5. **Chênh lệch Parameter Capacity giữa Kế thừa cụm cũ và Tạo singleton mới (`M8.2–M8.3`):**
   - `Condition A` (`Root + Leaf`) có ít tham số trainable hơn lúc Phase D khi thực tế tạo cụm mới (`Root + New Cluster + Leaf`). Cần đối chứng thêm `Condition C` (capacity-controlled singleton) để không quy nhầm hiệu ứng số tham số thành lợi ích hay tác hại chuyển giao.
6. **Không có `M7.6` Multi-Seed trước khi mở M8 & Overfitting vào Seed `2021`:**
   - Toàn bộ kết quả `M7.0–M7.5` hiện mới chạy trên `seed=2021` (ngoại lệ `valid_0 == test_0` trong `CFRLdata_10_100_10_5` đã ghi tại `RD-013`). M8 nghiêm cấm dùng `test_0`/`valid_0` để tune và chỉ dùng `2022–2026` làm confirmatory multi-seed sau khi đóng băng toàn bộ phương pháp ở `M8.6`.
7. **Lệch phân bố TACRED (`41` relations across `8` tasks):**
   - Task `T7` của TACRED chứa `6` quan hệ thay vì `5`, dẫn tới `Whole Accuracy != Final AA`. Cần luôn đọc số lượng quan hệ động từ `ProtocolV1Task` và báo cáo tách biệt hai chỉ số.
8. **Sự trôi phân phối của Continual MLP (`M8.5`):**
   - Không lưu historical `(C, r, T)` pairs làm replay đồng nghĩa MLP khi cập nhật qua các task sau có thể quên calibration ở các miền trước; cần kiểm chứng `TA-V6 / V7 / V8`.
