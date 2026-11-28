# RD-017 — M8 Scope Boundaries, Rehearsal-Free Transfer Probing & Reference Method Protection

- **Ngày:** 2026-11-29
- **Trạng thái:** Accepted
- **Liên quan:** M8 (`TA-DynaTree-CRE`), kế thừa `RD-004`, `RD-009`, `RD-013`, `RD-014`

---

## 1. Bối cảnh & Quyết định bảo toàn `DT-C4.4`
Sau chuỗi kiểm chứng M7.0–M7.5 trên Colab (`seed=2021`), `DT-C4.4` đạt `58.43%` NCM Whole trên FewRel Std và `42.55%` NCM Whole trên TACRED với `3.87 MB` bộ nhớ. Tuy nhiên, cấu trúc cây ngữ nghĩa dựa trên `t1_centered_cosine` giả định độ tương đồng ngữ nghĩa kéo theo chuyển giao tích cực. M8 mở hướng nghiên cứu `TA-DynaTree-CRE` để kiểm chứng giả định này.

- **Quyết định 1 (Protected Candidate Main Method):** Giữ `DT-C4.4` ở trạng thái `ACTIVE_REFERENCE`. Toàn bộ config `dt_c0..dt_c4`, `m7_*` và logic mặc định của `DT-C4.4` phải được bảo toàn 100% và pass regression tests. Không thay thế `DT-C4.4` bằng bất kỳ biến thể `TA-*` nào trước khi M8 vượt qua `Gate 3–Gate 6`.

## 2. Ranh giới Rehearsal-Free & Isolation cho Transfer Probing (`M8.1–M8.5`)
- **Quyết định 2 (Strict Current-Task Cross-Fitting):** Mọi gradient affinity (`M8.1`) và direct transfer probing (`M8.2`) chỉ được dùng `train_samples` hiện có của task $T_t$ (tách fold nội bộ deterministic, mặc định 3-support / 2-query). Tuyệt đối không dùng `test_0.txt`, `valid_0.txt` (`RD-013`), mẫu task cũ, hoặc lưu historical `(C, r, T)` pairs làm replay buffer cho `TransferAffinityMLP`.
- **Quyết định 3 (Functional Cloned Probe Isolation):** Mọi bước thích nghi thử nghiệm trong probe chỉ chạy trên tensor clone tách rời khỏi `model` và `main_optimizer`, giải phóng toàn bộ tại ranh giới task và tự động kiểm tra bit-exact bất biến cho frozen BERT, root, cluster/leaf/classifier cũ.
- **Quyết định 4 (Controlled Classifier & Capacity Control):** Mọi probe bắt buộc dùng multiclass probe classifier cùng negative classes cố định từ current task (cấm single-class CE làm gradient bằng 0 hoặc mục tiêu tầm thường) và đối chứng thêm nhánh `Root + New Cluster + Leaf` để cô lập yếu tố số tham số trainable khỏi hiệu ứng kế thừa cluster cũ.

## 3. Triển khai theo Cổng Chất Lượng (Staged Gate A)
- **Quyết định 5 (Gate A Viability Check):** Hoàn thành tuần tự `M8.0 → M8.1 (Gradient) → M8.2 (Direct Probe) → M8.3 (Direct Transfer Tree)`. Chỉ chuyển sang triển khai đầy đủ `M8.4 (129-param MLP)` và `M8.5 (Partial Probing)` nếu `M8.3` chứng minh được transfer probing phân tách được nguồn chuyển giao khác semantic tree và tạo cải thiện thực chất trên ít nhất một chỉ số chính mà không do tăng ngân sách tham số. Nếu thất bại (`Case E`), dừng mở rộng và ghi nhận kết quả âm trung thực.
