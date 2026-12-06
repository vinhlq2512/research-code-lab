# RD-019 — Giao Thức Benchmark FewRel-A Disjoint cho M9 & Confirmatory (`Phương án A`)

- **Ngày:** 2026-11-29
- **Trạng thái:** Accepted
- **Liên quan:** `M9.0`, `M9.9`, `M7.6`, `docs/protocol-v1.md`, `docs/research/m9/REFERENCE_AUDIT.md`, `src/dynatree_cre/error_analysis.py`

---

## 1. Bối cảnh và phát hiện từ Audit Protocol v1
Audit trùng lặp marked-text trên `ProtocolV1` (`seed=2021`) xác nhận:
1. **TACRED Track A (`seed=2021`):** `0` marked inputs trùng giữa tập support và `2.122` mẫu test.
2. **FewRel Support Holdout Fold 4 (`320 fit / 80 holdout`):** `0` marked inputs trùng giữa `fit` và `holdout`.
3. **FewRel Track A gốc (`400 support / 8.000 test`):** Tồn tại **đúng 5 mẫu test** có `marked_text` trùng với tập 400 support (`5 / 8.000 = 0,0625%`):
   - `4` mẫu trùng **cùng nhãn**: `(task=0, rel=34, support_pos=3)`, `(task=3, rel=36, support_pos=2)`, `(task=3, rel=43, support_pos=2)`, `(task=4, rel=51, support_pos=4)`.
   - `1` mẫu trùng **khác nhãn**: `test(task=6, rel=6)` trùng `marked_text` với `train(task=6, rel=12, support_pos=3)`.
4. Ngoài ra, file `data/protocol_v1/fewrel/CFRLdata_10_100_10_5/train_0.txt` có quan hệ chỉ có đúng `5` dòng (`min=5, max=100` trên 80 quan hệ), nên không thể thay thế đồng loạt mẫu support trùng bằng mẫu thứ 6 từ `train_0.txt` mà vẫn bảo toàn phân tập 5-shot chuẩn CFRL.

---

## 2. Quyết định chính thức (`Phương án A` — Dual Reporting với Clean Disjoint Evaluation)
1. **Bảo toàn 400 support chuẩn CFRL:** Giữ nguyên thứ tự và 5 support/relation gốc trong `train_0.txt` để không làm sai lệch chuỗi huấn luyện lịch sử của Protocol v1.
2. **Đánh giá chính thức Disjoint Clean Test cho M9 (`7.995` mẫu):** Mọi lượt đánh giá benchmark mới của M9 (`M9.9` confirmation, `M7.6`, các biến thể ứng viên) trên FewRel Track A **bắt buộc dùng bản test sạch loại 5 mẫu test trùng** (`7.995` mẫu test, `0` overlap theo `audit_split_overlap`) làm thước đo chính thức và hợp lệ không rò rỉ.
3. **Đối chiếu lịch sử với ConPL / M7.4 (`8.000` mẫu):** Chỉ giữ tập `8.000` mẫu CFRL gốc ở vai trò bảng đối chiếu phụ (forensic/historical comparability với các kết quả đã công bố như `DT-C4.4 = 58,43%`), luôn kèm ghi chú rõ `5/8.000 = 0,0625%` overlap trong `train_0/test_0` CFRL.
4. **Không trộn điều kiện khi so sánh:** Trong cùng một bảng chính của `M9.9` / `M7.6`, mọi baseline (`DT-C0`, `DT-C2.1`, `DT-C4.4`) và biến thể mới của M9 phải cùng được đánh giá trên tập **disjoint `7.995` mẫu** (và cùng trên `2.122` mẫu TACRED).

---

## 3. Hành động kỹ thuật kèm theo (triển khai ở nhánh confirmatory / M9.8–M9.9)
- Bổ sung chế độ lọc deterministic 5 mẫu test trùng vào loader/benchmark M9 (chỉ tác động tập test, không đụng `train_samples`, đảm bảo `audit_split_overlap(...)["unique_marked_inputs"] == 0`) trước khi chạy `M7.6` và `M9.9`.
- Tách riêng 2 mã đánh giá trong báo cáo: `fewrel_a_cfrl_8000 (historical_ref)` và `fewrel_a_disjoint_7995 (primary_m9_confirm)`.
