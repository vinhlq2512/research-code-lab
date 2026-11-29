# M9.1 — Hiệu chỉnh fusion trên cache support

## Câu hỏi và thiết kế

Giả thuyết là đổi trọng số hoặc thang điểm của hai kênh làm tăng accuracy trên holdout ở K=5. H0 là các cấu hình đã định trước không cải thiện so với F05 và các đối chứng trên cùng cache. Dữ liệu phát triển duy nhất cho vòng này là FewRel A, seed 2021, fold 4, với 4 support fit và 1 support holdout mỗi quan hệ. Tám stage dùng cùng stream như M9.0. Các mẫu cũ xuất hiện ở nhiều stage, nên số dòng cache không phải số quan sát độc lập.

Dùng hai kênh có trong reference: **hybrid retrieval** và **prompted NCM**. Score raw leaf chỉ có giá trị chẩn đoán ở M9.0. `w` của M9.1 là trọng số prompted. Giá trị tương ứng trong mã DT-C4.4 là `rerank_fusion_lambda = 1 - w`. Giữ nguyên backbone, checkpoint, sampling, candidate IDs theo từng mẫu, K và prototype. Gold chỉ dùng khi tính metrics.

| Nhóm | Thay đổi đã định trước | Đối chứng |
|---|---|---|
| F00–F10 | Prompted weight 0/.10/.25/.50/.75/.90/1. Các điểm giữa dùng z-score. Hai đầu dùng score gốc của một kênh. | F05 là production fusion; hybrid Top‑1 là baseline retrieval order từ cache. |
| N | Với w=.50, so raw scale, minmax, temperature với hai cặp T đã định, log-softmax và rank. Rank xử lý đồng điểm bằng midrank. | F05. Log-softmax dùng cùng cặp T như N-TEMP-R. Hai variant phải bảo toàn thứ tự điểm sau khi trừ hằng số theo mẫu. |
| C | Với z-score, thay trọng số cố định bằng các quy tắc raw confidence, prompted confidence, agreement và relative confidence. | F05. Confidence là trung bình giữa margin tanh và một trừ entropy chuẩn hóa qua softmax. |

Chọn shortlist theo Whole T8, sau đó AIA và forgetting, ưu tiên cấu hình đơn giản theo thứ tự khai báo khi đồng điểm. Tiêu chí tín hiệu phát triển đã ghi trước khi chạy gồm tăng Whole ít nhất 1 điểm %, forgetting tăng tối đa 0,5 điểm % và New-on-arrival giảm tối đa 1 điểm %. New-on-arrival lấy trung bình accuracy của task T2–T8 ở stage xuất hiện. Trên 80 mẫu, 1 dự đoán đúng tương đương 1,25 điểm %. Các ngưỡng dùng để sàng lọc ứng viên cho một fold dev tiếp theo, chưa dùng để đổi ACTIVE_REFERENCE.

## Nghiệm thu

- Manifest M9.0 phải ghi `support_development`, fold đã định, hai fingerprint khớp và không overlap. Runner từ chối cache benchmark.
- Checksum cache phải khớp. F05 phải tái tạo từng prediction và score trong ngưỡng làm tròn float, đồng thời khớp Whole, AIA và forgetting từ metrics M9.0. Khi đồng điểm, ưu tiên slot classifier xuất hiện sớm hơn, xếp theo task rồi theo relation ID.
- Lưu metrics từng variant và stage, ma trận hiệu năng, prediction pairs và báo cáo. Đo thời gian CPU của phần rescoring từ score đã tải. Đây là một phép đo riêng của thuật toán fusion trong Python. Độ trễ end-to-end cần đo sau khi có cấu hình tích hợp vào suy luận.
- Khóa shortlist sau vòng chạy và đánh giá trước trên fold phát triển bổ sung. Kết quả được ghi là development. Tính bất định giữa seed cần các lượt confirmation độc lập.

## Chạy trên Colab

Mở `notebooks/m9_1_colab_fusion_calibration_seed2021.ipynb` bằng **File → Upload notebook**, chọn runtime CPU. Notebook gọi `experiments/calibrate_m9_fusion.py` với JSON trong `configs/dynatree_cre`. Notebook tải hai tệp từ GitHub tại commit `1e7b4f0ebd32ae648f01f0ae3ce0bdef7a181448` và kiểm tra SHA‑256 trước khi chạy. Source ZIP là phương án dự phòng. Dùng thư mục M9.0 có sẵn trên Drive hoặc tải lên `m9_0_colab_results.zip` nếu chạy từ cache đã tải về trước đó.

Cell cuối tải `m9_1_colab_results.zip` theo mẫu M7/M8. Kết quả trên Drive nằm dưới `CRE-Research/experiments/M9/M9.1/support_fold_4/seed_2021/`. Mỗi lượt có thư mục riêng. Không có training, checkpoint mới hay GPU. Chi phí dự kiến là dưới một phút sau khi đọc files và mount Drive.

## Kết quả CPU cục bộ

Đã chạy 18 cấu hình từ cache thật của run M9.0 `20261129T054455Z`. F05 khớp 360 dự đoán, Whole, AIA và forgetting. Sai khác score tối đa `2.45e-05` nằm trong ngưỡng float đã định. [Báo cáo tự sinh](../../../runs/m9_1_local_results/support_fold_4/seed_2021/report.md) · [Manifest](../../../runs/m9_1_local_results/support_fold_4/seed_2021/manifest.json)

- Hybrid Top‑1 đạt 46/80. F05 là trọng số cố định tốt nhất ở T8 với 47/80. Bốn confidence rules đều đạt 46/80.
- N-MINMAX đạt 48/80 (60,00%), cao hơn F05 một mẫu. Forgetting giảm từ 12,86% xuống 10,00%. New-on-arrival giảm từ 70,00% xuống 68,57%, vượt ngưỡng giảm 1 điểm %. Mọi cấu hình đều nằm ngoài shortlist đã định.
- Quyết định `NEEDS_MORE_EVIDENCE`. Kết quả từ một fold phát triển phục vụ phân tích score. Min-max có tín hiệu T8 để xem xét thêm khi có fold khác. DT-C4.4 giữ fusion F05. Runner đã chạy cục bộ với cả run directory lẫn ZIP cache.

## Đối chiếu Google Colab

Lượt `20261129T064025122833Z` hoàn tất trên Colab CPU. Đã xác minh 6 checksum artifact, checksum cache M9.0, cùng nội dung runner và cấu hình của commit `1e7b4f0ebd32ae648f01f0ae3ce0bdef7a181448`. Lượt đánh giá offline mất 2,06 giây. [Manifest Colab](../../../runs/m9_1_colab_results/support_fold_4/seed_2021/20261129T064025122833Z/manifest.json)

Cả 18 biến thể, 144 dòng metric theo stage, 648 ô ma trận hiệu năng và 6.480 dự đoán trùng với lượt cục bộ. Hai lượt dùng cùng cache phát triển, nên đối chiếu xác nhận tính tái lập của rescoring. Kết quả giữ `NEEDS_MORE_EVIDENCE`, giữ F05 làm reference và chưa có cấu hình đạt ngưỡng shortlist. [Báo cáo Colab](../../../runs/m9_1_colab_results/support_fold_4/seed_2021/20261129T064025122833Z/report.md)
