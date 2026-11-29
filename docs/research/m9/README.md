# M9.0 — Chẩn đoán DT-C4.4

| Báo cáo milestone | Trạng thái |
|---|---|
| Mốc | M9.0, audit reference và phân tích lỗi |
| Trạng thái | Audit source và artifacts đã hoàn thành. Triển khai và synthetic validation đã hoàn thành. Lượt Colab fold 4 đã hoàn tất và được xác minh từ artifacts. |
| Giả thuyết | `rerank_failed > gold_absent`, với cùng checkpoint, candidate set và stage. |
| Thay đổi | Candidate scores từ production forward, gắn gold offline; per-stage decompositions, norms, gradients và support gap; CLI xác minh aggregate, provenance và xuất artifacts. |
| Tệp | Scope chính tại `src/dynatree_cre/{model,query_encoder,trainer,checkpoint,error_analysis}.py`, `experiments/{run_dynatree_cre,diagnose_m9_candidate_reranking}.py`, test M9 và notebook. |
| Kiểm tra | DynaTree pytest suite và synthetic DT-C4.4 train 2 tasks; kiểm tra checkpoint checksum, provenance, prediction/score parity, resource counter parity, raw replay invariants và cấu trúc notebook. |
| Đã có bằng chứng | Đã kiểm tra fingerprints, parity từng stage, 360 score rows và SHA‑256 của 8 checkpoint trên Drive. Đã đối chiếu aggregate/matrix lịch sử và kiểm tra split qua loader Protocol v1. |
| PENDING | Xác minh resume sau gián đoạn trên Colab CUDA (khi chạy GPU M9.2) và chẩn đoán checkpoint lịch sử M7.4 nếu có artifact trên Drive. Protocol 5-shot disjoint đã chốt theo [RD-019](../decisions/RD-019-m9-fewrel-disjoint-benchmark-protocol.md). |
| Kết quả thực | Artifact lịch sử ghi 4.674 đúng, 968 retrieval misses, 2.358 rerank failures. Audit split tìm 5 marked inputs trùng support/test. Holdout index 4 disjoint với 320 fit và 80 evaluation samples. Lượt Colab fold 4 có T8 đúng 47/80, 11 mẫu thiếu gold và 22 rerank sai. |
| Quyết định | NEEDS_MORE_EVIDENCE về nguyên nhân reranking; protocol FewRel-A disjoint (`7.995` mẫu test sạch + bảng đối chiếu CFRL `8.000`) đã chốt tại [RD-019](../decisions/RD-019-m9-fewrel-disjoint-benchmark-protocol.md). DT-C4.4 vẫn ACTIVE_REFERENCE. |
| Giới hạn | Lượt Colab dùng một fold và một seed cho phát triển. Checkpoint DT-C4.4 benchmark lịch sử chưa có trong checkout. Fused NCM micro và Final AA phụ thuộc cách tính. |
| Tiếp theo | Đã chạy M9.1 offline trên cache đã xác minh. Xem [thiết kế, kết quả và notebook M9.1](M9_1_FUSION_CALIBRATION.md). |

Chi tiết tại [audit reference](REFERENCE_AUDIT.md) và [đặc tả, ma trận thí nghiệm, ngân sách](EXPERIMENT_PLAN.md).

## Kết quả Colab đã xác minh

Run `20261129T054455Z` chạy trên Tesla T4 với CUDA 13.0, mã nguồn `10177f49fe2d81f361521991b804a7d57f3ed9a8`. Manifest ghi seed 2021, fold 4, 320 mẫu fit và 80 mẫu holdout, M=0 và dataset fingerprint `9d4ade6ae0`. [Manifest run](../../../runs/m9_0_colab_results/support_fold_4/seed_2021/manifest.json) · [Manifest diagnostics](../../../runs/m9_0_colab_results/support_fold_4/seed_2021/diagnostics/manifest.json)

| Chỉ số trên fold phát triển | Kết quả |
|---|---:|
| T8 fused NCM Whole | 58,75% |
| AIA / Forgetting | 63,94% / 12,86% |
| T8 Old / New | 58,57% / 60,00% |
| T8 R@1 / R@3 / R@5 / R@10 | 57,50% / 77,50% / 86,25% / 95,00% |
| T8 conditional accuracy / prompted-only NCM | 68,12% / 52,50% |
| Train / diagnostics | 161.26 s / 10.41 s |
| Peak GPU allocated / retained numeric state | 2.232 GB / 4.583 MB |

- Ở T8, fusion sửa 4 dự đoán sai từ hybrid Top‑1 và làm sai 3 dự đoán từng đúng. Kết quả tăng từ 46/80 lên 47/80. Trong 22 lỗi có gold trong Top‑5, 18 lỗi chọn nhầm quan hệ cùng cụm. [Dữ liệu từng mẫu](../../../runs/m9_0_colab_results/support_fold_4/seed_2021/diagnostics/candidate_diagnostics.jsonl.gz)
- Task T8 đạt 100,00% trên mẫu đã fit và 60,00% trên 10 mẫu holdout của task mới. Mẫu fit cũng tham gia xây prototype. Đây là quan sát từ một fold phát triển và là cơ sở chọn phép chẩn đoán tiếp theo. [Tổng hợp từng stage](../../../runs/m9_0_colab_results/support_fold_4/seed_2021/diagnostics/error_analysis.json)
- Bundle tải về là `m9_0_colab_results.zip`. Bản giải nén theo bố cục các lượt M7/M8 nằm tại `runs/m9_0_colab_results/support_fold_4/seed_2021`. Checkpoint đầy đủ vẫn lưu trên Drive.

## Chạy notebook M9.0

1. Mở [notebook Colab](../../../notebooks/m9_0_colab_candidate_diagnostics_seed2021.ipynb), chọn GPU runtime. Notebook dùng Git SHA `10177f49fe2d81f361521991b804a7d57f3ed9a8`. Nếu repo yêu cầu quyền truy cập, cấp quyền GitHub cho Colab và dùng Colab Secret `GITHUB_TOKEN` với quyền đọc repo để checkout.
2. Sau Human Gate 5, đặt `APPROVE_COLAB_GPU = True`. Giữ `SUPPORT_HOLDOUT_INDEX = 4` cho pilot và chạy các cell **Chuẩn bị**, **Dữ liệu**, **Train hoặc resume**. Notebook dùng YAML DT-C4.4 của M7.4, kiểm tra CUDA, data hashes và split trước khi gọi trainer.
3. Nếu runtime ngắt, chạy lại với cùng Git SHA, environment và thư mục Drive. Trainer bắt đầu từ checkpoint đã hoàn tất có checksum khớp. Metrics và checkpoints lưu ở `CRE-Research/experiments/M9/M9.0/support_fold_4/seed_2021/`.
4. Khi cần score từng mẫu, đặt `RUN_DIAGNOSTICS = True` rồi chạy cell **Xuất diagnostics sau train**. Đọc `diagnostics/manifest.json` và `diagnostics/reference_parity.json` trước khi dùng cache cho M9.1.
5. Cell cuối **Tải bundle kết quả** theo mẫu M7/M8. Cell nén manifest, config, metrics, matrices và diagnostics nếu có thành `m9_0_colab_results.zip` rồi tải qua trình duyệt. Checkpoints `.pt` vẫn ở Drive. Nếu run đã có trên Drive, chạy riêng cell tải với runtime CPU.
6. Để audit checkpoint M7.4, gọi `experiments/diagnose_m9_candidate_reranking.py` trên Colab GPU với `--run-dir`, `--output-dir`, `--backbone-revision` và `--allow-historical-checkpoints`. Dùng thêm `--last-stage-only` nếu chỉ còn checkpoint T8.

## Diễn giải

- Candidate oracle tính membership sau forward, không đưa gold vào model. `candidate_recall × conditional_fused_accuracy = fused_accuracy` ở mọi stage có hits. Top‑K dùng toán tử production theo từng K, full MRR dùng thứ tự điểm hybrid và tie-break theo relation ID tăng dần.
- “Raw” chỉ cosine raw leaf. “Hybrid” là score đi vào retrieval, cũng là kênh retrieval trong fusion. “Prompted” là candidate-conditioned NCM. “Final” là fused candidate NCM. Confusion relation và cluster dùng final prediction.
- Gradient norm là L2 tổng hợp theo thành phần trước clip trên các bước có gradient tensor. Norm/cosine đọc prompt sau mỗi task. Gap so sánh support fit và held-out trên task vừa học, với cùng model và tập nhãn seen. Các run 4+1 phục vụ phát triển, accuracy benchmark 5-shot là một đại lượng riêng.
- Artifact benchmark hiện cần checkpoint từ Drive để xác minh từng mẫu. Đối chiếu aggregate lịch sử lấy từ `runs/m7_4_colab_results/m7_4_dt_c4_4_tree_rerank/fewrel_5shot/seed_2021/`.
