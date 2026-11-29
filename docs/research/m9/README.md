# M9.0 — Chẩn đoán DT-C4.4

| Báo cáo milestone | Trạng thái |
|---|---|
| Mốc | M9.0, audit reference và phân tích lỗi |
| Trạng thái | Audit source và artifacts đã hoàn thành. Triển khai và synthetic validation đã hoàn thành. Người chạy báo đã có diagnostics Colab cho fold 4. Chờ bundle để xác minh artifacts. |
| Giả thuyết | `rerank_failed > gold_absent`, với cùng checkpoint, candidate set và stage. |
| Thay đổi | Candidate scores từ production forward, gắn gold offline; per-stage decompositions, norms, gradients và support gap; CLI xác minh aggregate, provenance và xuất artifacts. |
| Tệp | Scope chính tại `src/dynatree_cre/{model,query_encoder,trainer,checkpoint,error_analysis}.py`, `experiments/{run_dynatree_cre,diagnose_m9_candidate_reranking}.py`, test M9 và notebook. |
| Kiểm tra | DynaTree pytest suite và synthetic DT-C4.4 train 2 tasks; kiểm tra checkpoint checksum, provenance, prediction/score parity, resource counter parity, raw replay invariants và cấu trúc notebook. |
| Đã có bằng chứng | Đối chiếu aggregate/matrix lịch sử FewRel A 2021 và audit split bằng loader Protocol v1. Smoke chạy trên dữ liệu synthetic. |
| PENDING | Tải và xác minh bundle của lượt GPU 4+1, chẩn đoán checkpoint lịch sử khi có artifact, xác minh Drive/CUDA resume và chốt protocol benchmark 5-shot disjoint. |
| Kết quả thực | Artifact lịch sử ghi 4.674 đúng, 968 retrieval misses, 2.358 rerank failures. Audit split tìm 5 marked inputs trùng support/test. Holdout index 4 disjoint với 320 fit và 80 evaluation samples. Báo cáo Colab do người chạy cung cấp ghi T8 đúng 47/80, 11 mẫu thiếu gold và 22 rerank sai. |
| Quyết định | NEEDS_MORE_EVIDENCE về nguyên nhân reranking; artifact benchmark gốc dùng forensic. M9 benchmark mới trên split có overlap sẽ bị chặn. DT-C4.4 vẫn ACTIVE_REFERENCE. |
| Giới hạn | Chưa kiểm tra manifest và scores từng mẫu của lượt Colab. Checkpoint DT-C4.4 lịch sử vắng ở checkout. Seed 2021 dùng cho phát triển. Fused NCM micro và Final AA phụ thuộc cách tính. |
| Tiếp theo | Tải ZIP và đối chiếu manifest, fingerprints cùng scores của lượt Colab. Dùng support cache đã xác minh để đánh giá calibration M9.1. |

Chi tiết tại [audit reference](REFERENCE_AUDIT.md) và [đặc tả, ma trận thí nghiệm, ngân sách](EXPERIMENT_PLAN.md).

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
