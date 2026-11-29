# M9.0 — Chẩn đoán DT-C4.4

| Báo cáo milestone | Trạng thái |
|---|---|
| Mốc | M9.0, audit reference và phân tích lỗi |
| Trạng thái | Audit source và artifacts đã hoàn thành. Triển khai và synthetic validation đã hoàn thành. Colab CUDA PENDING. |
| Giả thuyết | `rerank_failed > gold_absent`, với cùng checkpoint, candidate set và stage. |
| Thay đổi | Candidate scores từ production forward, gắn gold offline; per-stage decompositions, norms, gradients và support gap; CLI xác minh aggregate, provenance và xuất artifacts. |
| Tệp | Scope chính tại `src/dynatree_cre/{model,query_encoder,trainer,checkpoint,error_analysis}.py`, `experiments/{run_dynatree_cre,diagnose_m9_candidate_reranking}.py`, test M9 và notebook. |
| Kiểm tra | DynaTree pytest suite và synthetic DT-C4.4 train 2 tasks; kiểm tra checkpoint checksum, provenance, prediction/score parity, resource counter parity, raw replay invariants và cấu trúc notebook. |
| Đã có bằng chứng | Đối chiếu aggregate/matrix lịch sử FewRel A 2021 và audit split bằng loader Protocol v1. Smoke chạy trên dữ liệu synthetic. |
| PENDING | GPU 4+1 support holdout, chẩn đoán trên checkpoint lịch sử nếu lấy được artifact, xác minh Drive/CUDA resume và benchmark 5-shot với protocol disjoint được chốt. |
| Kết quả thực | Artifact lịch sử ghi 4.674 đúng, 968 retrieval misses, 2.358 rerank failures. Audit split tìm 5 marked inputs trùng support/test. Holdout index 4 disjoint với 320 fit và 80 evaluation samples. |
| Quyết định | NEEDS_MORE_EVIDENCE về nguyên nhân reranking; artifact benchmark gốc dùng forensic. M9 benchmark mới trên split có overlap sẽ bị chặn. DT-C4.4 vẫn ACTIVE_REFERENCE. |
| Giới hạn | Chưa có sample-level benchmark mới, checkpoint DT-C4.4 vắng ở checkout, seed 2021 từng được dùng để phát triển. Fused NCM micro và Final AA phụ thuộc cách tính. |
| Tiếp theo | Chạy support holdout sau Human Gate 5. Kiểm tra calibration trên support cache, đóng băng các lựa chọn rồi mới chuyển sang inference-only weighting hoặc margin tùy cơ chế lỗi. |

Chi tiết tại [audit reference](REFERENCE_AUDIT.md) và [đặc tả, ma trận thí nghiệm, ngân sách](EXPERIMENT_PLAN.md).

## Chạy notebook M9.0

1. Mở [notebook Colab](../../../notebooks/m9_0_colab_candidate_diagnostics_seed2021.ipynb), chọn GPU runtime. Nếu source đã được commit, điền Git SHA đủ 40 ký tự. Với code chưa commit, đưa patch M9.0 lên Drive, giữ SHA gốc `7621f423a0088d8875f000257028e2faf444614f` và điền `SOURCE_PATCH`. Notebook ghi digest patch và commit gốc trong provenance.
2. Sau Human Gate 5, đặt `APPROVE_COLAB_GPU = True`. Giữ `SUPPORT_HOLDOUT_INDEX = 4` cho pilot đã predeclare. Notebook yêu cầu CUDA và kiểm tra data hashes, overlap, task counts, CUDA environment và synthetic tests trước training. BERT revision được pin; SHA này có trong log notebook TAPTA cũ, còn M7.4 manifest không ghi revision để xác nhận trùng.
3. Khi runtime dừng, chạy lại notebook với cùng SHA/patch, runtime versions và GPU model. M9 resume từ checkpoint gần nhất có checksum khớp. Task đang dang dở được chạy lại, task đã hoàn tất được giữ. Notebook ghi `COMPLETED` sau khi kiểm tra 8 checkpoints và artifacts. Chạy cùng một runtime vào một thư mục output để tránh ghi chồng.
4. Kết quả ở `CRE-Research/experiments/M9/M9.0/support_fold_4/seed_2021/` trên Drive. Đọc `diagnostics/manifest.json` và `diagnostics/reference_parity.json` trước khi dùng `candidate_diagnostics.jsonl.gz`. Artifact ghi `usage=support_development` là đầu vào M9.1. CLI hỗ trợ `--candidate-format jsonl` khi cần đọc tệp không nén.
5. Có thể khai báo `HISTORICAL_RUN_DIR` để kiểm tra checkpoint M7.4. Dùng thư mục tin cậy với `resolved_config.yaml`, metrics, manifest, resource metrics và checkpoint T8 gốc. Chế độ `HISTORICAL_LAST_STAGE_ONLY = True` phù hợp khi chỉ còn T8. Manifest đánh dấu lớp bằng chứng forensic và overlap. M9.0 không thay đổi split benchmark.

## Diễn giải

- Candidate oracle tính membership sau forward, không đưa gold vào model. `candidate_recall × conditional_fused_accuracy = fused_accuracy` ở mọi stage có hits. Top‑K dùng toán tử production theo từng K, full MRR dùng thứ tự điểm hybrid và tie-break theo relation ID tăng dần.
- “Raw” chỉ cosine raw leaf. “Hybrid” là score đi vào retrieval, cũng là kênh retrieval trong fusion. “Prompted” là candidate-conditioned NCM. “Final” là fused candidate NCM. Confusion relation và cluster dùng final prediction.
- Gradient norm là L2 tổng hợp theo thành phần trước clip trên các bước có gradient tensor. Norm/cosine đọc prompt sau mỗi task. Gap so sánh support fit và held-out trên task vừa học, với cùng model và tập nhãn seen. Các run 4+1 phục vụ phát triển, accuracy benchmark 5-shot là một đại lượng riêng.
- Artifact benchmark hiện cần checkpoint từ Drive để xác minh từng mẫu. Đối chiếu aggregate lịch sử lấy từ `runs/m7_4_colab_results/m7_4_dt_c4_4_tree_rerank/fewrel_5shot/seed_2021/`.
