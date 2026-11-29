# M9 — Đặc tả, ma trận và ngân sách

Mã M9.0–M9.9 là mã nghiên cứu đề xuất sau M8; giữ tên DT-C4.4 và dùng cấu hình benchmark M7.4 qua schema hiện có. Đối chiếu với [reference audit](REFERENCE_AUDIT.md). Sổ M7.6 giữ luồng parameter-matched độc lập; chia sẻ runs sau xác minh provenance và không gán kết quả phát triển thành confirmation.

## Đối chứng và quy tắc chọn

Mỗi cặp giữ backbone revision, tokenizer, marker, representation, task order, shot indices, seed, dataset/eval split, raw/feature replay M=0, prompt L=8, K=5, optimizer/epochs, fusion, cluster configuration và prototype procedure, trừ biến có tên trong ma trận. Với mỗi run lưu config đã resolve, cả hai SHA của stream, Git SHA, environment/backbone snapshot, checkpoint, performance matrix và metrics từ runner. Tính memory của toàn bộ retained method state và latency với cùng GPU/batch.

Dev 2021 đã exposed kết quả benchmark. Dùng 4 support fit + 1 holdout/relation chọn trước theo thứ tự support chuẩn, cùng vị trí cho mọi variant trong fold. Báo cáo fold ID và fingerprint; nếu cần thêm độ tin cậy, dùng các fold đã predeclare, mỗi fold dựng lại stream, prototypes, cây và prompt từ fit partition. Đối chiếu train và held-out ở cùng stage và cùng seen label space. Mẫu benchmark test bị loại khỏi đường tuning. Sau khi khóa lựa chọn và chốt benchmark disjoint, fit lại đủ 5 support cho confirmation và chỉ đọc test để đánh giá. Ghi quyết định protocol về 5 marked inputs trùng của FewRel A trước khi tạo config benchmark hoặc công bố so sánh mới. Không đọc cache benchmark M9.0 để chọn lambda, threshold hoặc candidate. Chọn seeds 2022–2025 sau audit notebook/Drive và biên bản chọn mô hình; nếu đã exposed, đăng ký seeds mới trước execution. Mỗi seed là một cặp độc lập; task và sample là các quan sát phụ thuộc.

## Ma trận và định nghĩa hoàn thành

Mỗi hàng chỉ định giả thuyết, H0, biến, failure mode, scope và DoD. Kết quả, decision, Git SHA và path thực được điền từ run manifest trong báo cáo kết quả. Ngoài aggregate lịch sử M9.0, các thử nghiệm chưa có bằng chứng được ghi PENDING. Các mức gate là tiêu chí dự kiến, cần chốt trước khi xem benchmark mới.

| ID | Câu hỏi, giả thuyết và H0 | Biến, phạm vi và kiểm soát | Rủi ro, chỉ số và DoD |
|---|---|---|---|
| M9.0 | Rerank tạo nhiều lỗi hơn retrieval miss. H0: rerank failures ≤ misses. | DT-C4.4 K5, scoring unchanged. Dùng evaluator thật, đối chiếu aggregate M7.4 forensic và chạy support-holdout sạch. | Tie và K=1, raw/hybrid tên dễ lẫn. Có score rows, phân rã exhaustively, recall/MRR/confusion, norm/cosine/gradient, train vs heldout, predictions regression và provenance. |
| M9.1 / F00–F10 | Calibration giảm lỗi conditional và tăng Whole. H0: không cải thiện trên holdout với candidate set cố định. | Tái dùng zscore, minmax, none và 3 modes M7.4. Offline w=0/.10/.25/.50/.75/.90/1, thêm temperature, log-softmax, rank; thử confidence deterministic từng rule, từ margin/entropy. | Temperature tuyến tính có thể triệt tiêu sau zscore. Cache chỉ devel support. DoD gồm numeric guards, parity w=.5, giữ K, selection log và inference overhead. |
| M9.2 / W | Kiểm soát scale cluster giúp phân biệt relation. H0: không tăng conditional/Whole ở chế độ matched. | W-B0 và cluster weight 0/.25/.50/.75/1.50; root/leaf =1. Đo inference-only mismatch riêng, rồi retrain nhất quán. So component/final norm, deterministic gate rồi scalar bounded nếu có tín hiệu. | Prototype và query embedding lệch nếu tái dùng old NCM. W-V0 là diagnostic. DoD gồm equality w=1, freeze/broadcast/serialization, norm control, forgetting/new và params. |
| M9.3 / I | Semantic residual init hội tụ nhanh hơn random norm-matched. H0: không có lợi khi đồng norm. | Reuse normal/zero_leaf/embedding_stats; deterministic description token embeddings hoặc mapping được kiểm tra từ hidden/support; subtract centroid metadata, eta .01/.05/.10 theo norm reference. | BERT hidden 1536 và input embedding 768 khác space. Chỉ dùng seen descriptions. DoD có trước/sau, curves, gradients/norm và đối chứng norm-matched. |
| M9.4 / HN | Margin có tác dụng bổ sung ngoài CA-CE. H0: không cải thiện prompted conditional và confusion. | Baseline CA-CE, hardest 1 trước; top-2, same cluster, old, mixed, focal sau. Search margin rồi weight rồi strategy, theo cosine đã bỏ scale 20 hoặc rescale có ghi. | Regularizer quá mạnh, negatives thiếu và K=1. DoD gồm zero weight parity, old freeze/no replay, score margins, K3/5/10, confusions và compute. |
| M9.5 / R | Shrink hoặc decorrelate residual cải thiện heldout. H0: giảm train score nhưng heldout không tăng. | Mean squared leaf L2 lambda 0/1e-4/1e-3/1e-2; squared cosine với cluster/root/parent; leaf dropout 0/.05/.10, từng biến. | Zero norms, NaNs, over-regularization. DoD có lambda=0 parity, curves và train/heldout diagnosis. |
| M9.6 / P | Prototype chất lượng hơn cải thiện retrieval hoặc prompted score. H0: không tăng recall/conditional ở đúng representation space. | Reuse normalized-before/after mean và prototype shrinkage M7.5; compare mean-only, weighted support, semantic, hierarchical; multi-mode chỉ khi có support và kiểm tra ổn định. | Tách raw, centered và prompted spaces. Centroid drift tác động old retrieval. DoD gồm recall, final, memory, explicit freeze/change policy. |
| M9.7 / SC | Multi-parent giúp quan hệ chia sẻ tri thức. H0: gain không vượt hard-parent hoặc tăng forgetting. | Hard, top-2 uniform, top-2 semantic, top-3 semantic. Freeze old mixture vs recompute là đối chứng khác; query gate khi đã có scoring protocol. | Soft-mix M5 không phải multi-parent relation prompts. Tạo DAG-like composition, test sum-to-one, K cap, stable history, overhead. |
| M9.8 / C | Các cải tiến độc lập có lợi cộng thêm và hierarchy đóng góp. H0: enhanced flat ngang/vượt combined hierarchy. | Chỉ combine components đã pass dev, leave-one-out đầy đủ. Enhanced TA-B0-like flat nhận cùng loss/fusion và làm retrieval-match control, song song natural hybrid variant. | Interactions và negative transfer. DoD gồm paired controls và config freeze trước test. |
| M9.9 / Confirm | Candidate có paired gain bền qua seeds/task streams/datasets. H0: paired gain không đạt ngưỡng đã đăng ký. | Baselines DT-C0 raw/centered, Leaf L8/L9, TA-B0, TA-B2, DT-C4.4, enhanced flat và candidate, tùy phạm vi được định trước. A standard, B semantic homogeneous, C cross-task dispersed và TACRED 41. | Pair seed/order/samples; report từng seed, mean, SD, paired delta, CI/effect size, thích hợp với n nhỏ. Chọn primary endpoint và xử lý multiplicity trước. Báo cáo benchmark plots/matrix từ artifacts. |

Advanced deferred: reparameterization chỉ khi saturation của direct leaf được xác nhận; deep prompts chỉ khi shallow train/heldout plateau sau đối chứng scale/capacity; progressive schedule chỉ khi có bằng chứng gradient imbalance. Cần parameter/compute matching và test old-state stability.

## Kế hoạch triển khai theo đường chạy hiện có

1. M9.0 dùng archive `runs/m7_4_colab_results`, production candidate forward trong `src/dynatree_cre/model.py` và loader Protocol v1. Ghi scores, ranks và predictions qua cờ opt-in của forward và CLI đọc checkpoint, gắn gold sau forward. Dùng xuất CSV và compressed JSON Lines làm mặc định nhẹ, Parquet tùy chọn, không có text.
2. Test seams là inference forward có/không diagnostic, metric reducer, artifact CLI, và synthetic trainer train T1→T2 / resume. Lấy loss, prompt grads và support-gap qua trainer opt-in. Bảo vệ memory và run provenance; thử hồi phục sau ngắt ở task boundary.
3. M9.1 chuẩn hóa offline từ cache hỗ trợ; M9.2 thêm hệ số vào cả single/batched prompt composition; M9.4 nối margin vào candidate logits hiện hành. Sau khi M9.0 có evidence từng mẫu, quyết định thứ tự 1–4 dựa trên calibration, confusion và norm.
4. M9.3/5/6 dùng các hooks hiện có tại prompt bank, trainer và prototype bank; M9.7 lưu mixture per relation/version trong checkpoint. M9.8/9 build config qua cùng `DynaTreeConfig` và runner. Không thay đổi default paths hoặc official evaluator semantics.
5. Colab M9.0 trước. Các notebook sau dùng cùng checkout/environment, dữ liệu fail-fast, artifact validation và các checkpoints theo task. Kết thúc notebook bằng cell ZIP và `files.download` theo M7.4/M8.3. Bundle gồm config, manifests, metrics, matrices và diagnostics; checkpoint `.pt` nằm trên Drive. Sau mỗi mốc, ghi giả thuyết, files/tests, runs/metrics, decision, limitations, action.

## Ngân sách trước khi chạy

Mốc lịch sử M7.4 ghi 215 s train, 819 s eval, 22,75 ms/mẫu T8, peak 2,23 GB allocated và 6,56 MB T8 checkpoint. Chi phí oracle, khởi động, install và sweep thêm ngoài hai trường thời gian. Ước lượng dưới đây dùng **17,2 phút/run** làm proxy tối thiểu từ train + eval của đúng artifact, không phải SLA GPU khác. Lấy 8 × 6,56 MB ≈ 53 MB/run làm dự trù checkpoint. Diagnostics gzip cần đo thực tế; reserve 50 MB cho T1–T8 score rows, 100 MB/run nếu lưu cả checkpoints và diagnostics. Colab reserve ít nhất 4 GiB VRAM, 1 GiB trống Drive cho M9.0 và ghi thời lượng, GPU, alloc sau pilot.

| Giai đoạn | Số lượt dự kiến | GPU proxy, phụ thuộc |
|---|---:|---|
| M9.0 reference audit | 1 support-holdout run; tối đa 1 forensic scoring job nếu có checkpoint M7.4 | Forensic T8 ~3 phút, all stages ~14 phút theo proxy. Holdout đánh giá 360 stage-sample thay vì 36.000; pilot reserve 20 phút theo proxy chuẩn rồi cập nhật từ thực đo. Kiểm tra provenance/Gate 5 trước. |
| M9.1 | 1 support cache dùng chung, 7 fixed weight + normalization/confidence offline | 0 GPU cho rescoring. Thu scores dùng support-holdout M9.0. |
| M9.2 | 0–2 inference-only scoring và tối đa 4 retrain sàng lọc đầu | ≤69 phút retrain, mở rộng sau signal. |
| M9.4 | Tối đa 6 lượt shortlist | ≤104 phút proxy, thứ tự margin → weight → strategy, không tích Descartes. |
| M9.3 / 5 / 6 | 4 / 4 / 4 lượt sàng lọc đầu | ~207 phút tổng; chỉ khi chẩn đoán biện minh. |
| M9.7 / M9.8 | 3 / tối đa 8, phụ thuộc số components | ≤190 phút proxy; cắt khi thiếu evidence. |
| M9.9 | Tối thiểu 3 × 4 seeds cho A nếu reference, candidate và enhanced flat; trừ runs M7.6 tái dùng | ~207 phút A trước tái dùng. Full 9 × 4 × 4 là 144 lượt, ~41 giờ proxy và 7,6 GB checkpoints; mở B/C/TACRED theo stage gate. |

## Quyết định và tiêu chí

- Gate 0 gồm tests, parity, no task/gold/future access, no raw replay, resume integrity. Vi phạm là INVALID_EXPERIMENT.
- Gate 1 so với reference cùng môi trường trên dev. Mức +0,5 / +1 / +2 điểm % là đề xuất. Có thể cân nhắc conditional/forgetting với lý do predeclared.
- Gate 2 đề xuất F tăng tối đa 0,5 điểm %, New-on-arrival giảm tối đa 1 điểm %. Gate 3 giới hạn 1,5× latency và đo retained memory đầy đủ. Gate 4 yêu cầu paired multi-seed, enhanced flat và ablation trước đề xuất thay ACTIVE_REFERENCE.
- Trạng thái lựa chọn: ACCEPT_FOR_CONFIRMATION, REJECT, NEEDS_MORE_EVIDENCE, INVALID_EXPERIMENT, DEFER_HIGH_COST. Tại source audit hiện tại dùng NEEDS_MORE_EVIDENCE cho nguyên nhân cụ thể và cho các biến thể kiến trúc.
