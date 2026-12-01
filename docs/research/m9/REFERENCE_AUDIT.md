# M9 — Audit DT-C4.4 và phạm vi bằng chứng

## Nguồn và trạng thái

Audit checkout `feat/dynatree-cre` tại `7621f423a0088d8875f000257028e2faf444614f`, cộng RD‑018 đang có trong checkout làm việc. Roadmap DynaTree kết thúc M7 trước khi mở M8. M9 là nhánh nghiên cứu mới sau M8.3, song song với M7.6 đã vạch kế hoạch. DT-C4.4 giữ vai trò ACTIVE_REFERENCE. Gate A thất bại và M8.4/M8.5 dừng theo Case E. Kết quả âm TA-V1 được giữ trong M8.

| Mốc | Phạm vi đã có | Bằng chứng và phần M9 có thể dùng |
|---|---|---|
| M1 | DT-C0 cosine raw/centered, frozen BERT | DT-E001 và M7.0 TACRED. Đối chứng retrieval, tách các lượt local sanity khỏi bảng Colab. |
| M2 | DT-C1 hard và DT-C2 soft relation prompts | DT-E003 smoke. DT-C2 và stress streams trong `runs/dynatree_cre_colab_results`. |
| M3 | Khởi tạo cụm T1 bằng average linkage, khoảng cách cosine, quantile | `tree.py`, tests tree; dùng cho đối chứng topology. |
| M4 | Chèn quan hệ hoặc tạo cụm theo threshold, đông cứng prompt cũ | Tests invariant và bundle MVP. Centroid cụm có thể đổi khi thêm leaf dù cluster prompt giữ nguyên. |
| M5 | DT-C3 tree/flat route và DT-C4 hierarchical soft routing | MVP soft-mix tạo một prompt trộn mỗi truy vấn, trong khi DT-C4.4 chấm từng prompt candidate. Hai cơ chế trả lời các câu hỏi khác nhau. |
| M6 | Trainer, matrix, checkpoint theo task, synthetic resume | `test_integration_e2e.py`; notebooks Colab MVP; checkpoint legacy lưu đủ để resume giữa task theo phạm vi mô tả bên dưới. |
| M7.0–7.1 | Audit TACRED, tensor equality, 2×2 routing, recall và confusion | `diagnostic.py` và legacy CLI dựng lại soft-mix. Báo cáo stage của trainer DT-C4.4 đã có recall/conditional từng stage. |
| M7.2–7.3 | Dual-space, size correction và gamma hybrid | Bundle Colab seed 2021 theo các task stream. Gamma trọng số retrieval cluster. |
| M7.4 | DT-C2.1 và DT-C4.4, Candidate-Aware CE, sweep K/mode | Manifests `04298ea`, FewRel A/B/C và TACRED. Có metrics, matrices, resolved config, sweep; thư mục checkpoint FewRel A hiện không có `state.pt`. |
| M7.5 | Analytic/RanPAC, semantic shrinkage từ relation name, contrastive adapter | `edda9c7` / `3b39de6`, bundles Colab 2021. Descriptor trong retrieval có thể tái dùng với analytic head tắt; adapter giảm Whole trên FewRel A. |
| M7.6 | DT-C2.1 L=9 parameter match và multi-seed | STATUS và RD‑018 ghi ready. Không tìm thấy run DynaTree tương ứng seed 2022–2025 hoặc bundle M7.6 trong checkout. `tapta_multiseed_final_colab.ipynb` và E019 thuộc nhánh TAPTA cũ. Cần kiểm tra Drive và lịch sử chọn mô hình trước khi phân loại seed held-out. |
| M8.0–8.2 | Spec, gradient affinity và direct probe | `f6f55a9` / `b5943ac`, bundle T1 và T1–T2. Gradient overlap trên probe khác gradient theo thành phần trong DT-C4.4. |
| M8.3–8.5 | TA-B0/B1/B2 và TA-V1 matched/hybrid | Năm Colab run `7621f42`. RD‑018 giữ reference, suspend MLP và partial probing. |

## Cấu hình đối chiếu

- Config chuẩn là [M7.4 DT-C4.4 FewRel A](../../../configs/dynatree_cre/m7_4_dt_c4_4_tree_rerank_fewrel_5shot_seed2021.yaml). Controls là [DT-C2.1](../../../configs/dynatree_cre/m7_4_dt_c2_1_flat_rerank_fewrel_5shot_seed2021.yaml), [TA-B0](../../../configs/ta_dynatree_cre/ta_b0_flat_root_leaf_fewrel_5shot_seed2021.yaml) và [TA-B2](../../../configs/ta_dynatree_cre/ta_b2_semantic_tree_matched_fewrel_5shot_seed2021.yaml).
- FewRel A dùng `standard_random`, `conpl_seed_shuffle`, 8 × 10, 5 support và 100 test mỗi relation, seed 2021, dataset SHA bắt đầu `105e7ede38`, order SHA bắt đầu `ab4bc736aa`. BERT `bert-base-uncased`, chiều 768, vector ghép hai marker mở dài 1536, max input 128. Encoder đóng băng và chạy eval. Markers mới dùng trung bình embedding vocabulary cũ. Revision HF của run lịch sử chưa có trong manifest.
- Cây dùng cosine T1-centered, average linkage, quantile .70 và insertion threshold .75. Retrieval dùng raw cosine và centroid trung bình đều theo quan hệ thành viên, chuẩn hóa về đơn vị. Không split, merge hoặc reparent. Prompt length 8, gamma retrieval .25, K suy luận 5, K train 4, z-score theo candidate với population std và fusion lambda .5.
- AdamW, 15 epochs/task, batch train 16, eval 64, hai lr .005, weight decay .01, linear schedule warmup .1, clip 1.0, candidate encode theo chunk 128. B0 Flat và B2 Semantic Raw cùng flat retrieval gamma 0. DT-C2.1 bỏ root/cluster, dùng flat retrieval gamma 0. So DT-C4.4 với các control đó thay đổi cả hierarchy lẫn retrieval. TA-B2 và TA-B0 gần với đối chứng hiệu ứng prompt cụm hơn.
- Forward chỉ nhận tokens, mask và marker indices; danh sách seen relations lấy từ model. `oracle_route` lịch sử truyền gold qua nhánh riêng và đo một trần khác Oracle Candidate Accuracy. Cây được cập nhật từ support hiện tại. Benchmark B/C xây task order offline bằng `rel_feature.npy`; xác minh nguồn prior và giới hạn thông tin trước confirmation. Relation-name template của M7.5 chỉ mã hóa `task.relations`; M9.3 chỉ dùng metadata của relation đã đến và ghi nguồn.

```mermaid
flowchart TD
    S["Support task hiện tại"] --> A["Frozen BERT, ghép hai entity marker"]
    A --> B["Raw prototypes và T1-centered prototypes"]
    B --> T["Cây semantic và parent cố định"]
    B --> R["Raw cosine leaf"]
    T --> C["Centroid cụm từ các leaf trong raw space"]
    X["Truy vấn chưa có nhãn"] --> A2["Frozen BERT, stationary query"]
    A2 --> R
    A2 --> C
    R --> H["Hybrid score = raw + 0.25 × cluster cosine"]
    C --> H
    H --> K["Top-5 ứng viên"]
    T --> P["Prompt ứng viên = leaf + cluster + root"]
    K --> P
    X --> V["Frozen prompted BERT"]
    P --> V
    S --> N["Prompted NCM prototypes từ support theo từng relation"]
    V --> Q["Candidate cosine với NCM và cosine head"]
    N --> Q
    H --> F["Z-score mỗi kênh, fusion theo candidate"]
    Q --> F
    F --> Y["Argmax theo slot classifier"]
```

## Training và evaluator

`HierarchicalPromptBank` cộng theo thứ tự leaf, cluster, root. Root dùng N(0,.02²) và train ở T1. Cluster mới dùng N(0,.02²), leaf mới N(0,.01²); mỗi prompt train ở task tạo. Frozen old prompts, old classifier weights và BERT không cập nhật. Train chọn positive bằng gold và tối đa ba negatives có điểm retrieval cao từ toàn bộ seen classes, gồm old relations; chỉ encode supporter task hiện tại. Retrieval mining không có gradient. Loss dùng 0.5 × global cosine CE trên biểu diễn positive + 0.5 × candidate CE trên các cặp biểu diễn và head riêng, logit cosine nhân scale 20. Khi chỉ có một candidate, dùng global CE. Prompted NCM dùng mean rồi normalize các support encodings theo effective prompt sau train; historical prototypes giữ nguyên.

`fuse_rerank_scores` dùng **lambda cho retrieval**, nên proposed prompted weight = 1 − lambda. Khi fusion dùng `z(retrieval), z(prompted)`; retrieval-only và prompted-only không normalize, K=1 dùng retrieval. Fused head scatter giá trị vào các slot ứng viên, các slot còn lại là âm vô hạn. Tie của fused và prompted căn theo thứ tự slot classifier. `torch.topk` ở retrieval có thể chọn thứ tự khác nhau khi đồng điểm theo K/backend; M9 dùng đúng candidate set của reference để đếm lỗi, gọi cùng topk cho từng K và dùng tie-break ổn định riêng cho MRR/rank.

| Chỉ số T8 lịch sử | Artifact FewRel A | Diễn giải |
|---|---:|---|
| Final NCM Whole | 58,425% (4.674/8.000) | Micro accuracy của fused NCM. |
| Final NCM AA | 58,425% | Trung bình task ở T8. Trùng Whole ở FewRel do mỗi task 1.000 mẫu. TACRED task mất cân bằng, Whole và AA khác nhau. |
| Final cosine Whole / AA | 55,375% | Nhánh fusion với learned cosine weights. |
| NCM AIA / Forgetting | 69,7119% / 17,7857% | AIA trung bình AA theo stage; repo tính forgetting so với điểm khi task xuất hiện. |
| Candidate R@5 / conditional NCM | 87,90% / 66,4676% | 7.032 candidate hits. Trần candidate bằng R@5. |
| Prompted-only K=5 | 45,62% (làm tròn) | Sweep M7.4, bỏ fusion. Giữ tag sweep vì đường đánh giá chọn K từ K-max. |
| New-on-arrival / T8 Old / New | 72,00% / 58,5286% / 57,70% | New-on-arrival dùng đường tổng hợp M8; phải ghi rõ phạm vi T1 khi tái tổng hợp. |

Từ aggregate artifact, 968/8.000 thiếu gold và 2.358/8.000 gold có mặt nhưng NCM fusion chọn sai. Rerank chiếm 70,90% trong 3.326 lỗi. Đây là bằng chứng lịch sử cho ưu tiên chẩn đoán score. Nó chưa tách được calibration, chất lượng NCM prototype và mức phân biệt của prompt. Cần score pairs và confusion từng mẫu để phân biệt các nguyên nhân.

Train time 215,04 s gồm Phases A–E, với prototype/tree setup và prompted prototypes. Evaluation chuẩn 818,70 s cộng các stage, chưa gồm thời gian oracle và sweep trong trường tổng này. Run báo 22,75 ms/mẫu ở T8, peak allocated ~2,23 GB, checkpoint T8 ~6,56 MB. 4.061.184 bytes là chỉ tiêu lịch sử do trainer cộng prompt, bank prototypes/anchor và hai classifier banks. Còn có T1 raw anchor, vectors cache trong tree và metadata. Khi đánh giá Gate 3 phải đo riêng tensor bytes đầy đủ, metadata và dung lượng serialization; file checkpoint còn có RNG, metrics và config.

## Colab, dữ liệu và provenance

- Notebooks M7/M8 gọi `experiments/run_dynatree_cre.py` theo YAML, Drive mirror và setup script. M7.4 dùng branch nổi và dependency chưa pin. CLI hỗ trợ `--resume-from` thủ công. `save_dynatree_checkpoint` đã lưu model/prompt/prototypes/tree, RNG, matrices và stage records; AdamW/scheduler khởi tạo lại mỗi task, checkpoint theo task đủ cho optimizer trong thiết kế này. Runner legacy chưa có atomic write, checksum sidecar, kiểm tra resume toàn bộ config/code, hay status lifecycle. Luồng M9 opt-in thêm các kiểm tra này ở task boundary. Chưa kiểm chứng resume trong Colab Drive. Matrix/checkpoint outputs phải đi cùng manifest khi xác nhận.
- Artifact lịch sử có Git SHA của run nhưng thiếu GPU model, Python/dependency graph và model snapshot SHA. Root được khởi tạo khi dựng model, trong khi runner legacy gọi seed lần đầu trong `trainer.run()`. Vì vậy cùng seed task stream chưa đảm bảo tái huấn luyện khớp lịch sử. Ưu tiên checkpoint gốc đã xác minh. Với retrain, seed trước khi dựng model, pin backbone và dùng chính run đó làm chuẩn đối chứng mới; báo cáo delta so với artifact cũ. Không sửa default runner.
- FewRel và TACRED có `valid_0.txt` trùng SHA‑256 với `test_0.txt`. Không dùng để tune. Loader chỉ đọc train/test và lấy prefix 5 support theo relation; Task B/C đổi grouping trên cùng tập support gốc. Dùng holdout cố định trong 5 support cho dev. File train nguồn có nhiều dòng hơn 400 mẫu được chọn; các dòng dư nằm ngoài ngân sách. Audit lại nội dung đã gắn entity markers cho thấy **FewRel A có 5 marked inputs trùng giữa 400 support và 8.000 test**, gồm 4 test rows cùng nhãn và 1 khác nhãn. TACRED seed 2021 không có trùng exact theo kiểm tra này. Dashboard historical vẫn dùng fingerprint gốc. Benchmark FewRel gốc chỉ dùng forensic; mọi benchmark M9 mới trên split này bị chặn cho tới khi có quyết định protocol về dữ liệu disjoint. Holdout index 4 có 320 fit và 80 holdout, không overlap theo cùng kiểm tra, SHA bắt đầu `9d4ade6ae0`.
- Docs cũ ghi TACRED 40 do đếm newline và giả định 8 × 5. Dữ liệu có 41 relation names và Colab DT-C4.4 manifest/metrics xác nhận task sizes 5/5/5/5/5/5/6/5, cùng 2.122 test samples. Giữ 41 relation và cấu hình thật.
- M7.0 còn có artifact chạy nhầm FewRel trong thư mục TACRED đã ghi nhận. Chỉ tái dùng khi kiểm tra dataset, task order, shot, config, Git SHA, matrices và số lượng mẫu. Không chạy dữ liệu thật local. Repo AGENTS áp dụng Human Gate 5 cho Colab GPU.
