# M8 Related Work Audit — Transfer Affinity, Gradient Compatibility & Prompt Grouping

**Ngày kiểm toán:** `2026-11-29`  
**Cơ sở kế thừa:** Mở rộng từ [`docs/research/RELATED_WORK.md`](file:///Users/vinhlq2512/code/research-code-lab/docs/research/RELATED_WORK.md) với trọng tâm vào **transfer estimation**, **task grouping**, **gradient interference**, và **continual prompt transfer**. Các trích dẫn đã được xác minh qua metadata arXiv / ACL Anthology / NeurIPS / CVPR.

---

## 1. Năm Nghiên Cứu Nền Tảng Bắt Buộc Trong M8

### 1.1. Taskonomy: Disentangling Task Transfer Learning (Zamir et al., CVPR 2018 · `arXiv:1804.08328`)
- **Cốt lõi:** Đo trực tiếp hiệu quả chuyển giao có hướng giữa 26 tác vụ thị giác (~3,000 cặp) bằng lightweight readout networks thay vì suy đoán bằng trực giác ngữ nghĩa, rồi dựng đồ thị siêu cấu trúc có hướng (*Taskonomy*) và bộ giải tối ưu theo ngân sách giám sát.
- **Bài học cho M8:** (1) Quan hệ chuyển giao mang tính **bất đối xứng (directed)**; (2) Tương đồng trực giác/ngữ nghĩa thường sai lệch so với transfer utility thực đo.
- **Khác biệt căn bản:** Taskonomy giải bài toán **multi-task offline với dữ liệu khổng lồ có sẵn đồng thời** (~hàng triệu khung hình), **không** phải continual learning tuần tự, **không** 5-shot, **không** rehearsal-free và không dùng prompt tuning.

### 1.2. Efficiently Identifying Task Groupings for Multi-Task Learning — TAG (Fifty et al., NeurIPS 2021 · `arXiv:2109.04617`)
- **Cốt lõi:** Thay vì train thử mọi tổ hợp nhóm tác vụ, TAG đồng huấn luyện và đo **Task Affinity** dựa trên mức giảm/tăng loss của tác vụ $j$ sau một bước cập nhật gradient theo tác vụ $i$ (lookahead first-order trên tham số chia sẻ).
- **Bài học cho M8:** Cung cấp nền tảng toán học cho **M8.1 Directional Lookahead** ($D_{i \rightarrow j} = (\mathcal{L}_j(P) - \mathcal{L}_j(P'_i))/(\mathcal{L}_j(P)+\epsilon)$) — tách biệt gradient alignment đối xứng và tác động loss thực tế sau cập nhật tạm thời.
- **Khác biệt căn bản:** TAG giả định toàn bộ các tác vụ cùng hiện diện để co-train đồng thời trong không gian MTL, không đối mặt với bài toán **cluster prompts cũ đã đóng băng hoàn toàn** trong rehearsal-free CRE.

### 1.3. Dynamic Task Vector Grouping for Efficient Multi-Task Prompt Tuning — DTVG (Zhang et al., Findings of ACL 2025 · `2025.findings-acl.1374`)
- **Cốt lõi:** Khảo sát **prompt transfer** từ tập source tasks sang low-resource target tasks. DTVG đo liên hệ bằng **task vectors của soft prompts đã học**, kết hợp *Target Similarity (TS)* và *Knowledge Consistency (KC)* để chọn tập con source prompts tốt nhất và cập nhật động nhóm này trong quá trình fine-tune nhằm chống negative transfer.
- **Bài học cho M8:** Xác nhận trong Prompt Tuning, việc chọn nhầm hoặc gộp toàn bộ source prompts làm suy giảm hiệu năng (negative transfer), và hướng gradient/tính nhất quán tri thức là tín hiệu quan trọng bổ trợ cho similarity thuần túy.
- **Khác biệt căn bản:** DTVG phục vụ bài toán **transfer sang 1 target task xác định** trong setting Multi-Task Prompt Tuning có truy cập đồng thời tập source prompt tasks; M8 xử lý **incremental tree growth qua $T_1..T_8$ dưới ràng buộc rehearsal-free & inference không Task ID** (tại thời điểm chèn quan hệ mới chỉ có 5 mẫu/lớp).

### 1.4. Learning to Compare: Relation Network for Few-Shot Learning (Sung et al., CVPR 2018 · `arXiv:1711.06025`)
- **Cốt lõi:** Thay thế độ đo hình học cố định (Euclidean / Cosine trong Matching/Prototypical Nets) bằng một mạng neural nhỏ học hàm so sánh độ tương thích từ dữ liệu episodic few-shot.
- **Bài học cho M8:** Ủng hộ hướng dùng một bộ xấp xỉ nhẹ có tham số hóa (`TransferAffinityMLP` 129 params) để học ánh xạ từ các đặc trưng cặp $(C, r)$ sang transfer utility thay vì tin hoàn toàn vào một hàm cosine cố định.

### 1.5. Gradient Surgery for Multi-Task Learning — PCGrad (Yu et al., NeurIPS 2020 · `arXiv:2001.06782`)
- **Cốt lõi:** Định nghĩa **gradient conflict** trực tiếp qua tích vô hướng âm ($g_i^\top g_j < 0$) giữa gradient các tác vụ cùng chia sẻ tham số và loại bỏ thành phần xung đột bằng phép chiếu trực giao.
- **Bài học cho M8:** Cung cấp chuẩn đo lường **xung đột gradient** trong chẩn đoán M8.1 (tính tỷ lệ xung đột và đối chiếu các cặp `high semantic similarity / negative gradient alignment`). M8.1 dùng gradient conflict làm **công cụ chẩn đoán** chứ không giả định projection thay thế được direct inheritance probing ở prompt đã freeze.

---

## 2. Nghiên Cứu Liên Quan Bổ Sung (Transferability Estimation & Prompt Continual Learning)

1. **Transferability Estimation (`LEEP` — Nguyen et al., ICML 2020; `LogME` — You et al., ICML 2021):** Dự đoán hiệu quả chuyển giao model/features sang target task mà không fine-tune đầy đủ (dùng phân phối dự đoán hoặc maximum marginal evidence). M8 tiếp thu tư duy **ước lượng nhẹ trước khi commit**, nhưng thiết kế riêng cho **frozen residual cluster prompts ở chế độ 5-shot CRE**.
2. **Prompt-Based & Rehearsal-Free Continual Learning:**
   - **L2P (CVPR 2022) & DualPrompt (ECCV 2022):** Key-value prompt pool phẳng / 2 tầng cố định (G+E), khớp bằng cosine trên query key, không mô hình hóa cấu trúc cây mở rộng hay transfer affinity giữa cụm cũ và lớp mới.
   - **HiDe-Prompt (NeurIPS 2023) & H-Prompts (arXiv:2401.11544):** Phân tách hierarchical prompts hoặc TII/WTP/TAP theo ranh giới task, không thực hiện incremental relation-level clustering dựa trên direct transfer utility.
   - **WAVE-CRE (AAAI 2025) & WAVE++ (Neurocomputing 2026):** Dùng task-specific prompt pools và Gaussian latent feature replay (`GMM`), không tổ chức cấu trúc kế thừa xuyên task theo quan hệ.
   - **CWP (Neurocomputing 2025) & EoE (Findings ACL 2024):** Hướng exemplar-free CRE dựa trên ranh giới task (weighted task prompts hoặc ensemble of experts).
   - **SIRUS (NAACL 2025):** Gom cụm động dựa trên mô tả quan hệ để tạo discriminative loss tách các cặp dễ nhầm; không dùng cây để **kế thừa prompt và phòng ngừa negative transfer của prompt đã đóng băng**.

---

## 3. Ma Trận So Sánh Hệ Thống (Comparison Matrix)

| Method | Problem | Transfer Signal | Directional | Continual | Replay | Prompt-based | Incremental Grouping |
|---|---|---|:---:|:---:|---|:---:|:---:|
| **Taskonomy** (CVPR 2018) | Multi-task visual transfer graph | Measured readout transfer loss | Yes | No | Full joint data | No | No (offline full graph) |
| **TAG** (NeurIPS 2021) | Multi-task grouping | First-order gradient lookahead loss change | Yes | No | Full co-training | No | No (offline grouping) |
| **PCGrad** (NeurIPS 2020) | MTL gradient conflict mitigation | Gradient cosine conflict ($g_i^\top g_j < 0$) | Symmetric (paired) | No | Full co-training | No | No |
| **Relation Network** (CVPR 2018) | Few-shot visual metric learning | Learned neural comparison head | Task-pair | No | Episodic support | No | No |
| **LEEP / LogME** (ICML 2020/2021) | Model selection / TE | Empirical log-likelihood / marginal evidence | Yes ($S \rightarrow T$) | No | Target data | No | No |
| **DTVG** (Findings ACL 2025) | Multi-task prompt tuning | Prompt task-vector TS + Knowledge Consistency | Yes ($S \rightarrow T$) | No (static source pool) | Source prompt tasks | **Yes** | Dynamic per iter (offline) |
| **L2P / DualPrompt** (2022) | Continual image classification | Query-key cosine similarity | No | **Yes** | No (`M=0`) | **Yes** | No (fixed pool / G+E) |
| **WAVE-CRE / WAVE++** (2025/2026) | Continual RE (task-based) | Task predictor / Mahalanobis cascade | No | **Yes** | Latent GMM replay | **Yes** | No (task-level pools) |
| **SIRUS** (NAACL 2025) | Few-shot CRE | Description semantic clustering (for loss) | No | **Yes** | Per CRE setting | No / Optional | Yes (loss clusters only) |
| **DT-C4.4** (`ACTIVE_REFERENCE`) | Rehearsal-free CIL-CRE | $T_1$-centered cosine semantic tree + Hybrid rerank | No | **Yes** | **No (`M=0`)** | **Yes** | **Yes** (semantic insert/create) |
| **TA-DynaTree-CRE (`M8`, Đề xuất)** | Rehearsal-free CIL-CRE | Direct inheritance probe utility + 6-feat 129p MLP | **Yes ($C \rightarrow r$)** | **Yes** | **No (`M=0`)** | **Yes** | **Yes** (transfer-aware insert/create) |

---

## 4. Candidate Research Gap

> **Candidate Research Gap:** *Incremental relation-level transfer-aware prompt organization under strict rehearsal-free continual learning constraints.*

Cụ thể, khoảng trống nằm ở giao điểm của hai dòng nghiên cứu:
1. Các phương pháp **transfer-aware task grouping / prompt transfer** (Taskonomy, TAG, DTVG) đo được hướng chuyển giao và tránh negative transfer, nhưng giả định truy cập đồng thời toàn bộ tập tác vụ (multi-task / transfer offline).
2. Các phương pháp **rehearsal-free continual prompt learning** (L2P, DualPrompt, WAVE-CRE, `DT-C4.4`) tuân thủ học tăng tiến không replay, nhưng tổ chức và chia sẻ prompt dựa vào **ranh giới Task ID** hoặc **tương đồng cosine ngữ nghĩa đối xứng**, chưa đo hay dự đoán trực tiếp lợi ích/tác hại chuyển giao từ frozen cluster prompts sang quan hệ mới tại thời điểm mở rộng cây.

*(Chưa tuyên bố "first method" hay "SOTA" ở M8.0; các phát biểu đóng góp phụ thuộc hoàn toàn vào kết quả thực nghiệm M8.1–M8.6.)*
