# M8 Empirical Results Analysis (`TA-DynaTree-CRE`)

**Cập nhật:** `2026-11-29`  
**Nguồn dữ liệu thật (Colab GPU CUDA, `seed=2021`):**
- [`runs/m8_1_gradient_colab_results/`](../../../runs/m8_1_gradient_colab_results) (giải nén từ `m8_1_gradient_colab_results.zip`, 3/3 runs hoàn tất)
- [`runs/m8_2_probe_smoke_colab_results/`](../../../runs/m8_2_probe_smoke_colab_results) (giải nén từ `m8_2_probe_smoke_colab_results.zip`, 2/2 runs hoàn tất)

---

## 1. Bảng Mốc Đối Chiếu M7 (`ACTIVE_REFERENCE` / Controls, Seed 2021 Dev)

| Method | Dataset | Status | NCM Whole | NCM AA | NCM F | Cosine Whole |
|---|---|---|---:|---:|---:|---:|
| `DT-C0 Raw` | FewRel Std | `ACTIVE_BASELINE` | **60.08%** | 60.08% | **11.80%** | 60.08% |
| `DT-C0 Centered` | FewRel Std | `ACTIVE_BASELINE` | 58.61% | 58.61% | 12.44% | 58.61% |
| `DT-C2.1 Flat Rerank` | FewRel Std | `ACTIVE_CONTROL` | 56.81% | 56.81% | 20.24% | 54.51% |
| `DT-C4.4 Tree Rerank` | FewRel Std | `ACTIVE_REFERENCE` | 58.43% | 58.42% | 17.79% | 55.38% |
| `DT-C0 Raw` | TACRED (41) | `ACTIVE_BASELINE` | 41.75% | **43.27%** | **13.55%** | 41.75% |
| `DT-C0 Centered` | TACRED (41) | `ACTIVE_BASELINE` | 41.85% | **43.27%** | 16.22% | 41.85% |
| `DT-C2.1 Flat Rerank` | TACRED (41) | `ACTIVE_CONTROL` | **42.74%** | 41.23% | 25.88% | 41.80% |
| `DT-C4.4 Tree Rerank` | TACRED (41) | `ACTIVE_REFERENCE` | 42.55% | 41.51% | 22.03% | 41.89% |

---

## 2. M8.1 — Kết Quả Gradient Alignment (`TA-G1`) & Directional Lookahead (`TA-G2`) (FewRel T1, Seed 2021)

| Biến thể (`P^probe` & Step) | Valid Grads | Grad Norm (min–max) | `raw` vs `grad` ($r$ / $\rho$) | `centered` vs `grad` ($r$ / $\rho$) | `grad` vs $D_{i\rightarrow j}$ ($r$ / $\rho$) | Conflict Ratio ($A_{ij} < 0$) | Mean / Max $\|D_{ij}-D_{ji}\|$ | Runtime |
|---|---|---|---|---|---|---:|---:|---:|
| `init_snapshot` + `raw` | **10/10** | 0.0714–0.3827 | +0.200 / +0.152 | -0.146 / -0.127 | +0.400 / +0.358 | **42.22%** (19/45) | 0.0138 / 0.0646 | 4.695s |
| `warmup_snapshot` + `raw` | **10/10** | 0.0128–0.3052 | -0.340 / -0.255 | -0.380 / -0.211 | +0.094 / +0.248 | **53.33%** (24/45) | 0.0019 / 0.0199 | 3.964s |
| `warmup_snapshot` + `norm` | **10/10** | 0.0128–0.3052 | -0.340 / -0.255 | -0.380 / -0.211 | +0.163 / +0.257 | **53.33%** (24/45) | 0.0196 / 0.0741 | 3.957s |

**Các cặp bất đồng & bất đối xứng tiêu biểu quan sát trực tiếp:**
- **High-Semantic / Negative-Gradient ngay trong cụm của `DT-C4.4`:**
  - `cluster_003`: `(34: sibling vs 79: child)` có tương đồng ngữ nghĩa cao nhất (`raw = 0.853, centered = 0.474`), nhưng ở `warmup_snapshot` lại xung đột gradient mạnh nhất (`gradient_cosine = -0.471`).
  - `cluster_002`: `(28: manufacturer vs 46: operating system)` (`raw = 0.737, centered = 0.149`) có `grad = -0.172` (`init`), và bất đối xứng lookahead lớn nhất ở `warmup_norm` (`28 -> 46` gây `-0.0737`, chiều ngược lại `+0.0004`).
  - `cluster_001`: `(22: military branch vs 67: competition class)` (`raw = 0.629, centered = 0.068`, `grad = -0.523` ở `init`).
- **Low-Semantic / Positive-Gradient:** `(34: sibling vs 62: applies to jurisdiction)` (`centered = -0.312, grad = +0.198` ở `warmup`) và `(62: applies to jurisdiction vs 79: child)` (`centered = -0.266, grad = +0.619` ở `init`).
- *(Lưu ý thống kê: $n=45$ cặp / $90$ cặp có hướng không độc lập thống kê; kết quả dùng làm chẩn đoán cấu trúc trên T1 seed 2021).*

---

## 3. M8.2 — Direct Cluster Prompt Transfer Probe Smoke (`FewRel T1 -> T2`, Seed 2021)

Điều kiện thực nghiệm: Train T1 chuẩn `DT-C4.4` (`NCM Acc = 87.20%`, 4 clusters `{cluster_000: 4, cluster_001: 2, cluster_002: 2, cluster_003: 2}`, threshold `-0.0655`); probe toàn bộ `4 clusters × 10 T2 relations = 40 pairs × 3 folds (3-support / 2-query)`, `3` adaptation steps (+ `0-step` & `Condition C` singleton control).

### 3.1. Tổng hợp `shared_probe` vs `candidate_ncm`

| Protocol | T2 Probe Wall Time | BERT Forwards | Mean `fold_std` ($T_{\text{abs}}$) | Positive Pairs (`>0`) | Mean `T_abs` (min / max) | `raw` vs `T_abs` ($r$/$\rho$) | `centered` vs `T_abs` ($r$/$\rho$) | Agree Semantic (Cen / Raw) | Best Tr > 0 | Beats Cond C (Singleton) |
|---|---:|---:|---:|---:|---|---:|---:|---|---|---|
| **`shared_probe`** | **47.02s** *(31.26s eval)* | **7,740** | **0.0820** | **52.5%** | **+0.0170** (`-0.2486 / +0.2874`) | -0.025 / +0.067 | -0.050 / -0.027 | **3/10** / 3/10 | **8/10** | **7/10** |
| **`candidate_ncm`** | 48.76s *(32.43s eval)* | 8,280 | 0.1691 | 37.5% | -0.0470 (`-0.4311 / +0.3930`) | -0.010 / -0.078 | +0.084 / -0.044 | 5/10 / 4/10 | 8/10 | 6/10 |

### 3.2. Chi tiết từng quan hệ T2 dưới giao thức chính `shared_probe`

| Target Relation (T2) | Semantic Nearest (`Centered`) | Best Transfer Cluster | `T_abs` (3-step, mean ± fold_std) | `0-step` $T_{\text{abs}}$ | `vs Condition C` (Singleton) | Query Acc (`Base -> Inherit`) |
|---|---|---|---:|---:|---:|---:|
| `2: mountain range` | `cluster_000` (0.113) | `cluster_000` | **-0.0008** ± 0.0051 | +0.0119 | +0.0048 | 100.0% → 100.0% |
| `3: religion` | `cluster_001` (0.151) | `cluster_002` | **+0.1682** ± 0.1362 | +0.2147 | +0.2434 | 100.0% → 100.0% |
| `4: participating team` | `cluster_000` (0.272) | `cluster_003` | **+0.0057** ± 0.0088 | -0.0212 | +0.0214 | 100.0% → 100.0% |
| `13: has part` | `cluster_000` (0.199) | `cluster_003` | **+0.2874** ± 0.0342 | +0.0092 | +0.0334 | 0.0% → 0.0% |
| `24: nominated for` | `cluster_001` (0.158) | `cluster_003` | **+0.0397** ± 0.0161 | +0.0997 | -0.0240 | 100.0% → 100.0% |
| `29: instance of` | `cluster_002` (0.346) | `cluster_002` | **-0.0097** ± 0.2252 | -0.1561 | -0.0936 | 100.0% → 66.7% |
| `42: operator` | `cluster_002` (0.407) | `cluster_002` | **+0.1392** ± 0.1269 | +0.0737 | -0.0070 | 100.0% → 100.0% |
| `56: screenwriter` | `cluster_003` (0.184) | `cluster_002` | **+0.1725** ± 0.0337 | +0.0910 | +0.1391 | 100.0% → 100.0% |
| `61: language of work or name` | `cluster_002` (0.222) | `cluster_003` | **+0.1258** ± 0.0265 | -0.0171 | +0.0486 | 83.3% → 100.0% |
| `80: main subject` | `cluster_002` (0.179) | `cluster_003` | **+0.2529** ± 0.1401 | +0.2115 | +0.1316 | 50.0% → 50.0% |

### 3.3. Kết luận trung thực từ M8.1 & M8.2 (Chốt hướng đi cho M8.3)
1. **Xác nhận động cơ M8 trên dữ liệu thật (`H1`, `H4` bước đầu được ủng hộ):** Tương quan giữa `raw/centered cosine` và direct prompt transfer utility gần bằng `0` ($\rho \in [-0.078, +0.067]$), và `shared_probe` chỉ trùng với cây ngữ nghĩa ở **`3/10`** quan hệ của T2.
2. **Bằng chứng về kế thừa & chống negative transfer:** Với `shared_probe`, **`8/10`** quan hệ T2 đạt `T_abs > 0` tại cụm tối ưu và **`7/10`** vượt cả singleton capacity control (`Condition C`). Ngược lại, một số quan hệ (như `29: instance of`, `2: mountain range`) bị negative transfer ở mọi cụm có sẵn $\Rightarrow$ cần chính sách từ chối kế thừa ($\delta_{\text{abs}}$) để tách cụm mới.
3. **Chốt `shared_probe` làm giao thức chuẩn cho M8.3:** `shared_probe` có độ lệch chuẩn qua fold nhỏ hơn **2.06×** so với `candidate_ncm` (`0.0820` vs `0.1691`) và tín hiệu cân bằng hơn (`mean +0.0170` vs `-0.0470`) vì không làm lệch prototype mục tiêu bằng 3 mẫu support ít ỏi.
4. **Hồ sơ Compute & Lý do cho M8.4–M8.5:** Probe cho 4 clusters × 10 rels mất **`47s`** (`7,740` forwards). Suy ra toàn bộ 7 bước chuyển tiếp T2..T8 khi cây mở rộng lên ~15–25 clusters vẫn chạy được trong ~15–25 phút cho `TA-V1` ở M8.3, đồng thời xác nhận chi phí probing là **đủ lớn để việc giảm probe bằng `TransferAffinityMLP` ở M8.4–M8.5 có giá trị thực tiễn** (nếu `TA-V1` vượt qua Gate A).

---

## 4. M8.3 (Group B & Gate A Viability) — Full 8-Task FewRel Control Comparison (Seed 2021)

**Nguồn dữ liệu:** [`runs/m8_3_group_b_colab_results/`](../../../runs/m8_3_group_b_colab_results) (`5/5` runs hoàn tất trên Colab CUDA, `dfp=105e7ede38`, `tofp=ab4bc736aa`).

### 4.1. Bảng So Sánh Chính (Thí Nghiệm Kiểm Soát Thuần Nhất `gamma=0.0` vs Cấu Hình Tự Nhiên `gamma=0.25`)

| Run / Variant | Retrieval / Routing | Clusters (`T8`, Sing%) | NCM Whole / AA | NCM AIA | NCM F | `New` (`T2..8` mean) | `T8` Old / New | `K=3` `prompted_only` | `K=5` `prompted_only` | `K=10` `prompted_only` | Train Time | Mem |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TA-B0` Flat `Root+Leaf`** | `raw_cosine`, `gamma=0.0` | 4 *(no cluster prompt)* | 57.66% | 69.62% | 19.04% | 72.40% | 57.83% / 56.50% | **49.83%** | **45.41%** | **42.59%** | 203.2s | **3.96 MB** |
| **`TA-B1` Random Tree** | `raw_cosine`, `gamma=0.0` | 19 (`26.3%`) | 57.84% | **70.09%** | 19.04% | **72.50%** | 57.86% / **57.70%** | 49.44% | 44.26% | 40.24% | 209.3s | 4.43 MB |
| **`TA-B2` Semantic Matched** | `raw_cosine`, `gamma=0.0` | 4 (`0.0%`) | 57.79% | 69.18% | **17.31%** | 70.89% | **58.14%** / 55.30% | 49.00% | 44.65% | 40.99% | 208.6s | 4.06 MB |
| **`TA-V1` Direct Transfer Matched** | `raw_cosine`, `gamma=0.0` | 9 (`11.1%`) | **57.96%** | 69.58% | 17.87% | 71.56% | 58.13% / 56.80% | 49.00% | 44.30% | 38.79% | **676.1s** *(probe 406.6s)* | 4.18 MB |
| *`DT-C2.1` Flat Leaf-Only (M7.4)* | `raw_cosine`, `gamma=0.0` | 4 *(leaf only)* | 56.81% | 68.64% | 20.24% | **72.54%** | 56.53% / **58.80%** | 44.12% | 38.00% | 32.39% | 201.5s | 3.94 MB |
| **`TA-V1` Direct Transfer Hybrid** | `hybrid_tree`, `gamma=0.25` | 11 (`18.2%`) | 56.79% | 68.66% | 19.37% | 71.64% | 56.73% / 57.20% | 46.35% | 40.42% | 33.96% | **693.9s** *(probe 426.0s)* | 4.23 MB |
| **`DT-C4.4` Semantic Hybrid (`ACTIVE_REFERENCE`)** | `hybrid_tree`, `gamma=0.25` | **4 (`0.0%`)** | **58.43%** | **69.71%** | 17.79% | 72.00% | **58.53%** / 57.70% | **50.46%** | **45.62%** | 41.55% | **215.0s** | 4.06 MB |

*(Lưu ý: Trên các runs M8.3/M7.4 sử dụng `candidate_rerank`, trường `Cosine Whole` lần lượt đạt `55.26%` [`TA-B0`], `55.12%` [`TA-B1`], `55.70%` [`TA-B2`], `55.27%` [`TA-V1 Matched`], `54.94%` [`TA-V1 Hybrid`], `55.38%` [`DT-C4.4`]; các thông số `R@5` đạt `87.99%` cho tất cả biến thể `gamma=0.0` và `87.61%` / `87.90%` cho `TA-V1 Hybrid` / `DT-C4.4`).*

### 4.2. Chỉ Số Chuyển Giao Theo Tiến Trình T2..T8 (`TA-V1`)
- **`TA-V1 Matched`:** Reuse cụm cũ trung bình **`92.9%`** (T2: 80%, T3: 100%, T4: 70%, T5..T8: 100%), độ trùng khớp với cụm ngữ nghĩa (`centered_cosine`) chỉ đạt **`24.3%`**, tổng thời gian probe = **`406.6s`** (`76,110` BERT prompted forwards phụ thêm).
- **`TA-V1 Hybrid`:** Reuse **`90.0%`**, semantic agreement **`22.9%`**, probe time = **`426.0s`** (`79,980` BERT forwards).

### 4.3. Phán Quyết Gate A (`M8.3` Viability) & Nguyên Nhân Khoa Học (`Case E`)
- **Kết quả Gate A:** **`NOT_PASSED` (Kích hoạt Chính Sách `Case E` — Part 10.6 & Part 27).**
- **Bằng chứng bác bỏ trực tiếp:**
  1. Dưới điều kiện kiểm soát thuần nhất (`gamma=0.0`), `TA-V1 Matched` (`57.96%` NCM Whole) chỉ nhỉnh hơn `TA-B2 Semantic` (`57.79%`) và `TA-B1 Random` (`57.84%`) **`+0.12% – +0.17%`** (nằm trong nhiễu 1 seed), trong khi **thua `TA-B1 Random` về AIA (`69.58% < 70.09%`) và New-relation learning (`71.56% < 72.50%`)**, **thua `TA-B2` về Forgetting (`17.87% > 17.31%`)**, và **thua `TA-B0 Flat Root+Leaf` ở toàn bộ mốc `prompted_only` (`49.00%/44.30%/38.79%` vs `49.83%/45.41%/42.59%`)**, đồng thời tiêu tốn thời gian train gấp **3.2×** (`676.1s` vs `208.6s`).
  2. Dưới cấu hình tự nhiên (`gamma=0.25`), **`DT-C4.4` (`58.43%`) đánh bại hoàn toàn `TA-V1 Hybrid` (`56.79%`) trên mọi chỉ số (`+1.64%` NCM Whole, `+1.05%` AIA, `-1.58%` Forgetting, `+4.11%` `K=3 prompted_only`, nhanh hơn 3.2×)**.
- **Ba cơ chế giải thích nguyên nhân (Diagnostic Insights):**
  1. **`P_root` mới là thành phần gánh phần lớn đóng góp biểu diễn, còn `cluster_prompt` gần như trung hòa dưới 15 epochs Candidate-Aware:** So `TA-B0` (`Root + Leaf`, `K=3 prompted_only = 49.83%`) với `DT-C2.1` (`Leaf-only`, `44.12%`) cho thấy **`P_root` tạo ra `+5.71%`** ở `prompted_only`. Khi đã có `P_root` và `15` epochs học $\Delta P_r$ theo Candidate-Aware CE, cách phân cụm (`Random`, `Semantic`, hay `Direct Transfer`) chỉ tạo sai khác `~0.3%` dưới `gamma=0.0`.
  2. **Lệch mục tiêu giữa Local Probe (`M8.2`) và Global CRE (`Phase E/F`):** Lợi ích ngắn hạn ở 3 bước thích nghi trên 3 mẫu support (cùng `fold_std ~ 0.08–0.11`) không chuyển hóa thành cải thiện hiệu năng phân loại 80 lớp sau 15 epochs tối ưu $\Delta P_r$.
  3. **Mất tính thuần nhất của `cluster.prototype` làm gãy Hybrid Routing:** `TA-V1` gom các quan hệ không cùng ngữ nghĩa vào chung một cụm (`sem_agree = 23%–24%`), làm vector trung bình `cluster.prototype` bị pha loãng và mất ý nghĩa đại diện ngữ nghĩa. Do đó, khi bật `hybrid_cluster_gamma = 0.25`, `TA-V1 Hybrid` bị nhiễu routing (`-1.17%` so với `TA-V1 Matched`, `-1.64%` so với `DT-C4.4`), trái ngược với `DT-C4.4` nơi cụm ngữ nghĩa thuần khiết giúp tăng `+0.64%` (`57.79% -> 58.43%`).

---

## 5. Kết Quả Các Pha Tiếp Theo (`STOPPED_BY_GATE_A`)
Theo đúng **Gate A (Part 10.6)** và **Case E (Part 27)**, **dừng triển khai `M8.4 (MLP)` và `M8.5 (Partial Probing)`**; giữ **`DT-C4.4` làm candidate main method (`ACTIVE_REFERENCE`)** và chuyển sang xác nhận đa seed (`M7.6` / Confirmatory Evaluation).
