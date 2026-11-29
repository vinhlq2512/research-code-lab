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

## 4. Kết Quả Các Pha Tiếp Theo (`Chờ Thực Thi`)
- **M8.3 (`TA-B0`, `TA-B1`, `TA-B2`, `TA-V1` — Full 8-task FewRel & Gate A):** `NOT_RUN`
- **M8.4 (`TA-V2`, `TA-V3`, `TA-V4` — Linear vs MLP Predictors):** `NOT_RUN`
- **M8.5 (`TA-V5`, `TA-V6`, `TA-V7`, `TA-V8` — Partial Probing & Stability):** `NOT_RUN`
- **M8.6 (Confirmatory Multi-Seed):** `NOT_RUN`
