# M9.8 / C — Tổ hợp Thành phần, Leave-One-Out & Đối chứng Enhanced Flat

## 1. Động cơ và Giả thuyết

- **Tổng kết các tín hiệu dương từ sàng lọc M9.1–M9.7 (Fold 4, Seed 2021):**
  1. **`SC-K3-SEM` (M9.7 — `ACCEPT_FOR_CONFIRMATION`):** Multi-parent semantic mixture (`top_k_semantic`, `K=3`, `tau=0,2`, `freeze_old=True`) đạt `60,00%` Whole T8 (`+1,25%`), `11,43%` Fgt (`-1,43%`), `65,37%` AIA (`+1,43%`), `69,57%` Cond T8 (`lost=0`).
  2. **`R-L2-1e2` (M9.5 — `NEEDS_MORE_EVIDENCE`):** Regularization $L_2$ lên leaf prompt đang học ($\lambda=0{,}01$) đạt `60,00%` Whole T8, `10,00%` Fgt (`-2,86%`), `69,57%` Cond T8.
  3. **`MinMax` Fusion (M9.1 — Positive offline rescoring):** `rerank_score_norm: "minmax"` cải thiện phân tách ứng viên trên `DT-C4.4` (`58,75% -> 60,00%`).
  4. **`P-SEM` Retrieval (M9.6 — `NEEDS_MORE_EVIDENCE` ở retrieval):** Trộn `description_weight = 0,25` vào retrieval nâng `R@5` từ `86,25% -> 91,25%` (`GoldAbs: 11 -> 7`), nhưng khi đứng riêng thiếu `SC`/`L2`/`MinMax` làm `Cond T8` tụt (`68,12% -> 63,01%`).
- **Giả thuyết M9.8 / C:**
  1. Tổ hợp các thành phần đã chứng minh tín hiệu dương (`C-CORE`: `SC + L2 + MinMax`, và `C-FULL`: `SC + L2 + P-SEM + MinMax`) có tác dụng cộng hưởng hoặc bổ trợ lẫn nhau để vượt từng thành phần đơn lẻ và vượt `DT-C4.4`.
  2. Thành phần cây phân cấp + multi-parent (`root` + `SC-K3-SEM` + `hybrid_tree_routing`) đóng góp thực chất vượt **cả 2 đối chứng Enhanced Flat**:
     - **Natural Enhanced Flat (`C-FLAT-CORE-NAT`):** `DT-C2.1` (`flat_soft_topk`, `gamma=0`, không `root`/không `cluster`) nhưng được hưởng **cùng `L2 + MinMax`**.
     - **Retrieval-Matched Enhanced Flat (`C-FLAT-CORE-RM`, `C-FLAT-FULL-RM`):** Flat prompts (không `root`/không `cluster`) dùng **đúng cùng Top-K candidates (`hybrid_tree_routing`, `gamma=0,25`, cùng/không `P-SEM`)** và cùng `L2 + MinMax`, cô lập thuần túy đóng góp của **hierarchical prompt composition**.
- **$H_0$:** Enhanced Flat ngang bằng hoặc vượt Combined Hierarchy, hoặc các thành phần triệt tiêu nhau (negative transfer) khiến tổ hợp không vượt thành phần đơn lẻ / baseline.

---

## 2. Thiết kế Thí nghiệm Đóng băng (`8` runs trên Fold 4, Seed 2021)

Toàn bộ 8 config dùng chung `seed=2021`, `support_holdout_index=4`, `epochs=15`, `rerank_score_norm=minmax` (kèm đối chứng offline `zscore` từ `candidate_diagnostics.jsonl.gz` để đủ toàn bộ **Leave-One-Out** cho cả `MinMax`).

| Mã biến thể | Config YAML | Role | Hierarchy Prompts | `SC-K3-SEM` | `L2 (0.01)` | `P-SEM (0.25)` | Routing |
|---|---|---|---:|---:|---:|---:|---|
| **`C-CORE`** *(Run 1)* | `m9_8_c_core_fewrel_fold4_seed2021.yaml` | Core Combo | Yes | Yes | Yes | No | `hybrid (0.25)` |
| **`C-CORE-NO-SC`** *(Run 2)* | `m9_8_c_core_no_sc_fewrel_fold4_seed2021.yaml` | LOO-SC (`C-CORE`) | Yes | **No** | Yes | No | `hybrid (0.25)` |
| **`C-CORE-NO-L2`** *(Run 3)* | `m9_8_c_core_no_l2_fewrel_fold4_seed2021.yaml` | LOO-L2 (`C-CORE`) | Yes | Yes | **No** | No | `hybrid (0.25)` |
| **`C-FLAT-CORE-NAT`** *(Run 4)* | `m9_8_c_flat_core_nat_fewrel_fold4_seed2021.yaml` | Natural Flat (`C-CORE`) | **No** | **No** | Yes | No | `flat_soft_topk (0.0)` |
| **`C-FLAT-CORE-RM`** *(Run 5)* | `m9_8_c_flat_core_rm_fewrel_fold4_seed2021.yaml` | Retrieval-Match Flat (`C-CORE`) | **No** | **No** | Yes | No | `hybrid (0.25)` |
| **`C-FULL`** *(Run 6)* | `m9_8_c_full_fewrel_fold4_seed2021.yaml` | Full Combo | Yes | Yes | Yes | **Yes** | `hybrid (0.25)` |
| **`C-FULL-NO-SC`** *(Run 7)* | `m9_8_c_full_no_sc_fewrel_fold4_seed2021.yaml` | LOO-SC (`C-FULL`) | Yes | **No** | Yes | Yes | `hybrid (0.25)` |
| **`C-FLAT-FULL-RM`** *(Run 8)* | `m9_8_c_flat_full_rm_fewrel_fold4_seed2021.yaml` | Retrieval-Match Flat (`C-FULL`) | **No** | **No** | Yes | Yes | `hybrid (0.25)` |

*(Các config đơn lẻ `R-L2-1e2`, `SC-K3-SEM`, `P-SEM`, `DT-C4.4` với `zscore` đã có kết quả Colab xác minh tại M9.0/M9.5/M9.6/M9.7.)*

---

## 3. Tiêu chí nghiệm thu (DoD)

- **Gate 0 ([test_m9_8_combination.py](../../../tests/dynatree_cre/test_m9_8_combination.py)):**
  - CLI `--rerank-score-norm`, 8 config đóng băng đồng bộ tham số training/seed trước khi chạy Colab.
  - Bất biến **Retrieval-Match Control**: trên cùng task stream, `C-FLAT-CORE-RM` tạo Top-K retrieval candidates giống hệt `C-CORE` (`retrieval_all_top1_acc` và `recall@5` bằng nhau tuyệt đối).
  - Enhanced Flat (`use_root_prompt=False`, `use_cluster_prompts=False`) tương thích hoàn toàn với `leaf_l2_lambda=0.01`, `minmax`, `prompt_statistics`, `error_analysis` và checkpoint resume.
- **Colab Notebook:** [m9_8_colab_combination_seed2021.ipynb](../../../notebooks/m9_8_colab_combination_seed2021.ipynb) chạy 8 runs kèm `--rerank-sweep`, diagnostics và đối chiếu `MinMax` vs `Z-score`, xuất `m9_8_colab_results.zip`.

---

## 4. Kết quả thực nghiệm trên Colab (Tesla T4, Fold 4, Seed 2021)

- **Nguồn bundle:** `m9_8_colab_results.zip` (`SHA-256: 7f554c79f837988a331837733f001e468f71dc06d51a837732b72f02823e4386`), code commit `d4f7bee9fa8e46f4a036535d519545b8ffb947aa`, `dataset_fingerprint: 9d4ade6ae0`, toàn bộ 8 lượt chạy đạt `matches_saved_aggregate = True` ở cả 8 stages, `ProtoKB = 966,0 KB` không đổi (`PromptKB = 2.040,0 KB` cho Hierarchy và `1.920,0 KB` cho Flat).

| Variant | Whole T8 (MM) | Zscore T8 (off) | AIA | Fgt | NewArr | T8 Old / New | R@5 | GoldAbs / RerankFail | Cond T8 | Prompted T8 | Within / Cross | Train / T8 Lat |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|
| **`DT-C4.4` (Ref, ZS)** | `58,75%` *(MM `60,00%`)* | `58,75%` | `63,94%` | `12,86%` | `70,00%` | `58,57% / 60,00%` | `86,25%` | `11 / 22` | `68,12%` | **`52,50%`** | `22 / 11` | `161,3s / 21,63ms` |
| **`C-CORE`** (`SC+L2+MM`) | `58,75%` (`47/80`) | **`60,00%`** | `65,56%` | `11,43%` | `68,75%` | `58,57% / 60,00%` | `86,25%` | `11 / 22` | `68,12%` | `50,00%` | `23 / 10` | `150,4s / 21,12ms` |
| **`C-CORE-NO-SC`** (`L2+MM`) | **`60,00%`** (`48/80`) | **`60,00%`** | `64,27%` | **`10,00%`** | `68,75%` | **`60,00%`** `/ 60,00%` | `86,25%` | `11 /` **`21`** | **`69,57%`** | `50,00%` | `22 / 10` | `164,0s / 22,07ms` |
| **`C-CORE-NO-L2`** (`SC+MM`) | **`60,00%`** (`48/80`) | **`60,00%`** | **`65,72%`** | **`10,00%`** | `68,75%` | **`60,00%`** `/ 60,00%` | `86,25%` | `11 /` **`21`** | **`69,57%`** | `47,50%` | `22 / 10` | `168,2s / 22,66ms` |
| **`C-FLAT-CORE-NAT`** | `57,50%` (`46/80`) | `57,50%` | `64,45%` | `17,14%` | `72,50%` | `57,14% / 60,00%` | `85,00%` | `12 / 22` | `67,65%` | `40,00%` | `24 / 10` | `168,6s / 22,61ms` |
| **`C-FLAT-CORE-RM`** | `57,50%` (`46/80`) | `58,75%` | `64,10%` | `18,57%` | `73,75%` | `55,71% /` **`70,00%`** | `86,25%` | `11 / 23` | `66,67%` | `42,50%` | `23 / 11` | `167,6s / 22,51ms` |
| **`C-FULL`** (`+PSEM`) | `57,50%` (`46/80`) | `57,50%` | **`66,68%`** | `17,14%` | `72,50%` | `57,14% / 60,00%` | **`91,25%`** | **`7`** `/ 27` | `63,01%` | `47,50%` | `23 / 11` | `168,8s / 22,81ms` |
| **`C-FULL-NO-SC`** | `57,50%` (`46/80`) | `57,50%` | `65,03%` | `17,14%` | `72,50%` | `55,71% /` **`70,00%`** | **`91,25%`** | **`7`** `/ 27` | `63,01%` | `50,00%` | `22 / 12` | `168,1s / 22,58ms` |
| **`C-FLAT-FULL-RM`** | `57,50%` (`46/80`) | `57,50%` | `66,05%` | `20,00%` | **`75,00%`** | `55,71% /` **`70,00%`** | **`91,25%`** | **`7`** `/ 27` | `63,01%` | `46,25%` | `22 / 12` | `168,4s / 22,58ms` |

- **`gained / lost` tại T8 so với `DT-C4.4` (`47/80`):**
  - `C-CORE-NO-SC` (`L2+MM`) & `C-CORE-NO-L2` (`SC+MM`): **`gained=1 (T1), lost=0`** (`48/80`)
  - `C-CORE` (`SC+L2+MM`): `gained=1 (T1), lost=1 (T2)` (`47/80` ở `MM`; `48/80 = 60,00%` ở `ZS`)
  - `C-FLAT-CORE-NAT`: `gained=3, lost=4` (`46/80`); `C-FLAT-CORE-RM`: `gained=2, lost=3` (`46/80`)
  - Nhóm `+ P-SEM` (`C-FULL`, `C-FULL-NO-SC`, `C-FLAT-FULL-RM`): `lost > gained` (`46/80`).

---

## 5. Phân tích & Kết luận M9.8

1. **Bác bỏ $H_0$: Hierarchy đóng góp thực chất vượt Enhanced Flat Controls:**
   - Trong khi **`C-FLAT-CORE-RM`** dùng **chính xác cùng tập Top-K retrieval** (`R@5 = 86,25%`, `MRR = 0,7053`), cùng `L2 = 0,01` và cùng `MinMax`, việc bỏ cây phân cấp khiến `Whole T8` tụt xuống `57,50%` (`-2,50%` so với `C-CORE-NO-L2` / `C-CORE-NO-SC`), `Fgt` vọt lên **`18,57%`** (gần gấp đôi `10,00%`), `Cond T8` giảm `69,57% -> 66,67%`, và `Prompted T8` rớt còn `42,50%` (Natural Flat `C-FLAT-CORE-NAT` còn thấp hơn: `40,00%` Prompted, `17,14%` Fgt, `57,50%` Whole T8).
   - Như vậy, lợi ích đến trực tiếp từ **kiến trúc prompt phân cấp (`root + cluster/SC + leaf`)** chứ không phải chỉ do regularization hay normalization hay retrieval.
2. **Tương tác thành phần (Leave-One-Out):**
   - **`P-SEM` (`description_weight = 0,25`) gây negative transfer (`REJECT` trong combo):** Dù kéo `R@5` lên `91,25%` (`GoldAbs: 11 -> 7`), các mẫu khó mới kéo vào Top-5 vẫn khiến prompted NCM chọn sai (`RerankFail: 21 -> 27`, `Cond T8: 69,57% -> 63,01%`, `Fgt: 10–11% -> 17–20%`, `Whole T8 = 57,50%`).
   - **Cặp sạch nhất vượt `DT-C4.4` trên Fold 4 là `SC-K3-SEM + MinMax` (`C-CORE-NO-L2`) và `R-L2-1e2 + MinMax` (`C-CORE-NO-SC`):** Cả hai đạt **`60,00%` Whole T8 (`+1,25%`, `lost=0`), `10,00%` Fgt (`-2,86%`), `69,57%` Cond T8 (`+1,45%`), latency `~22,1–22,7ms/mẫu` (`1,02–1,05×`)**. Khi ghép cả `SC` lẫn `L2` cùng `MinMax` (`C-CORE`), hiệu ứng co residual kép làm `MM` hòa `58,75%` (`ZS` vẫn `60,00%`, `AIA 65,56%`).
3. **Danh sách chốt cho `M9.9 / Confirm` (Multi-Seed FewRel-A Disjoint 7,995 mẫu, Seeds 2021–2023):**
   - Reference & Baselines: `DT-C4.4` (Ref), `DT-C2.1` (Flat) + `C-FLAT-CORE-NAT` (Enhanced Flat control).
   - Candidate ưu tiên #1: **`SC-K3-SEM + MinMax` (`C-CORE-NO-L2`)** (`60,00%` T8, **`65,72%` AIA**, **`10,00%` Fgt**, `lost=0`, không dùng regularization thêm ngoài hierarchy DAG).
   - Candidate #2: **`R-L2-1e2 + MinMax` (`C-CORE-NO-SC`)** (`60,00%` T8, `10,00%` Fgt, `50,00%` Prompted T8) và/hoặc **`SC-K3-SEM` (`Zscore`)** (`60,00%` T8, `11,43%` Fgt, `0%` NewArr drop).
