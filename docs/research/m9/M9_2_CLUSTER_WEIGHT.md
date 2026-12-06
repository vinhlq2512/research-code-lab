# M9.2 / W — Kiểm soát tỷ lệ Cluster Prompt (`cluster_prompt_weight`)

## 1. Động cơ và Giả thuyết

- **Vấn đề từ M9.0 & M8.3:** Trong M9.0 (Fold 4), `18/22` lỗi rerank ở `T8` là nhầm giữa các quan hệ **cùng cụm** (`within_cluster`), `prompted_only NCM = 52,50%`. Trước đó ở M8.3, `TA-B0` (chỉ có `Root + Leaf`) đạt `prompted_only` nhỉnh hơn `TA-B2` (`Root + Cluster + Leaf`), cho thấy `P_cluster` ở trọng số mặc định `1.0` có thể đang kéo đồng hóa biểu diễn giữa các quan hệ anh em trong cùng cụm.
- **Công thức kiểm soát:** Giữ nguyên cây ngữ nghĩa, retrieval (`hybrid_tree_routing`, `gamma=0.25`) và candidate reranking `F05` của `DT-C4.4`, điều chỉnh duy nhất hệ số `cluster_prompt_weight` ($w_c \ge 0$):
  $$P_r = P_{\text{root}} + w_c \cdot P_{C(r)} + \Delta P_r$$
- **Giả thuyết:** Giảm $w_c$ (hoặc bỏ hẳn qua `W-B0`) giúp tăng biên phân biệt giữa các quan hệ cùng cụm, cải thiện `conditional_accuracy` và `Whole T8` ở chế độ khớp hoàn toàn (`w_c = 1.0` tương đương tuyệt đối với `DT-C4.4`).
- **$H_0$:** Không tăng `conditional_accuracy` hoặc `Whole T8` ở chế độ retrain nhất quán so với `DT-C4.4` (`w_c = 1.0`).

---

## 2. Thiết kế thực nghiệm & Ngân sách

Theo [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md), tiến hành theo 2 bước:

### Bước 1 — `W-V0` (0–2 lượt inference-only mismatch diagnostic, ~0.5 phút GPU)
- Script: `experiments/eval_m9_2_cluster_weight_inference.py`
- Tải checkpoint `T8` của M9.0 (`w_c = 1.0`), thay đổi `cluster_prompt_weight ∈ {0.0, 0.25}` **chỉ ở lúc suy luận** (giữ nguyên `ncm_prototypes` và `classifier` đã fit với `w_c = 1.0`).
- **Lưu ý khoa học:** `W-V0` chỉ dùng làm diagnostic đo độ lệch prototype/embedding; không dùng để loại hay chọn cấu hình chính thức.

### Bước 2 — Retrain nhất quán (Ngân sách sàng lọc đầu: tối đa 4 lượt trên Fold 4)

| Mã biến thể | Config YAML | `use_cluster_prompts` | `cluster_prompt_weight` | Vai trò |
|---|---|---:|---:|---|
| **`M9.0` (Ref)** | `m7_4_dt_c4_4_tree_rerank_fewrel_5shot_seed2021.yaml` | `true` | `1.00` | Reference có sẵn từ M9.0 (`58,75%` Whole, `68,12%` cond.) |
| **`W-B0`** *(Stage 1)* | `m9_2_w_b0_flat_root_leaf_fewrel_fold4_seed2021.yaml` | `false` | — | Đối chứng retrieval-matched bỏ `P_cluster` (0 cluster params) |
| **`W-025`** *(Stage 1)* | `m9_2_w_025_fewrel_fold4_seed2021.yaml` | `true` | `0.25` | Giảm mạnh scale `P_cluster` (`25%`) |
| **`W-050`** *(Stage 1)* | `m9_2_w_050_fewrel_fold4_seed2021.yaml` | `true` | `0.50` | Giảm một nửa scale `P_cluster` (`50%`) |
| **`W-150`** *(Stage 1)* | `m9_2_w_150_fewrel_fold4_seed2021.yaml` | `true` | `1.50` | Đối chứng tăng scale `P_cluster` (`150%`) |
| `W-075` *(Mở rộng nếu có tín hiệu)* | `m9_2_w_075_fewrel_fold4_seed2021.yaml` | `true` | `0.75` | Điểm trung gian nếu `0.25–0.50` có tín hiệu dương |
| `W-000` *(Mở rộng nếu cần match params)* | `m9_2_w_000_fewrel_fold4_seed2021.yaml` | `true` | `0.00` | Zero-cluster gradient với cùng shape tham số |

---

## 3. Tiêu chí nghiệm thu (DoD & Gates)

1. **Gate 0 (Code & Invariants — đã đạt qua `tests/dynatree_cre/test_m9_2_cluster_weight.py`):**
   - `cluster_prompt_weight == 1.0` cho kết quả **khớp tuyệt đối** trên `get_effective_prompt`, `compose_for_relation_ids`, `compose_from_weights` và full synthetic run.
   - `cluster_prompt_weight == 0.0` cho gradient của `cluster_prompts` bằng `0`; freeze old prompts bất biến qua các task; legacy checkpoint `w=1.0` load tương thích.
   - `prompt_statistics` ghi đầy đủ `cluster_prompt_weight`, `weighted_cluster_norm`, `effective_prompt_norm` và `norm_summary`.
2. **Gate 1–3 (Colab Dev Fold 4):**
   - Đối chiếu `Whole T8`, `AIA`, `Forgetting` (tăng $\le 0,5$ pp), `New-on-arrival` (giảm $\le 1,0$ pp), `conditional_accuracy`, `within_cluster` errors, `norm_summary` và `persistent_prompt_bytes`.
   - Chỉ mở rộng sang bounded learnable scalar nếu deterministic `cluster_prompt_weight` vượt được ngưỡng phát triển.

---

## 4. Chạy trên Google Colab

1. Đẩy code commit lên GitHub và ghim `GIT_COMMIT` trong [m9_2_colab_cluster_weight_seed2021.ipynb](../../../notebooks/m9_2_colab_cluster_weight_seed2021.ipynb).
2. Mở notebook bằng **File → Upload notebook**, chọn **GPU runtime** (`T4` trở lên, $\ge 4$ GiB VRAM), bật `APPROVE_COLAB_GPU = True` sau Human Gate 5.
3. Chạy lần lượt các cell:
   - Chuẩn bị môi trường & dữ liệu Protocol v1 (`seed=2021`, `SUPPORT_HOLDOUT_INDEX = 4`).
   - `W-V0` inference-only mismatch diagnostic (tùy chọn nếu đã có checkpoint M9.0 trên Drive).
   - Stage 1 Screening (`W-B0`, `W-025`, `W-050`, `W-150`) + `diagnose_m9_candidate_reranking.py` với `--reference-config`.
   - Xuất bảng đối chiếu và tải `m9_2_colab_results.zip` về local để nghiệm thu.

---

## 5. Kết quả thực nghiệm trên Colab (Tesla T4, Fold 4, Seed 2021)

- **Nguồn bundle:** `m9_2_colab_results.zip` (`SHA-256: b2f05e78621c70fe7ee644ae491db92c41fcde62c699bebf738f396f0e8752af`), code commit `098124a172468f307a7b909544d50cf5ba72785f`, `dataset_fingerprint: 9d4ade6ae0`, toàn bộ 4 lượt retrain đều đạt `reference_parity = True` ở mọi stage `T1..T8`.

### 5.1. `W-V0` — Inference-Only Mismatch Diagnostic (trên checkpoint T8 của M9.0 `20261129T054455Z`)
| Inference Weight ($w_c$) | Whole T8 | Cond Acc | Prompted Acc | Gold Absent | Rerank Fail | Within-Cluster Err | Mean $\|P_{\text{eff}}\|$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.00` (M9.0 Ref) | `58,75% (47/80)` | `68,12%` | `52,50%` | `11` | `22` | `22` | — |
| `0.25` (`W-V0`) | `57,50% (46/80)` | `66,67%` | `55,00%` | `11` | `23` | `24` | `3,142` |
| `0.00` (`W-V0`) | `55,00% (44/80)` | `63,77%` | `52,50%` | `11` | `25` | `25` | `2,973` |

### 5.2. Stage 1 — Retrain nhất quán (`FewRel A`, `320 fit / 80 holdout`, `K=5`, `F05`)
| Variant | $w_c$ | Whole T8 | AIA | Forgetting | New-Arrival | T8 Old / New | Cond Acc T8 | Prompted T8 | WithinErr | Prompt Mem | Mean $\|w_c P_c\|$ | Mean $\|P_{\text{eff}}\|$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`DT-C4.4` (M9.0 Ref)** | `1.00` | **`58,75%`** (`47/80`) | `63,94%` | **`12,86%`** | `70,00%` | `58,57% / 60,00%` | **`68,12%`** | **`52,50%`** | **`22`** | `2.040 KB` | `2,213` | — |
| **`W-B0`** (`20261129T101658Z`) | `false` | `55,00%` (`44/80`) | `63,65%` | `17,14%` | `68,75%` | `54,29% / 60,00%` | `63,77%` | `45,00%` | `26` | `1.944 KB` | `0,000` | `2,982` |
| **`W-025`** (`20261129T102041Z`) | `0.25` | `56,25%` (`45/80`) | **`66,91%`** | `18,57%` | **`71,25%`** | `55,71% / 60,00%` | `65,22%` | `47,50%` | `25` | `2.040 KB` | `0,563` | `3,099` |
| **`W-050`** (`20261129T102437Z`) | `0.50` | `57,50%` (`46/80`) | `64,28%` | `12,86%` | `68,75%` | `57,14% / 60,00%` | `66,67%` | `46,25%` | `24` | `2.040 KB` | `1,123` | `3,381` |
| **`W-150`** (`20261129T102830Z`) | `1.50` | `53,75%` (`43/80`) | `62,37%` | `15,71%` | `67,50%` | `54,29% / 50,00%` | `62,32%` | `50,00%` | `28` | `2.040 KB` | `3,396` | `4,907` |

- **Retrieval cố định ở cả 5 biến thể:** `R@5 = 86,25%` (`69/80`), `gold_absent = 11`, `MRR = 0,7053`.
- **Support Gap (`T8 fit vs holdout`):** `100,00% vs 60,00%` ở `DT-C4.4`, `W-B0`, `W-025`, `W-050`; và `100,00% vs 50,00%` ở `W-150`. Nhánh prompted vẫn tạo nhiều lỗi mới hơn sửa lỗi (`Raw+ -> P- = 11..16` > `Raw- -> P+ = 5..8`).

---

## 6. Kết luận M9.2 (`REJECT`)

1. **Không bác bỏ được $H_0$ trên đích T8 / Gates 1–2:** Mọi cấu hình giảm hoặc tăng $w_c$ (`W-B0`, `0.25`, `0.50`, `1.50`) đều **thua `DT-C4.4 (w=1.0)`** ở `Whole T8` (`53,75%–57,50% < 58,75%`), `Conditional T8` (`62,32%–66,67% < 68,12%`), `Prompted T8` (`45,00%–50,00% < 52,50%`) và làm tăng `Within-Cluster Errors` (`24–28 > 22`).
2. **Vi phạm Gate 2 ở các biến thể giảm mạnh `P_cluster`:** `W-025` dù tăng AIA sớm (`66,91%` nhờ `T1=80%`, `T2=70%`) nhưng làm Forgetting vọt lên **`18,57%`** (`+5,71` điểm % > ngưỡng `+0,5` pp), còn `W-B0` làm Forgetting tăng lên `17,14%` và tụt `-3,75%` Whole T8 — chứng tỏ `P_cluster` ở trọng số `1.0` có tác dụng chống quên có ích chứ không đơn thuần gây hại.
3. **Quyết định:** Đóng **M9.2 / W** với trạng thái **`REJECT`**, không mở rộng `W-075` hay học tham số scalar cho $w_c$; giữ nguyên `cluster_prompt_weight = 1.0` của `DT-C4.4`. Nguyên nhân nút thắt nằm ở loss phân biệt biên giữa quan hệ đúng và hard negatives cùng cụm (`SupportGap 100% vs 60%`) -> chuyển sang **`M9.4 / HN` (Candidate Margin Loss)**.

