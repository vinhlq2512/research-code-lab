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
