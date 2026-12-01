# M9.5 / R — Điều chuẩn Residual Leaf Prompts (`Leaf L2`, `Cosine Decorrelation`, `Leaf Dropout`)

## 1. Động cơ và Giả thuyết

- **Bằng chứng chẩn đoán từ M9.0 → M9.2 → M9.4:**
  - Trên Dev Fold 4, mọi biến thể đều đạt `100,00%` trên 320 support fit nhưng chỉ `60,00%` trên 80 holdout (`SupportGap = 40` pp).
  - Trong checkpoint M9.0 `T8`, `mean_leaf_norm = 1,8887` (`mean(leaf²) ≈ 5,8e-4`), `|cos(leaf, cluster)|` đạt tới `0,5758` (`cos² ≈ 0,33`).
  - Các thử nghiệm chỉnh scale `P_cluster` (M9.2) và thêm `candidate_margin` (M9.4) đều `REJECT`, chỉ ra nút thắt nằm ở **overfitting 4-shot trên residual leaf prompts $\Delta P_r$**.
- **Ba cơ chế điều chuẩn trực giao (thử từng biến độc lập):**
  1. **Mean squared leaf L2 (`leaf_l2_lambda`):** $\lambda_{\text{L2}} \cdot \text{mean}_{r \in T_t}\big(\text{mean}(\Delta P_r^2)\big)$ với $\lambda_{\text{L2}} \in \{0, 10^{-4}, 10^{-3}, 10^{-2}\}$.
  2. **Parent cosine decorrelation (`leaf_decorr_lambda`):** Phạt $\cos^2(\Delta P_r, \text{detach}(P_{\text{ref}}))$ với `target ∈ {cluster, root, parent}` (bảo vệ `norm > 1e-12` chống `NaN`).
  3. **Leaf prompt dropout (`leaf_prompt_dropout`):** Dropout $p \in \{0{,}0, 0{,}05, 0{,}10\}$ áp dụng **chỉ lên $\Delta P_r$ khi `.train()`** (không chạm $P_{\text{root}}$, $P_{\text{cluster}}$, tắt tuyệt đối khi `.eval()` & tính NCM prototypes).
- **Giả thuyết:** Shrinkage / decorrelation / dropout lên $\Delta P_r$ giúp thu hẹp `SupportGap` (`fit` vs `holdout`) và tăng `Whole T8` / `Conditional T8`.
- **$H_0$:** Điều chuẩn làm giảm train score nhưng không cải thiện held-out (`Whole T8`, `Conditional T8`).

---

## 2. Kế hoạch Screening (4 lượt đầu trên Fold 4, Seed 2021)

| Mã biến thể | Config YAML | `leaf_l2_lambda` | `leaf_decorr_lambda` (`target`) | `leaf_prompt_dropout` | Vai trò |
|---|---|---:|---:|---:|---|
| **`M9.0` (Ref)** | `m7_4_dt_c4_4_tree_rerank_fewrel_5shot_seed2021.yaml` | `0.0` | `0.0` | `0.00` | Baseline ($\lambda = 0$ parity) |
| **`R-L2-1e2`** *(Stage 1)* | `m9_5_r_l2_1e2_fewrel_fold4_seed2021.yaml` | `1e-2` | `0.0` | `0.00` | Mean squared L2 shrinkage (`1e-4`, `1e-3` cũng sẵn sàng) |
| **`R-DEC-P1`** *(Stage 1)* | `m9_5_r_decorr_p1_fewrel_fold4_seed2021.yaml` | `0.0` | `0.1` (`parent`) | `0.00` | Decorrelate $\Delta P_r$ khỏi `cluster` và `root` |
| **`R-DROP-05`** *(Stage 1)* | `m9_5_r_drop_05_fewrel_fold4_seed2021.yaml` | `0.0` | `0.0` | `0.05` | Leaf prompt dropout `5%` |
| **`R-DROP-10`** *(Stage 1)* | `m9_5_r_drop_10_fewrel_fold4_seed2021.yaml` | `0.0` | `0.0` | `0.10` | Leaf prompt dropout `10%` |

---

## 3. Tiêu chí nghiệm thu (DoD)

- **Gate 0 ([test_m9_5_residual_reg.py](../../../tests/dynatree_cre/test_m9_5_residual_reg.py)):** Khớp tuyệt đối khi `lambda = 0, dropout = 0`; zero NaNs kể cả khi leaf bằng `0`; old prompts/weights bất biến tuyệt đối; lưu `epoch_losses` curves và `residual_reg` stats.
- **Colab Notebook:** [m9_5_colab_residual_reg_seed2021.ipynb](../../../notebooks/m9_5_colab_residual_reg_seed2021.ipynb) chạy đủ 4 biến thể, ghi `epoch_losses`, `SupportGap (fit/holdout)`, `leaf_norm`, `WithinErr`, `Cond T8`, `Whole T8` và xuất `m9_5_colab_results.zip`.

---

## 4. Kết quả thực nghiệm trên Colab (Tesla T4, Fold 4, Seed 2021)

- **Nguồn bundle:** `m9_5_colab_results.zip` (`SHA-256: 3aebdb78587a49ad8a06f71600eed8acdb28327b18063a9c975e334599b0746b`), code commit `4166035`, `dataset_fingerprint: 9d4ade6ae0`, toàn bộ 4 lượt chạy đều đạt `reference_parity = True` ở mọi stage `T1..T8`.

| Variant | Whole T8 | AIA | Fgt | New-Arrival | T8 Old / New | Cond T8 | Prompted T8 | WithinErr | Fit/Hold | LeafNorm | max\|cos(l,c)\| | T8 Loss (`e0->e7->e14`) | K3/5/10 Fusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`DT-C4.4` (Ref)** | `58,75%` (`47/80`) | `63,94%` | `12,86%` | **`70,00%`** | `58,57% / 60,00%` | `68,12%` | **`52,50%`** | **`22`** | `100/60` | `1,889` | `0,5758` | — | — |
| **`R-L2-1e2`** (`20261129T144718Z`) | **`60,00%`** (`48/80`) | **`64,52%`** | **`10,00%`** | `68,75%` | **`60,00%`** `/ 60,00%` | **`69,57%`** | `50,00%` | **`22`** | `100/60` | `1,920` | `0,5716` | `0,1413->0,0338->0,0172` | `58,8 / 60,0 / 57,5` |
| **`R-DEC-P1`** (`20261129T145059Z`) | `58,75%` (`47/80`) | `64,36%` | `11,43%` | `68,75%` | `58,57% / 60,00%` | `68,12%` | `51,25%` | `24` | `100/60` | `1,919` | **`0,0250`** | `0,1548->0,0359->0,0187` | `58,8 / 58,8 / 58,8` |
| **`R-DROP-05`** (`20261129T145441Z`) | `55,00%` (`44/80`) | `62,77%` | `15,71%` | `68,75%` | `54,29% / 60,00%` | `63,77%` | `47,50%` | `26` | `100/60` | `1,908` | `0,5510` | `0,1439->0,0372->0,0202` | `56,2 / 55,0 / 51,2` |
| **`R-DROP-10`** (`20261129T145821Z`) | `57,50%` (`46/80`) | `64,10%` | `14,29%` | **`70,00%`** | `57,14% / 60,00%` | `66,67%` | `48,75%` | `24` | `100/60` | `1,886` | `0,5115` | `0,1428->0,0367->0,0195` | `60,0 / 57,5 / 55,0` |

---

## 5. Phân tích & Kết luận M9.5 (`NEEDS_MORE_EVIDENCE` cho `R-L2`, `REJECT` cho `Decorr` & `Dropout`)

1. **`R-DEC-P1` (`REJECT`):** Ép trực giao thành công hoàn toàn về hình học (`max|cos(leaf, cluster)|` giảm từ `0,5758` xuống `0,0250`; `max|cos(leaf, root)|` xuống `0,0376`), nhưng không tăng `Whole T8` (`58,75%`), tăng `WithinErr` (`22 -> 24`), và giảm `New-Arrival` (`-1,25` pp).
2. **`R-DROP-05` & `R-DROP-10` (`REJECT`):** Đều làm giảm `Whole T8` (`55,00%`, `57,50%`), tăng `Forgetting` (`15,71%`, `14,29%`) và giảm `Prompted T8` (`47,50%`, `48,75%`).
3. **`R-L2-1e2` (`NEEDS_MORE_EVIDENCE` — Chưa đủ cơ sở kết luận lợi ích thực chất):**
   - Đạt `60,00%` (`48/80`, `+1,25%`) và giảm Forgetting xuống `10,00%` (`-2,86` pp), nhưng:
     - `New-on-Arrival` giảm `70,00% -> 68,75%` (`-1,25` pp, vượt ngưỡng `-1,0` pp của Gate 2 do `T6` `0,9 -> 0,8`).
     - `Prompted T8` giảm (`52,50% -> 50,00%`), `WithinErr` vẫn là `22`, `SupportGap` vẫn là `100/60`.
     - Do `mean(leaf²)` chia cho `8 × 768 = 6.144`, độ lớn penalty ở `lambda = 1e-2` chỉ đạt **`mean_total_reg_loss = 4,63e-6`**, nên `leaf_norm` thậm chí không co lại (`1,920 > 1,889`) và toàn bộ khác biệt ở T8 chỉ là `3/80` dự đoán đổi (đổi đúng 1 mẫu ở Task 1 `idx=12`).
4. **Hàm ý tổng quát:** Các cơ chế trên không thu hẹp được `SupportGap 100/60` trong kiến trúc prompt hiện tại. Lựa chọn tiếp theo là kiểm tra **`M9.6 / P` (Prototype Shrinkage)** hoặc kiểm chứng `R-L2` mạnh hơn / các dev fold khác, hoặc giữ nguyên **`DT-C4.4`** và sang **`M9.9 / M7.6` Confirmation Multi-Seed**.

