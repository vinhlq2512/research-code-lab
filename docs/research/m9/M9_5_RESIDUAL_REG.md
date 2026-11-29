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
