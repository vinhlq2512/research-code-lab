# RD-018 — Gate A Decision (`Case E`): Giữ `DT-C4.4` làm Phương Án Chính và Dừng Nhánh M8.4–M8.5 (`MLP`)

- **Ngày:** 2026-11-29
- **Trạng thái:** Accepted
- **Liên quan:** M8.3 (`TA-B0`, `TA-B1`, `TA-B2`, `TA-V1`), Gate A (`Part 10.6`), Case E (`Part 27`), `RD-017`

---

## 1. Bằng chứng thực nghiệm (`FewRel Track A`, `seed=2021`, `5/5` runs Colab GPU)
1. **Kiểm soát thuần nhất (`raw_cosine` retrieval, `gamma=0.0`):**
   - `TA-V1 Matched` (`57.96%` NCM Whole) chỉ nhỉnh hơn `TA-B2 Semantic` (`57.79%`, `+0.17%`) và `TA-B1 Random` (`57.84%`, `+0.12%`) một biên độ nhỏ trong phạm vi nhiễu 1 seed, đồng thời **thua `TA-B1 Random` về AIA (`69.58% < 70.09%`) và `New_on_arrival` (`71.56% < 72.50%`)**, **thua `TA-B2` về Forgetting (`17.87% > 17.31%`)**, và **thua `TA-B0 Flat Root+Leaf` ở `prompted_only` (`49.00%` vs `49.83%` ở `K=3`)**, trong khi tốn thời gian train **gấp 3.2×** (`676.1s` vs `208.6s`).
2. **Cấu hình tự nhiên (`hybrid_tree_routing`, `gamma=0.25`):**
   - **`DT-C4.4`** (`58.43%` Whole, `69.71%` AIA, `17.79%` F, `50.46%` `K=3 prompted_only`, `215.0s`) vượt **`TA-V1 Hybrid`** (`56.79%` Whole, `68.66%` AIA, `19.37%` F, `46.35%` `K=3 prompted_only`, `693.9s`) trên **mọi chỉ số chính (`+1.64%` Whole)**.

## 2. Cơ chế giải thích từ phân rã thực nghiệm
1. Trong kiến trúc candidate-aware reranking với $L=8$, **`P_root`** mang lại phần lớn lợi ích biểu diễn (`TA-B0 Root+Leaf` `49.83%` vs `DT-C2.1 Leaf-only` `44.12%`, `+5.71%` ở `K=3 prompted_only`), còn `cluster_prompt` tạo khác biệt rất nhỏ sau 15 epochs tối ưu $\Delta P_r$.
2. Gom cụm bằng local transfer probe (`sem_agree = 22.9%–24.3%`) phá vỡ tính thuần nhất ngữ nghĩa của `cluster.prototype`, làm điểm `hybrid_cluster_gamma = 0.25` suy giảm hiệu năng thay vì tăng như ở cụm ngữ nghĩa thuần khiết của `DT-C4.4`.

## 3. Quyết định chính thức (Theo `Part 10.6` & `Part 27 Case E`)
- **Dừng triển khai `M8.4` (`TransferAffinityMLP`) và `M8.5` (`Partial Probing`):** Không tăng thêm độ phức tạp kiến trúc khi tín hiệu gốc `DirectTransferTree` chưa cải thiện thực chất trên cây đối chứng.
- **Giữ nguyên `DT-C4.4` (`ACTIVE_REFERENCE`)** là phương pháp chính của luận văn, đồng thời ghi nhận **`TA-B0` (`Flat Root + Leaf`, `57.66%`, `3.96 MB`)** là ablation quan trọng giải thích đóng góp tách biệt giữa `P_root` và `P_cluster + Hybrid Routing` (`+0.77%` lên `58.43%`).
- **Bước tiếp theo:** Chuyển sang **`M7.6` / Confirmatory Multi-Seed (`2021–2025` & `Parameter-Matched L=8 vs L=9`)** cho `DT-C4.4`, `TA-B0`/`DT-C2.1`, và `DT-C0`.
