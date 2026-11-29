# M8 Method Specification — `TA-DynaTree-CRE`

**Cơ sở kế thừa:** Giữ nguyên toàn bộ kiến trúc suy luận & huấn luyện đã kiểm chứng của `DT-C4.4` (M7.4) và chỉ thay thế **chính sách mở rộng cây (`TreeAssignmentPolicy`)** ở Phase C nhằm cô lập hoàn toàn tác động của tổ chức tri thức theo chuyển giao (*transfer-aware organization*).

---

## 1. Các Thành Phần Bất Biến Từ `DT-C4.4`

1. `bert-base-uncased` đóng băng 100%, luôn ở `.eval()`, entity-pair pooling `[h_[E1]; h_[E2]]` ($D = 1536$).
2. Dual-Space Prototype Bank: `raw_cosine` (hybrid retrieval) + `t1_centered_cosine` (T1 initialization & semantic comparator).
3. Cây 2 tầng `Root → Cluster → Leaf` (`max_depth = 2`, không split/merge/reparenting).
4. Residual Prompt Bank:
   $$P_r^{\text{effective}} = P_{\text{root}} + P_{C(r)} + \Delta P_r \in \mathbb{R}^{L \times 768}, \quad L = 8$$
5. Strict Old-Freeze Policy: đóng băng `P_root` sau $T_1$, đóng băng toàn bộ `P_C` cũ, `\Delta P_r` cũ và `old_weights` của `ExpandableCosineClassifier`; loại khỏi `AdamW` parameter group.
6. Candidate-Aware Training ($\mathcal{L} = 0.5\,\mathcal{L}_{\text{global}} + 0.5\,\mathcal{L}_{\text{cand}}$ với $1$ positive + $3$ hard negatives từ Hybrid Router).
7. Independent Candidate Reranking ở suy luận: lấy Top-$K$ ($K=5$) qua Hybrid Router (`raw_cosine + 0.25 * cluster_sims`), chạy $K$ đường dẫn $P_{r_k}$ qua BERT đóng băng, chấm điểm `PromptedNCM`, chuẩn hóa Z-score theo từng mẫu rồi fusion với $\lambda = 0.5$.
8. Suy luận Task-Agnostic tuyệt đối ($M=0$ rehearsal-free).

---

## 2. Vòng Đời Huấn Luyện Tích Hợp Vào `DynaTreeContinualTrainer` (Phase A–G)

Tích hợp trực tiếp vào `src/dynatree_cre/trainer.py` với interface `TreeAssignmentPolicy`:

```text
Task T_t arrives
  ├─ Phase A: Validate relation IDs (no future/seen overlap)
  ├─ Phase B: Extract raw & t1-centered prototypes + aggregate head/tail span prototypes & dispersion (no_grad)
  ├─ Phase C: Tree Construction / Transfer-Aware Assignment
  │    ├─ T1 (task_id == 0): Semantic agglomerative clustering (giống DT-C4.4)
  │    └─ T2..T8 (task_id >= 1):
  │         1. Snapshot frozen clusters & frozen cluster prompts từ đầu task
  │         2. Chạy TreeAssignmentPolicy (Semantic / Random / DirectTransfer / MLPTransfer)
  │         3. Commit insert/create (chỉ tạo nút mới, không sửa parent cũ)
  │         4. [Nếu bật Predictor] Evaluate prequential (trước update) → update trên allowed probe pairs → ghi log
  ├─ Phase D: Synchronize prompt_bank, apply_freeze_policy, expand ExpandableCosineClassifier
  ├─ Phase E: Train Candidate-Aware (L = 0.5 L_global + 0.5 L_cand), assert_frozen_unchanged, update PromptedNCM
  ├─ Phase F: Evaluate toàn bộ seen tasks (NCM & Cosine tách riêng)
  └─ Phase G: Giải phóng temporary probe state, lưu tree snapshot, metrics, checkpoint state.pt
```

---

## 3. Chính Sách Checkpoint & Artifact (`M8 Part 24`)

- **Checkpoint `checkpoints/after_T{t}/state.pt` chứa:** Toàn bộ state `DT-C4.4` + optional `head_span_prototypes`, `tail_span_prototypes`, `relation_dispersions`, `cluster_dispersions`, `transfer_predictor_state`, `anchor_weights`, `scaler_stats`, `probe_scheduler_state`, fingerprints (`config`, `dataset`, `task_order`), `rng_state`, `git_info`.
- **Cấm lưu trong `state.pt`:** Raw samples, per-instance embeddings, temporary prompts $P^{\text{probe}}$, gradients $g_i$, hoặc `(C, r, T)` probe pairs lịch sử.
- **Thư mục artifacts đề xuất:** `runs/ta_dynatree_cre/<experiment_id>/<run_id>/` (tương thích cấu trúc `runs/` hiện tại, kèm `transfer_metrics.json`, `predictor_metrics.json`, `resource_metrics.json`, `tree_assignments/`, `gradient_diagnostics/`).
