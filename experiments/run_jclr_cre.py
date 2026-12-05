"""CLI entrypoint for JCLR-CRE Track B 10-task experiments."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dynatree_cre.jclr.data_track_b import GuardedTrackBStream, load_track_b_stream  # noqa: E402
from src.dynatree_cre.jclr.model import JCLRConfig  # noqa: E402
from src.dynatree_cre.jclr.trainer import JCLRTrainer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run JCLR-CRE Track B continual experiments.")
    parser.add_argument("--config", type=str, required=True, help="Path to JCLR YAML config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu, cuda).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--train-shot", type=str, default=None, help="Override train shot ('full' or int).")
    parser.add_argument("--replay-mode", type=str, default=None, help="Override replay_mode (C0-C9).")
    parser.add_argument("--eval-protocol", type=str, default=None, help="clean_marked_test | wave_compatible_raw | entity_pair_overlap_diagnostic.")
    parser.add_argument("--gamma", type=float, default=None, help="Override JS loss weight gamma.")
    parser.add_argument("--pq", type=int, default=None, help="Override projected query dim pq.")
    parser.add_argument("--pz", type=int, default=None, help="Override projected prompted dim pz.")
    parser.add_argument("--projection-mode", type=str, default=None, help="fixed_t1_pca | orthonormal_random | identity.")
    parser.add_argument("--q-projection-mode", type=str, default=None, help="Optional branch override for q.")
    parser.add_argument("--z-projection-mode", type=str, default=None, help="Optional branch override for z.")
    parser.add_argument("--shrinkage", type=float, default=None, help="Override joint shrinkage lambda.")
    parser.add_argument("--lr-head", type=float, default=None, help="Override alignment head learning rate.")
    parser.add_argument("--epochs-prompt", type=int, default=None, help="Override prompt training epochs.")
    parser.add_argument("--epochs-align", type=int, default=None, help="Override head alignment epochs.")
    parser.add_argument("--router-granularity", type=str, default=None, help="task | relation_max | relation_logsumexp.")
    parser.add_argument("--js-temperature", type=float, default=None, help="Soft temperature inside JS divergence.")
    parser.add_argument("--head-type", type=str, default=None, help="cosine | linear.")
    parser.add_argument("--ridge-alpha", type=float, default=None, help="Ridge regularization for analytic_ridge (C8).")
    parser.add_argument("--router-scale", type=float, default=None, help="Cosine logit scale for router head.")
    parser.add_argument("--classifier-scale", type=float, default=None, help="Cosine logit scale for classifier head.")
    parser.add_argument("--samples-per-old-class", type=int, default=None, help="Synthetic replay samples drawn per old class.")
    parser.add_argument("--router-hidden-dim", type=int, default=None, help="Optional 2-layer MLP hidden dim for router.")
    parser.add_argument("--balance-align-classes", action="store_true", help="Match old/current per-class sample counts in Stage 4.")
    parser.add_argument("--reinit-router-on-align", action="store_true", help="Reset router weights cleanly before Stage 4.")
    parser.add_argument("--align-batch-size", type=int, default=None, help="Optional Stage-4 feature alignment batch size.")
    parser.add_argument("--router-dropout", type=float, default=None, help="Dropout probability inside MLP router trunk.")
    parser.add_argument("--align-lr-schedule", type=str, default=None, help="none | cosine LR decay during Stage 4.")
    parser.add_argument("--ce-label-smoothing", type=float, default=None, help="Label smoothing for Stage-4 CE losses.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override prompt/align batch_size.")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override grad_accum_steps.")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Override eval/extract batch_size.")
    parser.add_argument("--precision", type=str, default=None, help="fp32 | fp16.")
    parser.add_argument("--keep-last-checkpoint", action="store_true", help="Prune older task checkpoints after committing latest.")
    parser.add_argument("--max-tasks", type=int, default=None, help="Optional cap on tasks (e.g. 2 or 3 for smoke).")
    parser.add_argument("--backbone-revision", type=str, default=None, help="Pinned HF model revision.")
    parser.add_argument("--allow-hub-download", action="store_true", help="Allow HF Hub download if uncached.")
    parser.add_argument("--resume-from", type=str, default=None, help="Task-boundary checkpoint state.pt.")
    return parser.parse_args()


def _truncate_stream(stream: GuardedTrackBStream, max_tasks: int) -> GuardedTrackBStream:
    cap = min(int(max_tasks), stream.num_tasks)
    return GuardedTrackBStream(
        dataset_name=stream.dataset_name,
        task_relations=stream.task_relations[:cap],
        class_names=stream.class_names,
        train_by_task={t: stream._train[t] for t in range(cap)},
        val_by_task={t: stream._val[t] for t in range(cap)},
        test_by_task={t: stream._test[t] for t in range(cap)},
        dataset_fingerprint=stream.dataset_fingerprint,
        task_order_fingerprint=stream.task_order_fingerprint,
        metadata=stream.metadata,
    )


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = JCLRConfig.from_yaml(cfg_path)

    if args.device is not None:
        cfg.device = args.device
    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.train_shot is not None:
        s = args.train_shot.strip().lower()
        cfg.train_shot = "full" if s == "full" else int(s)
    if args.replay_mode is not None:
        cfg.replay_mode = args.replay_mode
    if args.eval_protocol is not None:
        cfg.eval_protocol = args.eval_protocol
        cfg.clean_eval_only = (args.eval_protocol == "clean_marked_test")
    if args.gamma is not None:
        cfg.gamma = float(args.gamma)
    if args.pq is not None:
        cfg.pq = int(args.pq)
    if args.pz is not None:
        cfg.pz = int(args.pz)
    if args.projection_mode is not None:
        cfg.projection_mode = args.projection_mode
    if args.q_projection_mode is not None:
        cfg.q_projection_mode = args.q_projection_mode
    if args.z_projection_mode is not None:
        cfg.z_projection_mode = args.z_projection_mode
    if args.shrinkage is not None:
        cfg.shrinkage = float(args.shrinkage)
    if args.lr_head is not None:
        cfg.lr_head = float(args.lr_head)
    if args.epochs_prompt is not None:
        cfg.epochs_prompt = int(args.epochs_prompt)
    if args.epochs_align is not None:
        cfg.epochs_align = int(args.epochs_align)
    if args.router_granularity is not None:
        cfg.router_granularity = args.router_granularity
    if args.js_temperature is not None:
        cfg.js_temperature = float(args.js_temperature)
    if args.head_type is not None:
        cfg.head_type = args.head_type
    if args.ridge_alpha is not None:
        cfg.ridge_alpha = float(args.ridge_alpha)
    if args.router_scale is not None:
        cfg.router_scale = float(args.router_scale)
    if args.classifier_scale is not None:
        cfg.classifier_scale = float(args.classifier_scale)
    if args.samples_per_old_class is not None:
        cfg.samples_per_old_class = int(args.samples_per_old_class)
    if args.router_hidden_dim is not None:
        cfg.router_hidden_dim = int(args.router_hidden_dim)
    if args.balance_align_classes:
        cfg.balance_align_classes = True
    if args.reinit_router_on_align:
        cfg.reinit_router_on_align = True
    if args.align_batch_size is not None:
        cfg.align_batch_size = int(args.align_batch_size)
    if args.router_dropout is not None:
        cfg.router_dropout = float(args.router_dropout)
    if args.align_lr_schedule is not None:
        cfg.align_lr_schedule = args.align_lr_schedule
    if args.ce_label_smoothing is not None:
        cfg.ce_label_smoothing = float(args.ce_label_smoothing)
    if args.batch_size is not None:
        cfg.batch_size = int(args.batch_size)
    if args.grad_accum_steps is not None:
        cfg.grad_accum_steps = int(args.grad_accum_steps)
    if args.eval_batch_size is not None:
        cfg.eval_batch_size = int(args.eval_batch_size)
    if args.precision is not None:
        cfg.precision = args.precision
    if args.keep_last_checkpoint:
        cfg.keep_last_checkpoint = True
    if args.backbone_revision is not None:
        cfg.backbone_revision = args.backbone_revision
    if args.allow_hub_download:
        cfg.local_files_only = False
    cfg.validate()

    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for JCLR-CRE run, but torch.cuda.is_available() is False.")

    data_file = Path(cfg.data_file)
    if not data_file.is_absolute():
        data_file = REPO_ROOT / data_file
    rel_file = Path(cfg.relation_file)
    if not rel_file.is_absolute():
        rel_file = REPO_ROOT / rel_file

    stream = load_track_b_stream(
        dataset=cfg.dataset,
        data_file=data_file,
        relation_file=rel_file,
        num_tasks=cfg.num_tasks,
        train_shot=cfg.train_shot,
        seed=cfg.seed,
        subset_seed=cfg.subset_seed,
        tacred_test_protocol=cfg.tacred_test_protocol,
    )
    if args.max_tasks is not None:
        stream = _truncate_stream(stream, int(args.max_tasks))

    out_dir = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "runs" / "jclr" / cfg.variant)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_yaml(out_dir / "resolved_config.yaml")

    if torch.cuda.is_available() and cfg.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    trainer = JCLRTrainer(cfg, stream, output_dir=out_dir)
    res = trainer.run(resume_from=args.resume_from)
    wall_s = time.perf_counter() - t0

    env_info = {
        "wall_time_sec": wall_s,
        "device": cfg.device,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if (torch.cuda.is_available() and cfg.device == "cuda") else 0,
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if (torch.cuda.is_available() and cfg.device == "cuda") else 0,
        "dataset_fingerprint": stream.dataset_fingerprint,
        "task_order_fingerprint": stream.task_order_fingerprint,
    }
    (out_dir / "resource_env.json").write_text(json.dumps(env_info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"variant": cfg.variant, "final_macro": res["metrics_summary"]["final_macro"], "aia": res["metrics_summary"]["aia"], "wall_time_sec": round(wall_s, 2)}))


if __name__ == "__main__":
    main()
