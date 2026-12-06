"""JCLR-CRE model components: extractor, flat prompt pool, expandable router & classifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.dynatree_cre.jclr.data_track_b import TrackBSample
from src.dynatree_cre.jclr.projection import FrozenProjection
from src.dynatree_cre.query_encoder import StableQueryEncoder


@dataclass
class JCLRConfig:
    variant: str = "C4"
    dataset: str = "synthetic"
    backbone: str = "synthetic_tiny"
    backbone_revision: str | None = None
    local_files_only: bool = True
    pq: int = 64
    pz: int = 64
    projection_mode: str = "fixed_t1_pca"  # fixed_t1_pca | orthonormal_random | identity
    q_projection_mode: str | None = None
    z_projection_mode: str | None = None
    projection_seed: int = 2021
    prompt_length: int = 8
    max_seq_len: int = 256
    estimator: str = "joint_shrinkage"  # joint_shrinkage | ledoit_wolf
    shrinkage: float = 0.1
    eps: float = 1e-6
    n1_prior_var: float = 1e-2
    replay_mode: str = "paired_conditional"  # none | paired_conditional | independent_marginal | shuffled_within_class | independent_diag | task_pooled_independent | analytic_ridge
    samples_per_old_class: int = 100
    ridge_alpha: float = 1.0
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 0.1
    rho: float = 1.0
    js_temperature: float = 1.0
    detach_classifier_for_js: bool = False
    detach_router_for_js: bool = False
    router_granularity: str = "task"  # task | relation_max | relation_logsumexp
    head_type: str = "cosine"  # cosine | linear
    classifier_scale: float = 20.0
    router_scale: float = 10.0
    freeze_completed_prompts: bool = True
    epochs_prompt: int = 10
    epochs_align: int = 20
    lr_prompt: float = 5e-3
    lr_head: float = 5e-3
    weight_decay: float = 1e-2
    batch_size: int = 16
    eval_batch_size: int = 64
    grad_accum_steps: int = 1
    precision: str = "fp32"  # fp32 | fp16
    seed: int = 2021
    subset_seed: int | None = None
    train_shot: int | str = "full"
    tacred_test_protocol: str = "wave_cap41"  # wave_cap41 | corrected_cap40
    eval_protocol: str = "clean_marked_test"  # clean_marked_test | wave_compatible_raw | entity_pair_overlap_diagnostic
    device: str = "cpu"
    data_file: str = ""
    relation_file: str = ""
    num_tasks: int = 10
    clean_eval_only: bool = True
    keep_last_checkpoint: bool = False
    router_hidden_dim: int = 0
    balance_align_classes: bool = False
    reinit_router_on_align: bool = False
    align_batch_size: int | None = None
    router_dropout: float = 0.0
    align_lr_schedule: str = "none"  # none | cosine
    ce_label_smoothing: float = 0.0

    def validate(self) -> None:
        valid_proj = ("fixed_t1_pca", "orthonormal_random", "identity")
        if self.projection_mode not in valid_proj:
            raise ValueError(f"Unsupported projection_mode: {self.projection_mode}")
        if self.q_projection_mode is not None and self.q_projection_mode not in valid_proj:
            raise ValueError(f"Unsupported q_projection_mode: {self.q_projection_mode}")
        if self.z_projection_mode is not None and self.z_projection_mode not in valid_proj:
            raise ValueError(f"Unsupported z_projection_mode: {self.z_projection_mode}")
        if self.estimator not in ("joint_shrinkage", "ledoit_wolf"):
            raise ValueError(f"Unsupported estimator: {self.estimator}")
        if self.replay_mode not in (
            "none",
            "paired_conditional",
            "independent_marginal",
            "shuffled_within_class",
            "independent_diag",
            "task_pooled_independent",
            "analytic_ridge",
        ):
            raise ValueError(f"Unsupported replay_mode: {self.replay_mode}")
        if self.tacred_test_protocol not in ("wave_cap41", "corrected_cap40"):
            raise ValueError(f"Unsupported tacred_test_protocol: {self.tacred_test_protocol}")
        if self.eval_protocol not in ("clean_marked_test", "wave_compatible_raw", "entity_pair_overlap_diagnostic"):
            raise ValueError(f"Unsupported eval_protocol: {self.eval_protocol}")
        if self.head_type not in ("cosine", "linear"):
            raise ValueError(f"Unsupported head_type: {self.head_type}")
        if self.router_granularity not in ("task", "relation_max", "relation_logsumexp"):
            raise ValueError(f"Unsupported router_granularity: {self.router_granularity}")
        if float(self.js_temperature) <= 0.0:
            raise ValueError("js_temperature must be positive.")
        if self.precision not in ("fp32", "fp16"):
            raise ValueError(f"Unsupported precision: {self.precision}")
        if int(self.pq) <= 0 or int(self.pz) <= 0 or int(self.prompt_length) <= 0:
            raise ValueError("pq, pz, prompt_length must be positive.")
        if int(self.router_hidden_dim) < 0:
            raise ValueError("router_hidden_dim must be non-negative.")
        if self.replay_mode == "analytic_ridge" and int(self.router_hidden_dim) > 0:
            raise ValueError("analytic_ridge requires router_hidden_dim == 0.")
        if self.align_batch_size is not None and int(self.align_batch_size) <= 0:
            raise ValueError("align_batch_size must be positive when specified.")
        if not (0.0 <= float(self.router_dropout) < 1.0):
            raise ValueError("router_dropout must be in [0.0, 1.0).")
        if self.align_lr_schedule not in ("none", "cosine"):
            raise ValueError(f"Unsupported align_lr_schedule: {self.align_lr_schedule}")
        if not (0.0 <= float(self.ce_label_smoothing) < 1.0):
            raise ValueError("ce_label_smoothing must be in [0.0, 1.0).")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> JCLRConfig:
        cfg = cls(**raw)
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> JCLRConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw or {})

    def save_yaml(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")


@dataclass
class PairedExtractionBatch:
    q: torch.Tensor
    z: torch.Tensor
    y: torch.Tensor
    route_id: int
    truncated_marker_count: int


class RepresentationExtractor(nn.Module):
    """Deterministic frozen query & prompted feature extractor wrapping StableQueryEncoder."""

    def __init__(self, query_encoder: StableQueryEncoder, *, use_fp16: bool = False) -> None:
        super().__init__()
        self.query_encoder = query_encoder
        self.dq = int(query_encoder.rep_dim)
        self.dz = int(query_encoder.rep_dim)
        self.hidden_size = int(query_encoder.hidden_size)
        self.use_amp = bool(use_fp16 and query_encoder.target_device.type == "cuda")

    def collate(
        self,
        samples: Sequence[TrackBSample],
        *,
        max_seq_len: int,
        device: torch.device | str,
    ) -> dict[str, Any]:
        tok = self.query_encoder.tokenizer
        texts = [s.marked_text for s in samples]
        labels = [int(s.class_idx) for s in samples]
        task_ids = [int(s.task_id) for s in samples]

        encoded = tok(
            texts,
            padding=True,
            truncation=True,
            max_length=int(max_seq_len),
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        e1_id = tok.convert_tokens_to_ids("[E1]")
        e2_id = tok.convert_tokens_to_ids("[E2]")
        e1_pos: list[int] = []
        e2_pos: list[int] = []
        truncated = 0
        for row in input_ids:
            p1 = (row == e1_id).nonzero(as_tuple=True)[0]
            p2 = (row == e2_id).nonzero(as_tuple=True)[0]
            if len(p1) == 0 or len(p2) == 0:
                truncated += 1
            e1_pos.append(int(p1[0].item()) if len(p1) > 0 else 0)
            e2_pos.append(int(p2[0].item()) if len(p2) > 0 else 0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "e1_indices": torch.tensor(e1_pos, dtype=torch.long, device=device),
            "e2_indices": torch.tensor(e2_pos, dtype=torch.long, device=device),
            "labels": torch.tensor(labels, dtype=torch.long, device=device),
            "task_ids": torch.tensor(task_ids, dtype=torch.long, device=device),
            "truncated_marker_count": truncated,
        }

    @torch.no_grad()
    def encode_query(self, batch: dict[str, Any]) -> torch.Tensor:
        self.query_encoder.eval()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            q = self.query_encoder.encode_query(
                batch["input_ids"], batch["attention_mask"], batch["e1_indices"], batch["e2_indices"]
            )
        return q.float()

    def encode_prompted(self, batch: dict[str, Any], prompt_embeds: torch.Tensor) -> torch.Tensor:
        self.query_encoder.eval()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            raw_z = self.query_encoder.forward_prompted(
                batch["input_ids"], batch["attention_mask"], batch["e1_indices"], batch["e2_indices"], prompt_embeds
            )
        return F.normalize(raw_z.float(), p=2, dim=-1, eps=1e-12)

    @torch.no_grad()
    def extract_paired(
        self,
        samples: Sequence[TrackBSample],
        *,
        route_id: int,
        prompt_tensor: torch.Tensor | None = None,
        prompt_pool: JCLRFlatPromptPool | None = None,
        max_seq_len: int = 128,
        batch_size: int = 32,
        device: torch.device | str = "cpu",
    ) -> PairedExtractionBatch:
        self.query_encoder.eval()
        if prompt_tensor is None:
            if prompt_pool is None:
                raise ValueError("Provide prompt_tensor or prompt_pool for extract_paired.")
            prompt_tensor = prompt_pool.get_prompt_for_route(route_id)
        p_det = prompt_tensor.detach().to(device=device)

        q_chunks: list[torch.Tensor] = []
        z_chunks: list[torch.Tensor] = []
        y_chunks: list[torch.Tensor] = []
        trunc = 0
        for st in range(0, len(samples), int(batch_size)):
            chunk = samples[st : st + int(batch_size)]
            batch = self.collate(chunk, max_seq_len=max_seq_len, device=device)
            trunc += int(batch["truncated_marker_count"])
            q = self.encode_query(batch)
            p_batch = p_det.unsqueeze(0).expand(batch["input_ids"].size(0), -1, -1)
            z = self.encode_prompted(batch, p_batch)
            q_chunks.append(q.detach().cpu())
            z_chunks.append(z.detach().cpu())
            y_chunks.append(batch["labels"].detach().cpu())

        return PairedExtractionBatch(
            q=torch.cat(q_chunks, dim=0),
            z=torch.cat(z_chunks, dim=0),
            y=torch.cat(y_chunks, dim=0),
            route_id=int(route_id),
            truncated_marker_count=trunc,
        )


class JCLRFlatPromptPool(nn.Module):
    """Maintains one flat soft prompt [L, d] per route, freezing completed tasks."""

    def __init__(self, prompt_length: int, hidden_size: int, *, freeze_old: bool = True) -> None:
        super().__init__()
        self.prompt_length = int(prompt_length)
        self.hidden_size = int(hidden_size)
        self.freeze_old = bool(freeze_old)
        self.route_prompts = nn.ParameterDict()
        self.register_buffer("_anchor", torch.empty(0), persistent=False)

    def expand_route(self, route_id: int) -> None:
        key = str(int(route_id))
        if key in self.route_prompts:
            raise ValueError(f"Prompt for route {route_id} already exists.")
        p = nn.Parameter(torch.empty(self.prompt_length, self.hidden_size, device=self._anchor.device))
        nn.init.normal_(p, mean=0.0, std=0.02)
        self.route_prompts[key] = p

    def set_active_route(self, active_route_id: int) -> None:
        target = str(int(active_route_id))
        for k, param in self.route_prompts.items():
            param.requires_grad = (k == target) or (not self.freeze_old)

    def freeze_all(self) -> None:
        for param in self.route_prompts.values():
            param.requires_grad = False

    def get_prompt_for_route(self, route_id: int) -> torch.Tensor:
        return self.route_prompts[str(int(route_id))]

    def get_prompts_batch(self, route_ids: Sequence[int] | torch.Tensor) -> torch.Tensor:
        rids = route_ids.detach().cpu().tolist() if isinstance(route_ids, torch.Tensor) else list(route_ids)
        return torch.stack([self.route_prompts[str(int(r))] for r in rids], dim=0)

    def extra_state(self) -> list[str]:
        return sorted(self.route_prompts.keys(), key=lambda x: int(x))

    def restore_keys(self, keys: Sequence[str], state_dict: dict[str, Any]) -> None:
        dev = self._anchor.device
        for k in keys:
            if k not in self.route_prompts:
                self.route_prompts[k] = nn.Parameter(torch.zeros(self.prompt_length, self.hidden_size, device=dev))
        self.load_state_dict(state_dict, strict=True)


class ExpandableHead(nn.Module):
    """Expandable cosine or linear head with optional MLP trunk and selective freezing."""

    def __init__(
        self,
        in_dim: int,
        *,
        head_type: str = "cosine",
        scale: float = 20.0,
        hidden_dim: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.head_type = str(head_type)
        self.scale = float(scale)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.feat_dim = self.hidden_dim if self.hidden_dim > 0 else self.in_dim
        self.trunk: nn.Module = self._build_trunk(self.in_dim, self.hidden_dim, self.dropout)
        self.seen_ids: list[int] = []
        self.id_to_slot: dict[int, int] = {}
        self.old_weights = nn.Parameter(torch.empty(0, self.feat_dim))
        self.current_weights = nn.Parameter(torch.empty(0, self.feat_dim))
        self.old_bias = nn.Parameter(torch.empty(0))
        self.current_bias = nn.Parameter(torch.empty(0))

    @staticmethod
    def _build_trunk(in_dim: int, hidden_dim: int, dropout: float = 0.0) -> nn.Module:
        if hidden_dim <= 0:
            return nn.Identity()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()])
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        return nn.Sequential(*layers)

    @property
    def num_seen(self) -> int:
        return len(self.seen_ids)

    def reset_dim(self, new_dim: int) -> None:
        """Reset all weights when transitioning from warmup to projected space on T1."""
        dev = self.old_weights.device
        self.in_dim = int(new_dim)
        self.feat_dim = self.hidden_dim if self.hidden_dim > 0 else self.in_dim
        self.trunk = self._build_trunk(self.in_dim, self.hidden_dim, self.dropout).to(dev)
        n_cur = self.current_weights.size(0)
        n_old = self.old_weights.size(0)
        self.old_weights = nn.Parameter(torch.empty(n_old, self.feat_dim, device=dev))
        self.current_weights = nn.Parameter(torch.empty(n_cur, self.feat_dim, device=dev))
        if n_old > 0:
            nn.init.normal_(self.old_weights, mean=0.0, std=0.02)
        if n_cur > 0:
            nn.init.normal_(self.current_weights, mean=0.0, std=0.02)

    @torch.no_grad()
    def reinit_parameters(self) -> None:
        """Reset trunk and all prototype rows cleanly before balanced joint fitting."""
        for mod in self.trunk.modules():
            if mod is not self.trunk and hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
        if self.old_weights.numel() > 0:
            nn.init.normal_(self.old_weights, mean=0.0, std=0.02)
        if self.current_weights.numel() > 0:
            nn.init.normal_(self.current_weights, mean=0.0, std=0.02)
        if self.old_bias.numel() > 0:
            self.old_bias.zero_()
        if self.current_bias.numel() > 0:
            self.current_bias.zero_()

    def expand(self, new_ids: Sequence[int]) -> None:
        ordered = sorted(int(i) for i in new_ids)
        for i in ordered:
            if i in self.id_to_slot:
                raise ValueError(f"ID {i} already exists in ExpandableHead.")
        dev = self.old_weights.device
        with torch.no_grad():
            if self.current_weights.numel() > 0:
                self.old_weights = nn.Parameter(torch.cat([self.old_weights.detach(), self.current_weights.detach()], dim=0))
                self.old_bias = nn.Parameter(torch.cat([self.old_bias.detach(), self.current_bias.detach()], dim=0))
            w_new = torch.empty(len(ordered), self.feat_dim, device=dev)
            nn.init.normal_(w_new, mean=0.0, std=0.02)
            self.current_weights = nn.Parameter(w_new)
            self.current_bias = nn.Parameter(torch.zeros(len(ordered), device=dev))
        base = len(self.seen_ids)
        for off, item_id in enumerate(ordered):
            self.seen_ids.append(item_id)
            self.id_to_slot[item_id] = base + off

    def set_old_trainable(self, trainable: bool) -> None:
        self.old_weights.requires_grad = bool(trainable)
        self.old_bias.requires_grad = bool(trainable and self.head_type == "linear")
        self.current_weights.requires_grad = True
        self.current_bias.requires_grad = (self.head_type == "linear")

    def class_ids_to_slots(self, ids: torch.Tensor) -> torch.Tensor:
        slots = [self.id_to_slot[int(x.item())] for x in ids]
        return torch.tensor(slots, dtype=torch.long, device=ids.device)

    def all_weights(self) -> torch.Tensor:
        parts = [p for p in (self.old_weights, self.current_weights) if p.numel() > 0]
        if not parts:
            return torch.empty(0, self.feat_dim, device=self.old_weights.device)
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def set_analytic_solution(self, weights: torch.Tensor, bias: torch.Tensor) -> None:
        """Load closed-form Ridge weights [seen, in_dim] & bias [seen] across old/current slices."""
        if self.hidden_dim > 0:
            raise ValueError("Closed-form analytic solution requires hidden_dim == 0.")
        n_old = self.old_weights.size(0)
        n_cur = self.current_weights.size(0)
        if weights.shape != (n_old + n_cur, self.feat_dim) or bias.shape != (n_old + n_cur,):
            raise ValueError(f"Analytic shape mismatch: expected ({n_old + n_cur}, {self.feat_dim}), got {tuple(weights.shape)}.")
        dev = self.current_weights.device
        w = weights.to(device=dev, dtype=self.current_weights.dtype)
        b = bias.to(device=dev, dtype=self.current_bias.dtype)
        if n_old > 0:
            self.old_weights.copy_(w[:n_old])
            self.old_bias.copy_(b[:n_old])
        if n_cur > 0:
            self.current_weights.copy_(w[n_old:])
            self.current_bias.copy_(b[n_old:])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.all_weights()
        if w.size(0) == 0:
            raise RuntimeError("ExpandableHead has no classes.")
        h = self.trunk(x)
        if self.head_type == "cosine":
            hn = F.normalize(h, p=2, dim=-1, eps=1e-12)
            wn = F.normalize(w, p=2, dim=-1, eps=1e-12)
            return self.scale * (hn @ wn.T)
        b_parts = [p for p in (self.old_bias, self.current_bias) if p.numel() > 0]
        bias = torch.cat(b_parts, dim=0)
        return h @ w.T + bias

    def metadata(self) -> dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "seen_ids": list(self.seen_ids),
            "old_n": self.old_weights.size(0),
            "cur_n": self.current_weights.size(0),
        }

    def restore_from(self, meta: dict[str, Any], state_dict: dict[str, Any]) -> None:
        dev = self.old_weights.device
        self.in_dim = int(meta["in_dim"])
        self.hidden_dim = int(meta.get("hidden_dim", 0))
        self.dropout = float(meta.get("dropout", 0.0))
        self.feat_dim = self.hidden_dim if self.hidden_dim > 0 else self.in_dim
        self.trunk = self._build_trunk(self.in_dim, self.hidden_dim, self.dropout).to(dev)
        self.seen_ids = [int(i) for i in meta["seen_ids"]]
        self.id_to_slot = {cid: idx for idx, cid in enumerate(self.seen_ids)}
        old_n, cur_n = int(meta["old_n"]), int(meta["cur_n"])
        self.old_weights = nn.Parameter(torch.empty(old_n, self.feat_dim, device=dev))
        self.current_weights = nn.Parameter(torch.empty(cur_n, self.feat_dim, device=dev))
        self.old_bias = nn.Parameter(torch.empty(old_n, device=dev))
        self.current_bias = nn.Parameter(torch.empty(cur_n, device=dev))
        self.load_state_dict(state_dict, strict=True)


class JCLRModel(nn.Module):
    """Flat task-routed JCLR model with frozen BERT, frozen T1 projection, router gq, and head gz."""

    def __init__(self, config: JCLRConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.query_encoder = StableQueryEncoder(
            backbone_name=config.backbone,
            representation_strategy="entity_pair",
            device=config.device,
            local_files_only=config.local_files_only,
            revision=config.backbone_revision,
        )
        self.device = self.query_encoder.target_device
        self.extractor = RepresentationExtractor(self.query_encoder, use_fp16=(config.precision == "fp16"))
        self.prompt_pool = JCLRFlatPromptPool(
            prompt_length=config.prompt_length,
            hidden_size=self.extractor.hidden_size,
            freeze_old=config.freeze_completed_prompts,
        ).to(self.device)
        self.projection = FrozenProjection(
            dq=self.extractor.dq,
            dz=self.extractor.dz,
            pq=config.pq,
            pz=config.pz,
            mode=config.projection_mode,
            seed=config.projection_seed,
            q_mode=config.q_projection_mode,
            z_mode=config.z_projection_mode,
        )
        # On T1 before projection fit, fixed_t1_pca warms up in dz; once frozen it operates strictly in (pq, pz)
        init_q_dim = config.pq if self.projection.frozen else self.extractor.dq
        init_z_dim = config.pz if self.projection.frozen else self.extractor.dz
        self.router = ExpandableHead(
            init_q_dim,
            head_type=config.head_type,
            scale=config.router_scale,
            hidden_dim=config.router_hidden_dim,
            dropout=config.router_dropout,
        ).to(self.device)
        self.classifier = ExpandableHead(init_z_dim, head_type=config.head_type, scale=config.classifier_scale).to(self.device)
        self.class_to_route: dict[int, int] = {}

    def fit_t1_projection(self, q: torch.Tensor, z: torch.Tensor) -> str:
        """Fit T1 PCA projection once and resize heads into (pq, pz) space."""
        self.projection.fit_t1(q, z)
        self.router.reset_dim(self.config.pq)
        self.classifier.reset_dim(self.config.pz)
        self.to(self.device)
        return self.projection.fingerprint

    def expand_for_task(self, task_id: int, class_ids: Sequence[int]) -> None:
        route_id = int(task_id)
        self.prompt_pool.expand_route(route_id)
        self.prompt_pool.set_active_route(route_id)
        if self.config.router_granularity == "task":
            self.router.expand([route_id])
        else:
            self.router.expand(class_ids)
        self.classifier.expand(class_ids)
        for cid in class_ids:
            self.class_to_route[int(cid)] = route_id
        self.seen_route_ids = sorted(set(self.class_to_route.values())) if self.class_to_route else []

    def get_route_ids(self) -> list[int]:
        if self.config.router_granularity == "task":
            return list(self.router.seen_ids)
        return sorted(set(self.class_to_route.values()))

    def build_incidence(self, device: torch.device | str | None = None) -> torch.Tensor:
        route_ids = self.get_route_ids()
        class_ids = self.classifier.seen_ids
        r_index = {rid: idx for idx, rid in enumerate(route_ids)}
        mat = torch.zeros((len(route_ids), len(class_ids)), dtype=torch.float32, device=self.device if device is None else device)
        for col, cid in enumerate(class_ids):
            mat[r_index[self.class_to_route[int(cid)]], col] = 1.0
        return mat

    def aggregate_router_logits(self, raw_router_logits: torch.Tensor, incidence_matrix: torch.Tensor | None = None) -> torch.Tensor:
        """Map task-level [B, R] or relation-level [B, C] router logits to route logits [B, R]."""
        if self.config.router_granularity == "task":
            return raw_router_logits
        A = self.build_incidence(device=raw_router_logits.device) if incidence_matrix is None else incidence_matrix.to(device=raw_router_logits.device)
        # Reorder raw relation logits to match classifier class slot order if needed
        if self.router.seen_ids != self.classifier.seen_ids:
            idx_map = [self.router.id_to_slot[cid] for cid in self.classifier.seen_ids]
            rel_logits = raw_router_logits[:, idx_map]
        else:
            rel_logits = raw_router_logits
        expanded = rel_logits.float().unsqueeze(1).expand(-1, A.size(0), -1)
        masked = expanded.masked_fill(A.unsqueeze(0) <= 0.0, -1e9)
        if self.config.router_granularity == "relation_max":
            return masked.max(dim=-1).values
        return torch.logsumexp(masked, dim=-1)

    @torch.no_grad()
    def predict_cil(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Primary class-incremental inference with unknown task ID and full seen-class argmax."""
        self.eval()
        route_ids = self.get_route_ids()
        q = self.extractor.encode_query(batch)
        a = self.projection.transform_q(q)
        raw_lq = self.router(a)
        logits_q = self.aggregate_router_logits(raw_lq)
        pred_route_slots = logits_q.argmax(dim=-1)
        pred_routes = torch.tensor(
            [route_ids[int(s.item())] for s in pred_route_slots],
            dtype=torch.long,
            device=self.device,
        )
        prompt_batch = self.prompt_pool.get_prompts_batch(pred_routes)
        z = self.extractor.encode_prompted(batch, prompt_batch)
        b = self.projection.transform_z(z)
        logits_z = self.classifier(b)
        pred_class_slots = logits_z.argmax(dim=-1)
        pred_classes = torch.tensor(
            [self.classifier.seen_ids[int(s.item())] for s in pred_class_slots],
            dtype=torch.long,
            device=self.device,
        )
        return {
            "logits_q": logits_q,
            "logits_q_raw": raw_lq,
            "logits_z": logits_z,
            "pred_routes": pred_routes,
            "pred_classes": pred_classes,
        }

    @torch.no_grad()
    def oracle_predict(self, batch: dict[str, Any], true_routes: torch.Tensor) -> dict[str, torch.Tensor]:
        """Separate diagnostic using true task route with identical trained classifier weights."""
        self.eval()
        prompt_batch = self.prompt_pool.get_prompts_batch(true_routes)
        z = self.extractor.encode_prompted(batch, prompt_batch)
        b = self.projection.transform_z(z)
        logits_z = self.classifier(b)
        pred_slots = logits_z.argmax(dim=-1)
        pred_classes = torch.tensor(
            [self.classifier.seen_ids[int(s.item())] for s in pred_slots],
            dtype=torch.long,
            device=self.device,
        )
        return {"logits_z": logits_z, "pred_classes": pred_classes}

    def export_state(self) -> dict[str, Any]:
        return {
            "projection": self.projection.state_dict(),
            "prompt_keys": self.prompt_pool.extra_state(),
            "prompt_pool": self.prompt_pool.state_dict(),
            "router_meta": self.router.metadata(),
            "router_state": self.router.state_dict(),
            "classifier_meta": self.classifier.metadata(),
            "classifier_state": self.classifier.state_dict(),
            "class_to_route": {str(k): int(v) for k, v in self.class_to_route.items()},
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.projection = FrozenProjection.from_state_dict(state["projection"])
        self.prompt_pool.restore_keys(state["prompt_keys"], state["prompt_pool"])
        self.router.restore_from(state["router_meta"], state["router_state"])
        self.classifier.restore_from(state["classifier_meta"], state["classifier_state"])
        self.class_to_route = {int(k): int(v) for k, v in state["class_to_route"].items()}
