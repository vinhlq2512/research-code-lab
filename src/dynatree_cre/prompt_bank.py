"""Hierarchical Residual Prompt Bank with strict old-node freeze policy."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from src.dynatree_cre.config import PromptConfig
from src.dynatree_cre.tree import DynamicSemanticTree


class HierarchicalPromptBank(nn.Module):
    """Stores root, cluster, and leaf residual prompts of shape [L, d]."""

    def __init__(
        self,
        prompt_length: int,
        hidden_size: int,
        config: PromptConfig,
    ) -> None:
        super().__init__()
        self.prompt_length = int(prompt_length)
        self.hidden_size = int(hidden_size)
        self.config = config

        if config.use_root_prompt:
            self.root_prompt: nn.Parameter | None = nn.Parameter(
                torch.empty(self.prompt_length, self.hidden_size)
            )
            nn.init.normal_(self.root_prompt, mean=0.0, std=0.02)
        else:
            self.root_prompt = None

        self.cluster_prompts = nn.ParameterDict()
        self.leaf_prompts = nn.ParameterDict()
        drop_p = float(getattr(config, "leaf_prompt_dropout", 0.0))
        self.leaf_dropout: nn.Dropout | None = nn.Dropout(p=drop_p) if drop_p > 0.0 else None
        self.node_created_task: dict[str, int] = {"root": 0}
        self.seen_desc_sum: torch.Tensor | None = None
        self.seen_desc_count: int = 0
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def _apply_leaf_dropout(self, leaf_tensor: torch.Tensor) -> torch.Tensor:
        if self.leaf_dropout is not None and self.training:
            return self.leaf_dropout(leaf_tensor)
        return leaf_tensor

    def _target_leaf_init_norm(self) -> float:
        eta = float(getattr(self.config, "semantic_init_eta", 0.01))
        return eta * math.sqrt(float(self.prompt_length * self.hidden_size))

    def _tile_token_embeddings(self, tokens: torch.Tensor) -> torch.Tensor:
        toks = tokens.detach().to(device="cpu", dtype=torch.float32)
        if toks.ndim != 2 or toks.size(0) == 0 or toks.size(1) != self.hidden_size:
            raise ValueError(f"Expected relation token embeddings [K, {self.hidden_size}], got {tuple(toks.shape)}.")
        k = toks.size(0)
        idx = torch.tensor([i % k for i in range(self.prompt_length)], dtype=torch.long)
        return toks[idx]

    def _init_tensor(
        self,
        tensor: torch.Tensor,
        role: str,
        word_embedding_weight: torch.Tensor | None = None,
    ) -> None:
        if self.config.init_strategy == "zero_leaf" and role == "leaf":
            nn.init.zeros_(tensor)
        elif self.config.init_strategy == "random_norm_matched" and role == "leaf":
            with torch.no_grad():
                g = torch.randn_like(tensor)
                norm = float(g.norm().item())
                if norm <= 1e-12:
                    g.fill_(1.0)
                    norm = float(g.norm().item())
                tensor.copy_(g * (self._target_leaf_init_norm() / norm))
        elif self.config.init_strategy == "embedding_stats" and word_embedding_weight is not None:
            with torch.no_grad():
                std = float(word_embedding_weight.std().clamp(min=1e-4, max=0.05).item())
                scale = std * (0.5 if role == "leaf" else 1.0)
                tensor.normal_(mean=0.0, std=scale)
        else:
            std = 0.01 if role == "leaf" else 0.02
            nn.init.normal_(tensor, mean=0.0, std=std)

    def synchronize_with_tree(
        self,
        tree: DynamicSemanticTree,
        task_id: int,
        word_embedding_weight: torch.Tensor | None = None,
        relation_token_embeddings: dict[int, torch.Tensor] | None = None,
    ) -> list[str]:
        """Allocate prompt parameters only for newly created tree nodes."""
        if self.root_prompt is not None:
            device = self.root_prompt.device
        elif len(self.leaf_prompts) > 0:
            device = next(iter(self.leaf_prompts.values())).device
        elif word_embedding_weight is not None:
            device = word_embedding_weight.device
        else:
            device = self._device_anchor.device
        created_nodes: list[str] = []

        if self.config.use_cluster_prompts:
            for cid in tree.cluster_ids():
                if cid not in self.cluster_prompts:
                    param = nn.Parameter(
                        torch.empty(self.prompt_length, self.hidden_size, device=device)
                    )
                    self._init_tensor(param, role="cluster", word_embedding_weight=word_embedding_weight)
                    self.cluster_prompts[cid] = param
                    self.node_created_task[cid] = int(tree.nodes[cid].created_at_task)
                    created_nodes.append(cid)

        new_leaf_ids = [lid for lid in tree.leaf_ids() if lid not in self.leaf_prompts]
        sem_vectors: dict[str, torch.Tensor] = {}
        if self.config.init_strategy == "semantic_desc" and new_leaf_ids:
            if relation_token_embeddings is None:
                raise ValueError("init_strategy='semantic_desc' requires relation_token_embeddings for new relations.")
            raw_by_lid: dict[str, torch.Tensor] = {}
            for lid in new_leaf_ids:
                rel_id = int(tree.nodes[lid].relation_id)
                if rel_id not in relation_token_embeddings:
                    raise ValueError(f"Missing relation token embeddings for seen relation {rel_id}.")
                raw_t = self._tile_token_embeddings(relation_token_embeddings[rel_id])
                raw_by_lid[lid] = raw_t
                self.seen_desc_sum = raw_t.clone() if self.seen_desc_sum is None else (self.seen_desc_sum + raw_t)
                self.seen_desc_count += 1
            centroid = self.seen_desc_sum / float(self.seen_desc_count)
            target_norm = self._target_leaf_init_norm()
            for lid, raw_t in raw_by_lid.items():
                centered = raw_t - centroid
                c_norm = float(centered.norm().item())
                if c_norm <= 1e-12:
                    g = torch.randn(self.prompt_length, self.hidden_size, dtype=torch.float32)
                    sem_vectors[lid] = g * (target_norm / max(float(g.norm().item()), 1e-12))
                else:
                    sem_vectors[lid] = centered * (target_norm / c_norm)

        for lid in new_leaf_ids:
            param = nn.Parameter(
                torch.empty(self.prompt_length, self.hidden_size, device=device)
            )
            if lid in sem_vectors:
                with torch.no_grad():
                    param.copy_(sem_vectors[lid].to(device=device, dtype=param.dtype))
            else:
                self._init_tensor(param, role="leaf", word_embedding_weight=word_embedding_weight)
            self.leaf_prompts[lid] = param
            self.node_created_task[lid] = int(tree.nodes[lid].created_at_task)
            created_nodes.append(lid)

        return created_nodes

    def apply_freeze_policy(self, task_id: int) -> None:
        """Freeze old root, old clusters, and old leaves strictly by creation task."""
        if self.root_prompt is not None:
            should_freeze_root = (task_id > 0) and self.config.freeze_old_root
            self.root_prompt.requires_grad = not should_freeze_root

        for cid, param in self.cluster_prompts.items():
            created = self.node_created_task.get(cid, 0)
            should_freeze = (created < task_id) and self.config.freeze_old_clusters
            param.requires_grad = not should_freeze

        for lid, param in self.leaf_prompts.items():
            created = self.node_created_task.get(lid, 0)
            should_freeze = (created < task_id) and self.config.freeze_old_leaves
            param.requires_grad = not should_freeze

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return only parameters with requires_grad=True so AdamW weight decay cannot drift old nodes."""
        return [p for p in self.parameters() if p.requires_grad]

    def _resolve_cluster_weight(self, cluster_weight_override: float | None = None) -> float:
        weight = (
            float(self.config.cluster_prompt_weight)
            if cluster_weight_override is None
            else float(cluster_weight_override)
        )
        if not (math.isfinite(weight) and weight >= 0.0):
            raise ValueError(f"cluster_prompt_weight must be finite and >= 0.0, got {weight}.")
        return weight

    def get_effective_prompt(
        self,
        relation_id: int,
        tree: DynamicSemanticTree,
        *,
        cluster_weight_override: float | None = None,
    ) -> torch.Tensor:
        """Compute P_r^effective = P_root + w_c * P_cluster(r) + Delta P_r for a single relation."""
        lid = tree.relation_to_node[int(relation_id)]
        cid = tree.nodes[lid].parent_id
        prompt = self._apply_leaf_dropout(self.leaf_prompts[lid])
        c_weight = self._resolve_cluster_weight(cluster_weight_override)
        if self.config.use_cluster_prompts and cid is not None and cid in self.cluster_prompts:
            if c_weight == 1.0:
                prompt = prompt + self.cluster_prompts[cid]
            elif c_weight != 0.0:
                prompt = prompt + c_weight * self.cluster_prompts[cid]
        if self.config.use_root_prompt and self.root_prompt is not None:
            prompt = prompt + self.root_prompt
        return prompt

    def compose_for_relation_ids(
        self,
        relation_ids: torch.Tensor,
        tree: DynamicSemanticTree,
        *,
        cluster_weight_override: float | None = None,
    ) -> torch.Tensor:
        """Batch-compose independent prompt paths P_r [N, L, d] for a 1D tensor of relation IDs."""
        flat_ids = [int(r) for r in relation_ids.detach().cpu().tolist()]
        leaf_list = [self.leaf_prompts[tree.relation_to_node[r]] for r in flat_ids]
        composed = self._apply_leaf_dropout(torch.stack(leaf_list, dim=0))
        c_weight = self._resolve_cluster_weight(cluster_weight_override)
        if self.config.use_cluster_prompts and c_weight != 0.0:
            c_list = []
            has_any_cluster = False
            for r in flat_ids:
                cid = tree.nodes[tree.relation_to_node[r]].parent_id
                if cid is not None and cid in self.cluster_prompts:
                    c_list.append(self.cluster_prompts[cid])
                    has_any_cluster = True
                else:
                    c_list.append(torch.zeros(self.prompt_length, self.hidden_size, device=composed.device, dtype=composed.dtype))
            if has_any_cluster:
                c_stack = torch.stack(c_list, dim=0)
                composed = composed + (c_stack if c_weight == 1.0 else c_weight * c_stack)
        if self.config.use_root_prompt and self.root_prompt is not None:
            composed = composed + self.root_prompt.unsqueeze(0)
        return composed

    def compose_from_weights(
        self,
        leaf_ids_ordered: list[str],
        leaf_weights: torch.Tensor,
        cluster_ids_ordered: list[str] | None = None,
        cluster_weights: torch.Tensor | None = None,
        *,
        cluster_weight_override: float | None = None,
    ) -> torch.Tensor:
        """Compose [B, L, d] batch prompts: P_root + w_c * sum_v beta_v P_v + sum_r alpha_r Delta P_r."""
        leaf_stack = self._apply_leaf_dropout(torch.stack([self.leaf_prompts[lid] for lid in leaf_ids_ordered], dim=0))
        composed = torch.einsum("br,rld->bld", leaf_weights, leaf_stack)

        c_weight = self._resolve_cluster_weight(cluster_weight_override)
        if (
            self.config.use_cluster_prompts
            and c_weight != 0.0
            and cluster_ids_ordered is not None
            and cluster_weights is not None
            and len(cluster_ids_ordered) > 0
        ):
            cluster_stack = torch.stack(
                [self.cluster_prompts[cid] for cid in cluster_ids_ordered], dim=0
            )
            c_term = torch.einsum("bc,cld->bld", cluster_weights, cluster_stack)
            composed = composed + (c_term if c_weight == 1.0 else c_weight * c_term)

        if self.config.use_root_prompt and self.root_prompt is not None:
            composed = composed + self.root_prompt.unsqueeze(0)

        return composed

    def snapshot_frozen_tensors(self) -> dict[str, torch.Tensor]:
        """Take detached CPU snapshots of all currently frozen prompt tensors."""
        snaps: dict[str, torch.Tensor] = {}
        for name, param in self.named_parameters():
            if not param.requires_grad:
                snaps[name] = param.detach().clone().cpu()
        return snaps

    def persistent_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.parameters()))

    def extra_state(self) -> dict[str, Any]:
        return {
            "node_created_task": dict(self.node_created_task),
            "cluster_keys": sorted(self.cluster_prompts.keys()),
            "leaf_keys": sorted(self.leaf_prompts.keys()),
            "seen_desc_sum": self.seen_desc_sum.tolist() if self.seen_desc_sum is not None else None,
            "seen_desc_count": int(self.seen_desc_count),
        }

    def restore_from_tree_and_state(
        self, tree: DynamicSemanticTree, state_dict: dict[str, Any], extra: dict[str, Any]
    ) -> None:
        """Rebuild ParameterDict keys before loading checkpoint weights."""
        self.node_created_task = dict(extra.get("node_created_task", {"root": 0}))
        desc_sum = extra.get("seen_desc_sum")
        self.seen_desc_sum = torch.tensor(desc_sum, dtype=torch.float32) if desc_sum is not None else None
        self.seen_desc_count = int(extra.get("seen_desc_count", 0))
        dev = self._device_anchor.device
        for cid in extra.get("cluster_keys", tree.cluster_ids()):
            if cid not in self.cluster_prompts:
                self.cluster_prompts[cid] = nn.Parameter(
                    torch.zeros(self.prompt_length, self.hidden_size, device=dev)
                )
        for lid in extra.get("leaf_keys", tree.leaf_ids()):
            if lid not in self.leaf_prompts:
                self.leaf_prompts[lid] = nn.Parameter(
                    torch.zeros(self.prompt_length, self.hidden_size, device=dev)
                )
        self.load_state_dict(state_dict, strict=True)
