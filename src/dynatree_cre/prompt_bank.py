"""Hierarchical Residual Prompt Bank with strict old-node freeze policy."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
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
        self.relation_parent_mixtures: dict[int, list[tuple[str, float]]] = {}
        self.relation_parent_mixture_version: int = 0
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

        self._update_parent_mixtures(tree)
        return created_nodes

    @staticmethod
    def _safe_np_cosine(a: np.ndarray | None, b: np.ndarray | None) -> float:
        if a is None or b is None:
            return 0.0
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _compute_relation_parent_mixture(
        self, rel_id: int, tree: DynamicSemanticTree
    ) -> list[tuple[str, float]]:
        if not self.config.use_cluster_prompts:
            return []
        lid = tree.relation_to_node[int(rel_id)]
        hard_cid = tree.nodes[lid].parent_id
        cand_cids = [cid for cid in tree.cluster_ids() if cid in self.cluster_prompts]
        if not cand_cids:
            return []
        mode = str(getattr(self.config, "cluster_parent_mode", "hard"))
        top_k = max(1, int(getattr(self.config, "cluster_parent_top_k", 1)))
        if mode == "hard" or top_k <= 1:
            return [(hard_cid, 1.0)] if (hard_cid is not None and hard_cid in self.cluster_prompts) else []

        leaf_proto = tree.nodes[lid].prototype
        sims = {cid: self._safe_np_cosine(leaf_proto, tree.nodes[cid].prototype) for cid in cand_cids}
        selected: list[str] = []
        if hard_cid is not None and hard_cid in cand_cids:
            selected.append(hard_cid)
        others = [cid for cid in cand_cids if cid != hard_cid]
        others.sort(key=lambda c: (-sims[c], c))
        k_cap = min(top_k, len(cand_cids))
        selected.extend(others[: max(0, k_cap - len(selected))])

        if mode == "top_k_uniform" or leaf_proto is None:
            w = 1.0 / float(len(selected))
            return [(cid, w) for cid in selected]

        tau = max(1e-6, float(getattr(self.config, "cluster_parent_temperature", 0.2)))
        logits = [sims[cid] / tau for cid in selected]
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        denom = max(sum(exps), 1e-12)
        return [(cid, float(e / denom)) for cid, e in zip(selected, exps)]

    def _update_parent_mixtures(self, tree: DynamicSemanticTree) -> None:
        mode = str(getattr(self.config, "cluster_parent_mode", "hard"))
        if mode == "hard" or not self.config.use_cluster_prompts:
            return
        freeze_old = bool(getattr(self.config, "freeze_old_parent_mixtures", True))
        changed = False
        for rel_id in tree.seen_relation_ids():
            rid = int(rel_id)
            if freeze_old and rid in self.relation_parent_mixtures:
                continue
            new_mix = self._compute_relation_parent_mixture(rid, tree)
            if self.relation_parent_mixtures.get(rid) != new_mix:
                self.relation_parent_mixtures[rid] = new_mix
                changed = True
        if changed:
            self.relation_parent_mixture_version += 1

    def get_relation_parent_mixture(
        self, relation_id: int, tree: DynamicSemanticTree
    ) -> list[tuple[str, float]]:
        rid = int(relation_id)
        mode = str(getattr(self.config, "cluster_parent_mode", "hard"))
        if mode != "hard" and rid in self.relation_parent_mixtures:
            return list(self.relation_parent_mixtures[rid])
        if not self.config.use_cluster_prompts:
            return []
        cid = tree.nodes[tree.relation_to_node[rid]].parent_id
        return [(cid, 1.0)] if (cid is not None and cid in self.cluster_prompts) else []

    def get_cluster_prompt_for_relation(
        self,
        relation_id: int,
        tree: DynamicSemanticTree,
    ) -> torch.Tensor | None:
        mix = self.get_relation_parent_mixture(relation_id, tree)
        if not mix:
            return None
        if len(mix) == 1 and abs(mix[0][1] - 1.0) < 1e-12:
            return self.cluster_prompts[mix[0][0]]
        acc: torch.Tensor | None = None
        for cid, weight in mix:
            term = self.cluster_prompts[cid] if abs(weight - 1.0) < 1e-12 else (float(weight) * self.cluster_prompts[cid])
            acc = term if acc is None else (acc + term)
        return acc

    def parent_mixture_stats(self, tree: DynamicSemanticTree) -> dict[str, Any]:
        mode = str(getattr(self.config, "cluster_parent_mode", "hard"))
        seen = tree.seen_relation_ids()
        counts: list[int] = []
        top1_weights: list[float] = []
        entropies: list[float] = []
        for rel_id in seen:
            mix = self.get_relation_parent_mixture(int(rel_id), tree)
            if not mix:
                continue
            counts.append(len(mix))
            weights = [float(w) for _, w in mix]
            top1_weights.append(max(weights))
            entropies.append(-sum(w * math.log(max(w, 1e-12)) for w in weights))
        meta_bytes = (
            len(json.dumps(self.relation_parent_mixtures, sort_keys=True).encode("utf-8"))
            if self.relation_parent_mixtures
            else 0
        )
        return {
            "mode": mode,
            "top_k": int(getattr(self.config, "cluster_parent_top_k", 1)),
            "temperature": float(getattr(self.config, "cluster_parent_temperature", 0.2)),
            "freeze_old": bool(getattr(self.config, "freeze_old_parent_mixtures", True)),
            "version": int(self.relation_parent_mixture_version),
            "num_relations_with_mixture": len(self.relation_parent_mixtures),
            "mean_active_parents": float(sum(counts) / len(counts)) if counts else 0.0,
            "max_active_parents": int(max(counts)) if counts else 0,
            "mean_top1_weight": float(sum(top1_weights) / len(top1_weights)) if top1_weights else 0.0,
            "mean_entropy": float(sum(entropies) / len(entropies)) if entropies else 0.0,
            "mixture_metadata_bytes": int(meta_bytes),
        }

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
        """Compute P_r^effective = P_root + w_c * sum_k alpha_{r,k} P_cluster(k) + Delta P_r."""
        lid = tree.relation_to_node[int(relation_id)]
        prompt = self._apply_leaf_dropout(self.leaf_prompts[lid])
        c_weight = self._resolve_cluster_weight(cluster_weight_override)
        if self.config.use_cluster_prompts and c_weight != 0.0:
            c_tensor = self.get_cluster_prompt_for_relation(int(relation_id), tree)
            if c_tensor is not None:
                if c_weight == 1.0:
                    prompt = prompt + c_tensor
                else:
                    prompt = prompt + c_weight * c_tensor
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
                c_tensor = self.get_cluster_prompt_for_relation(r, tree)
                if c_tensor is not None:
                    c_list.append(c_tensor)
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
            "relation_parent_mixtures": {
                str(rid): [[cid, float(w)] for cid, w in mix]
                for rid, mix in self.relation_parent_mixtures.items()
            },
            "relation_parent_mixture_version": int(self.relation_parent_mixture_version),
        }

    def restore_from_tree_and_state(
        self, tree: DynamicSemanticTree, state_dict: dict[str, Any], extra: dict[str, Any]
    ) -> None:
        """Rebuild ParameterDict keys before loading checkpoint weights."""
        self.node_created_task = dict(extra.get("node_created_task", {"root": 0}))
        desc_sum = extra.get("seen_desc_sum")
        self.seen_desc_sum = torch.tensor(desc_sum, dtype=torch.float32) if desc_sum is not None else None
        self.seen_desc_count = int(extra.get("seen_desc_count", 0))
        raw_mix = extra.get("relation_parent_mixtures", {}) or {}
        self.relation_parent_mixtures = {
            int(rid): [(str(cid), float(w)) for cid, w in mix]
            for rid, mix in raw_mix.items()
        }
        self.relation_parent_mixture_version = int(extra.get("relation_parent_mixture_version", 0))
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
