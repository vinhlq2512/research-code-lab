"""CPU-side statistical memory bank enforcing zero raw/instance storage & schema integrity."""

from __future__ import annotations

import json
from typing import Any

from src.dynatree_cre.jclr.statistics import JointClassStats

FORBIDDEN_PAYLOAD_KEYS = frozenset(
    {"samples", "features", "tokens", "input_ids", "raw_text", "residuals", "logits", "sample_ids"}
)


class StatisticalMemoryBank:
    """Stores per-class aggregate moments strictly on CPU with byte accounting."""

    SCHEMA_VERSION = "jclr_stats_v1"

    def __init__(
        self,
        *,
        projection_fingerprint: str,
        extraction_policy: str = "assigned_route_frozen",
    ) -> None:
        self.projection_fingerprint = str(projection_fingerprint)
        self.extraction_policy = str(extraction_policy)
        self._classes: dict[int, JointClassStats] = {}

    def insert(self, stats: JointClassStats, *, allow_overwrite_for_transport: bool = False) -> None:
        cid = int(stats.class_id)
        if cid in self._classes and not allow_overwrite_for_transport:
            raise ValueError(f"Class {cid} stats already exist; overwrite forbidden without versioned transport.")
        self._classes[cid] = stats

    def get(self, class_id: int) -> JointClassStats:
        cid = int(class_id)
        if cid not in self._classes:
            raise KeyError(f"Class {cid} missing from StatisticalMemoryBank.")
        return self._classes[cid]

    def seen_class_ids(self) -> list[int]:
        return sorted(self._classes.keys())

    def class_to_route_map(self) -> dict[int, int]:
        return {cid: self._classes[cid].route_id for cid in self.seen_class_ids()}

    def byte_accounting(self) -> dict[str, int]:
        """Return both allocated storage bytes and unique non-redundant information-bearing bytes."""
        allocated = 0
        info_joint = 0
        info_indep = 0
        info_diag = 0
        seen_routes: dict[int, tuple[int, int]] = {}
        for st in self._classes.values():
            p = st.pq + st.pz
            # Minimal reconstructible representation: mu_a, mu_b, lower triangle of symmetric K_eff (fp32 = 4B)
            allocated += (st.mu_a.numel() + st.mu_b.numel() + st.k_eff.numel()) * 4
            info_joint += (p + (p * (p + 1)) // 2) * 4
            info_indep += (p + (st.pq * (st.pq + 1)) // 2 + (st.pz * (st.pz + 1)) // 2) * 4
            info_diag += (2 * p) * 4
            seen_routes[st.route_id] = (st.pq, st.pz)
        info_pooled = sum(
            ((pq + pz) * len([c for c in self._classes.values() if c.route_id == rid]) + (pq * (pq + 1)) // 2 + (pz * (pz + 1)) // 2) * 4
            for rid, (pq, pz) in seen_routes.items()
        )
        meta = len(
            json.dumps(
                {
                    "schema": self.SCHEMA_VERSION,
                    "fp": self.projection_fingerprint,
                    "classes": self.seen_class_ids(),
                }
            ).encode("utf-8")
        )
        return {
            "allocated_bytes": int(allocated + meta),
            "information_bearing_bytes": int(info_joint),
            "independent_marginal_info_bytes": int(info_indep),
            "diagonal_info_bytes": int(info_diag),
            "task_pooled_info_bytes": int(info_pooled),
            "metadata_bytes": int(meta),
        }

    def state_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "projection_fingerprint": self.projection_fingerprint,
            "extraction_policy": self.extraction_policy,
            "classes": {str(cid): self._classes[cid].to_state_dict() for cid in self.seen_class_ids()},
        }
        overlap = FORBIDDEN_PAYLOAD_KEYS & set(payload.keys())
        if overlap:
            raise AssertionError(f"Forbidden memory keys in state_dict: {sorted(overlap)}")
        return payload

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError(f"Incompatible StatisticalMemoryBank schema: {state.get('schema_version')}")
        if state.get("projection_fingerprint") != self.projection_fingerprint:
            raise ValueError("Projection fingerprint mismatch when loading StatisticalMemoryBank.")
        overlap = FORBIDDEN_PAYLOAD_KEYS & set(state.keys())
        if overlap:
            raise ValueError(f"Forbidden payload keys detected: {sorted(overlap)}")
        self._classes = {int(k): JointClassStats.from_state_dict(v) for k, v in state["classes"].items()}
