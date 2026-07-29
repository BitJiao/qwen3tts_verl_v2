"""Bounded structural penalty from rollout-time AEAM sufficient statistics."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


@lru_cache(maxsize=8)
def load_thresholds(path: str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not config.get("heads"):
        raise ValueError(f"AEAM threshold config has no heads: {path}")
    return config


def aeam_soft_penalty(metadata: dict[str, Any], thresholds: dict[str, Any]) -> float:
    """Return a [0, 1] mean hinge penalty across dev-selected AEAM heads."""
    observed = {
        f"{row['layer']}:{row['head']}": row
        for row in metadata.get("heads", [])
    }
    head_penalties: list[float] = []
    for key, limit in thresholds["heads"].items():
        if key not in observed:
            raise ValueError(f"rollout metadata is missing selected AEAM head {key}")
        row = observed[key]
        text_scale = max(float(row["text_tokens"] - 1), 1.0)
        backward = np.clip(
            (float(row["max_backward_jump"]) - float(limit["max_backward_jump"]))
            / max(text_scale - float(limit["max_backward_jump"]), 1.0),
            0.0,
            1.0,
        )
        forward = np.clip(
            (float(row["max_forward_jump"]) - float(limit["max_forward_jump"]))
            / max(text_scale - float(limit["max_forward_jump"]), 1.0),
            0.0,
            1.0,
        )
        coverage = np.clip(
            (float(limit["soft_coverage"]) - float(row["soft_coverage"]))
            / max(float(limit["soft_coverage"]), 0.1),
            0.0,
            1.0,
        )
        endpoint_limit = float(limit["absolute_endpoint_gap"])
        endpoint = np.clip(
            (abs(float(row["endpoint_gap"])) - endpoint_limit)
            / max(1.0 - endpoint_limit, 0.1),
            0.0,
            1.0,
        )
        head_penalties.append(float(np.mean([backward, forward, coverage, endpoint])))
    return float(np.mean(head_penalties))
