"""Read-only batched AEAM capture for rollout-time structural rewards."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

from phase0_attention.aci_metrics import structural_metrics


DEFAULT_AEAM_HEADS = frozenset({(3, 0), (3, 1), (3, 13)})


def parse_selected_heads(value: str | None) -> set[tuple[int, int]]:
    if not value:
        return set(DEFAULT_AEAM_HEADS)
    selected: set[tuple[int, int]] = set()
    for item in value.split(","):
        layer, head = item.strip().split(":", 1)
        selected.add((int(layer), int(head)))
    if not selected:
        raise ValueError("TONE_AEAM_HEADS did not contain any heads")
    return selected


class BatchedAEAMCapture:
    """Retain only selected target-text rows and reduce them after generation.

    Hooks only inspect post-softmax attention and never modify module inputs or
    outputs. Rows remain on the rollout GPU during decoding, then move to CPU in
    one transfer per head.
    """

    def __init__(
        self,
        talker_model: Any,
        *,
        selected_heads: set[tuple[int, int]],
        batch_size: int,
        target_text_span: tuple[int, int],
    ) -> None:
        start, end = target_text_span
        if batch_size <= 0 or start < 0 or end <= start:
            raise ValueError(
                f"invalid AEAM capture dimensions: batch={batch_size}, span={target_text_span}"
            )
        self.talker_model = talker_model
        self.selected_heads = set(selected_heads)
        self.batch_size = batch_size
        self.target_text_span = target_text_span
        self.handles: list[Any] = []
        self.rows: dict[tuple[int, int], list[torch.Tensor]] = defaultdict(list)
        self.prefill_calls = 0

    def _hook(self, layer: int, heads: tuple[int, ...]):
        def capture(_module, _inputs, output) -> None:
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if weights is None:
                raise RuntimeError(
                    "AEAM reward capture requires attn_implementation='eager' and post-softmax weights"
                )
            if weights.ndim != 4:
                raise RuntimeError(f"unexpected attention shape at layer {layer}: {tuple(weights.shape)}")
            if weights.shape[-2] != 1:
                self.prefill_calls += 1
                return
            if weights.shape[0] != self.batch_size:
                raise RuntimeError(
                    f"AEAM rollout batch changed from {self.batch_size} to {weights.shape[0]}"
                )
            start, end = self.target_text_span
            if end > weights.shape[-1]:
                raise RuntimeError(
                    f"target text span {(start, end)} exceeds KV length {weights.shape[-1]}"
                )
            for head in heads:
                raw = weights[:, head, -1, start:end]
                mass = raw.sum(dim=-1, keepdim=True)
                normalized = raw / mass.clamp_min(torch.finfo(raw.dtype).tiny)
                self.rows[(layer, head)].append(normalized.detach().to(torch.float16).clone())

        return capture

    def __enter__(self) -> "BatchedAEAMCapture":
        if self.handles:
            raise RuntimeError("AEAM hooks are already installed")
        by_layer: dict[int, list[int]] = defaultdict(list)
        for layer, head in sorted(self.selected_heads):
            by_layer[layer].append(head)
        for layer, heads in sorted(by_layer.items()):
            decoder_layer = self.talker_model.layers[layer]
            self.handles.append(
                decoder_layer.self_attn.register_forward_hook(self._hook(layer, tuple(heads)))
            )
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def finalize(self, generated_lengths: list[int]) -> list[dict[str, Any]]:
        if len(generated_lengths) != self.batch_size:
            raise ValueError("generated_lengths must match the rollout batch size")
        results = [
            {
                "selected_heads": [f"{layer}:{head}" for layer, head in sorted(self.selected_heads)],
                "heads": [],
            }
            for _ in range(self.batch_size)
        ]
        for (layer, head), captured in sorted(self.rows.items()):
            if not captured:
                continue
            matrix = torch.stack(captured).permute(1, 0, 2).float().cpu().numpy()
            for batch_index, generated_length in enumerate(generated_lengths):
                rows = matrix[batch_index, :generated_length]
                if rows.size == 0:
                    continue
                metrics = structural_metrics(rows)
                results[batch_index]["heads"].append(
                    {"layer": layer, "head": head, **metrics.to_dict()}
                )
        for result in results:
            missing = len(self.selected_heads) - len(result["heads"])
            if missing:
                raise RuntimeError(f"AEAM capture is missing {missing} selected head traces")
        return results
