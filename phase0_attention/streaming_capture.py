"""Passive, streaming capture of Talker attention sufficient statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .aci_metrics import structural_metrics, structural_metrics_from_trace


@dataclass
class _HeadTrace:
    text_tokens: int
    keep_rows: bool = False
    centers: list[float] = field(default_factory=list)
    entropies: list[float] = field(default_factory=list)
    argmax_visited: np.ndarray = field(init=False)
    column_maxima: np.ndarray = field(init=False)
    target_mass: list[float] = field(default_factory=list)
    rows: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.argmax_visited = np.zeros(self.text_tokens, dtype=bool)
        self.column_maxima = np.zeros(self.text_tokens, dtype=np.float64)

    def update(self, row: torch.Tensor) -> None:
        values = row.detach().float().cpu().numpy().astype(np.float64, copy=False)
        total = float(values.sum())
        self.target_mass.append(total)
        if not np.isfinite(total) or total <= 0.0:
            return
        values = values / total
        if self.keep_rows:
            self.rows.append(values.astype(np.float32))
        positions = np.arange(self.text_tokens, dtype=np.float64)
        self.centers.append(float(values @ positions))
        self.entropies.append(float(-np.sum(values * np.log(np.maximum(values, np.finfo(np.float64).tiny)))))
        argmax = int(np.argmax(values))
        self.argmax_visited[argmax] = True
        self.column_maxima = np.maximum(self.column_maxima, values)


class StreamingAttentionCapture:
    """Attach read-only hooks to all main Talker attention modules.

    Prefill maps are ignored. During autoregressive decoding each hook receives
    one query row; only the target-text key span is normalized and reduced to
    sufficient statistics immediately.
    """

    def __init__(
        self,
        talker_model: Any,
        selected_heads: set[tuple[int, int]] | None = None,
        *,
        capture_selected_only: bool = False,
    ):
        self.talker_model = talker_model
        self.handles: list[Any] = []
        self.target_text_span: tuple[int, int] | None = None
        self.traces: dict[tuple[int, int], _HeadTrace] = {}
        self.prefill_calls = 0
        self.decode_calls = 0
        self.selected_heads = selected_heads or set()
        self.capture_selected_only = capture_selected_only
        if capture_selected_only and not self.selected_heads:
            raise ValueError("capture_selected_only requires selected_heads")

    def reset(self, target_text_span: tuple[int, int]) -> None:
        start, end = target_text_span
        if start < 0 or end <= start:
            raise ValueError(f"invalid target text span: {target_text_span}")
        self.target_text_span = target_text_span
        self.traces.clear()
        self.prefill_calls = 0
        self.decode_calls = 0

    def _hook(self, layer: int):
        def capture(_module, _inputs, output) -> None:
            if self.target_text_span is None:
                return
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if weights is None:
                raise RuntimeError("attention weights unavailable; Qwen3-TTS capture requires attn_implementation='eager'")
            if weights.ndim != 4:
                raise RuntimeError(f"unexpected attention shape at layer {layer}: {tuple(weights.shape)}")
            if weights.shape[0] != 1:
                raise RuntimeError("Phase-0 streaming capture currently requires batch size 1")
            if weights.shape[-2] != 1:
                self.prefill_calls += 1
                return

            start, end = self.target_text_span
            if end > weights.shape[-1]:
                raise RuntimeError(
                    f"target text span {(start, end)} exceeds KV length {weights.shape[-1]} at layer {layer}"
                )
            self.decode_calls += 1
            selected = weights[0, :, -1, start:end]
            for head in range(selected.shape[0]):
                key = (layer, head)
                if self.capture_selected_only and key not in self.selected_heads:
                    continue
                trace = self.traces.setdefault(
                    key, _HeadTrace(end - start, keep_rows=key in self.selected_heads)
                )
                trace.update(selected[head])

        return capture

    def __enter__(self) -> "StreamingAttentionCapture":
        if self.handles:
            raise RuntimeError("capture hooks are already installed")
        for layer, decoder_layer in enumerate(self.talker_model.layers):
            self.handles.append(decoder_layer.self_attn.register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def finalize(self, reference_alignment: np.ndarray | None = None) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for (layer, head), trace in sorted(self.traces.items()):
            if not trace.centers:
                continue
            metrics = structural_metrics_from_trace(
                centers=np.asarray(trace.centers),
                row_entropies=np.asarray(trace.entropies),
                argmax_visited=trace.argmax_visited,
                column_maxima=trace.column_maxima,
                reference_alignment=reference_alignment,
            )
            records.append(
                {
                    "layer": layer,
                    "head": head,
                    **metrics.to_dict(),
                    "target_text_attention_mass_mean": float(np.mean(trace.target_mass)),
                    "target_text_attention_mass_min": float(np.min(trace.target_mass)),
                    "centers": trace.centers,
                }
            )
        return records

    def selected_matrices(self) -> dict[tuple[int, int], np.ndarray]:
        return {
            key: np.stack(trace.rows)
            for key, trace in self.traces.items()
            if trace.keep_rows and trace.rows
        }


class TeacherForcedAttentionCapture:
    """Reduce full teacher-forced query=target-audio/key=target-text maps per layer."""

    def __init__(
        self,
        talker_model: Any,
        target_audio_span: tuple[int, int],
        target_text_span: tuple[int, int],
        *,
        save_centers: bool = True,
        selected_heads: set[tuple[int, int]] | None = None,
    ):
        self.talker_model = talker_model
        self.target_audio_span = target_audio_span
        self.target_text_span = target_text_span
        self.save_centers = save_centers
        self.selected_heads = selected_heads or set()
        self.handles: list[Any] = []
        self.records: list[dict[str, Any]] = []
        self.matrices: dict[tuple[int, int], np.ndarray] = {}

    def _hook(self, layer: int):
        def capture(_module, _inputs, output) -> None:
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if weights is None:
                raise RuntimeError("teacher-forced capture requires attn_implementation='eager'")
            query_start, query_end = self.target_audio_span
            key_start, key_end = self.target_text_span
            if query_end > weights.shape[-2] or key_end > weights.shape[-1]:
                raise RuntimeError(
                    f"requested query/key spans exceed attention shape at layer {layer}: {tuple(weights.shape)}"
                )
            cropped = weights[0, :, query_start:query_end, key_start:key_end].detach().float().cpu().numpy()
            for head, raw_matrix in enumerate(cropped):
                masses = raw_matrix.sum(axis=1)
                if not np.all(np.isfinite(masses)) or np.any(masses <= 0.0):
                    continue
                matrix = raw_matrix / masses[:, None]
                metrics = structural_metrics(matrix)
                record = {
                    "layer": layer,
                    "head": head,
                    **metrics.to_dict(),
                    "target_text_attention_mass_mean": float(masses.mean()),
                    "target_text_attention_mass_min": float(masses.min()),
                }
                if self.save_centers:
                    record["centers"] = (matrix @ np.arange(matrix.shape[1], dtype=np.float64)).tolist()
                self.records.append(record)
                if (layer, head) in self.selected_heads:
                    self.matrices[(layer, head)] = matrix.astype(np.float32)

        return capture

    def __enter__(self) -> "TeacherForcedAttentionCapture":
        for layer, decoder_layer in enumerate(self.talker_model.layers):
            self.handles.append(decoder_layer.self_attn.register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
