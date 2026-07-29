"""Online per-head CMask injection for Qwen3-TTS eager attention."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from phase0_attention.aci_metrics import aci_cmask


@dataclass
class OnlineAlignmentState:
    """Track one AEAM's argmax or paper-DP alignment online."""

    text_tokens: int
    strategy: str
    dp_costs: np.ndarray | None = None
    centers: list[float] = field(default_factory=list)
    argmax_positions: list[int] = field(default_factory=list)
    alignment_positions: list[int] = field(default_factory=list)
    target_masses: list[float] = field(default_factory=list)
    rows: list[np.ndarray] = field(default_factory=list)
    mask_centers: list[int] = field(default_factory=list)

    def center_for_next_mask(self) -> int:
        if not self.alignment_positions:
            return 0
        return self.alignment_positions[-1]

    def update(self, raw_text_attention: torch.Tensor) -> None:
        values = raw_text_attention.detach().float().cpu().numpy().astype(np.float64, copy=False)
        mass = float(values.sum())
        self.target_masses.append(mass)
        if not np.isfinite(mass) or mass <= 0.0:
            raise RuntimeError("selected AEAM has no finite positive attention mass on target text")
        values = values / mass
        self.rows.append(values.astype(np.float32))
        positions = np.arange(self.text_tokens, dtype=np.float64)
        center = float(values @ positions)
        argmax = int(np.argmax(values))
        self.centers.append(center)
        self.argmax_positions.append(argmax)

        if self.strategy == "argmax":
            aligned = argmax
        elif self.strategy == "dp":
            self.dp_costs = incremental_dp_costs(self.dp_costs, center, self.text_tokens)
            aligned = int(np.argmin(self.dp_costs))
        elif self.strategy == "none":
            aligned = argmax
        else:
            raise ValueError(f"unsupported ACI center strategy: {self.strategy}")
        self.alignment_positions.append(aligned)


def incremental_dp_costs(previous: np.ndarray | None, center: float, text_tokens: int) -> np.ndarray:
    """One online update of paper Eq. 2 with stay/advance-one transitions."""
    if text_tokens <= 0:
        raise ValueError("text_tokens must be positive")
    positions = np.arange(text_tokens, dtype=np.float64)
    emission = (float(center) - positions) ** 2
    if previous is None:
        costs = np.full(text_tokens, np.inf, dtype=np.float64)
        costs[0] = emission[0]
        return costs

    old = np.asarray(previous, dtype=np.float64)
    if old.shape != (text_tokens,):
        raise ValueError("previous DP costs do not match text_tokens")
    costs = np.empty_like(old)
    costs[0] = old[0] + emission[0]
    costs[1:] = np.minimum(old[1:], old[:-1]) + emission[1:]
    return costs


class ACIController:
    """Apply last-row CMask to selected Talker attention heads.

    Every head retains its own alignment trajectory. ``independent`` masks
    around each head's estimate; ``median`` uses the median of their latest
    alignment positions as a shared, robust center. Non-selected heads are
    untouched.
    """

    def __init__(
        self,
        talker_model: Any,
        *,
        selected_heads: set[tuple[int, int]],
        strategy: str,
        rho: int | dict[tuple[int, int], int],
        ensemble: str = "independent",
    ) -> None:
        if strategy not in {"none", "argmax", "dp"}:
            raise ValueError("strategy must be one of: none, argmax, dp")
        if not selected_heads:
            raise ValueError("selected_heads must not be empty")
        if ensemble not in {"independent", "median"}:
            raise ValueError("ensemble must be one of: independent, median")
        if ensemble == "median" and len({layer for layer, _head in selected_heads}) != 1:
            raise ValueError("median ensemble currently requires all selected heads in one layer")
        self.talker_model = talker_model
        self.selected_heads = set(selected_heads)
        self.strategy = strategy
        self.rho = rho
        self.ensemble = ensemble
        self.target_text_span: tuple[int, int] | None = None
        self.states: dict[tuple[int, int], OnlineAlignmentState] = {}
        self.handles: list[Any] = []

        layers = len(talker_model.layers)
        heads = int(talker_model.config.num_attention_heads)
        for layer, head in self.selected_heads:
            if not (0 <= layer < layers and 0 <= head < heads):
                raise ValueError(f"selected head {(layer, head)} is outside model dimensions")
            if self._rho_for((layer, head)) <= 0:
                raise ValueError("rho must be positive")

    def _rho_for(self, key: tuple[int, int]) -> int:
        return int(self.rho[key] if isinstance(self.rho, dict) else self.rho)

    def _mask_center(self, key: tuple[int, int]) -> int:
        if self.ensemble == "independent":
            return self.states[key].center_for_next_mask()
        positions = [state.center_for_next_mask() for state in self.states.values()]
        return int(np.rint(np.median(positions)))

    def reset(self, target_text_span: tuple[int, int]) -> None:
        start, end = target_text_span
        if start < 0 or end <= start:
            raise ValueError(f"invalid target text span: {target_text_span}")
        self.target_text_span = target_text_span
        self.states = {
            key: OnlineAlignmentState(text_tokens=end - start, strategy=self.strategy)
            for key in self.selected_heads
        }

    def _pre_hook(self, layer: int):
        def apply_mask(_module, args, kwargs):
            if self.target_text_span is None or self.strategy == "none":
                return args, kwargs
            layer_heads = sorted(head for selected_layer, head in self.selected_heads if selected_layer == layer)
            if not layer_heads:
                return args, kwargs
            attention_mask = kwargs.get("attention_mask")
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            if attention_mask is None or hidden_states is None:
                raise RuntimeError("ACI requires eager attention with an additive causal mask")
            if hidden_states.shape[0] != 1 or attention_mask.shape[0] != 1:
                raise RuntimeError("ACI currently requires batch size 1")

            start, end = self.target_text_span
            if end > attention_mask.shape[-1]:
                return args, kwargs
            num_heads = int(self.talker_model.config.num_attention_heads)
            if attention_mask.shape[1] == 1:
                constrained = attention_mask.expand(-1, num_heads, -1, -1).clone()
            elif attention_mask.shape[1] == num_heads:
                constrained = attention_mask.clone()
            else:
                raise RuntimeError(f"unexpected attention mask shape: {tuple(attention_mask.shape)}")

            negative = torch.finfo(constrained.dtype).min
            for head in layer_heads:
                key = (layer, head)
                state = self.states[key]
                center = self._mask_center(key)
                state.mask_centers.append(center)
                allowed = torch.as_tensor(
                    aci_cmask(center, end - start, self._rho_for(key)),
                    dtype=torch.bool,
                    device=constrained.device,
                )
                text_mask = constrained[0, head, -1, start:end]
                constrained[0, head, -1, start:end] = text_mask.masked_fill(~allowed, negative)
            kwargs["attention_mask"] = constrained
            return args, kwargs

        return apply_mask

    def _post_hook(self, layer: int):
        def update_state(_module, _inputs, output) -> None:
            if self.target_text_span is None:
                return
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if weights is None or weights.ndim != 4:
                raise RuntimeError("ACI requires post-softmax eager attention weights")
            start, end = self.target_text_span
            if end > weights.shape[-1]:
                return
            for selected_layer, head in self.selected_heads:
                if selected_layer == layer:
                    self.states[(layer, head)].update(weights[0, head, -1, start:end])

        return update_state

    def __enter__(self) -> "ACIController":
        if self.handles:
            raise RuntimeError("ACI hooks are already installed")
        selected_layers = sorted({layer for layer, _head in self.selected_heads})
        for layer in selected_layers:
            module = self.talker_model.layers[layer].self_attn
            self.handles.append(
                module.register_forward_pre_hook(self._pre_hook(layer), with_kwargs=True)
            )
            self.handles.append(module.register_forward_hook(self._post_hook(layer)))
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def records(self) -> list[dict[str, Any]]:
        rows = []
        for (layer, head), state in sorted(self.states.items()):
            rows.append(
                {
                    "layer": layer,
                    "head": head,
                    "strategy": self.strategy,
                    "ensemble": self.ensemble,
                    "rho": self._rho_for((layer, head)),
                    "rows": len(state.centers),
                    "centers": state.centers,
                    "argmax_positions": state.argmax_positions,
                    "alignment_positions": state.alignment_positions,
                    "mask_centers": state.mask_centers,
                    "target_text_attention_mass_mean": float(np.mean(state.target_masses)),
                }
            )
        return rows

    def matrices(self) -> dict[tuple[int, int], np.ndarray]:
        return {
            key: np.stack(state.rows)
            for key, state in self.states.items()
            if state.rows
        }
