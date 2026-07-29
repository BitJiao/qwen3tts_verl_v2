"""Small shared helpers for Qwen3-TTS fine-tuning."""

from __future__ import annotations

import torch


def align_sub_talker_targets(
    hidden_states: torch.Tensor,
    codec_ids: torch.Tensor,
    codec_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align hidden state p-1 with the codec target at original position p."""
    target_codec_mask = codec_mask[:, 1:]
    if hidden_states.shape[:2] != target_codec_mask.shape:
        raise ValueError(
            "hidden_states must cover the input sequence without its final token: "
            f"got hidden_states={tuple(hidden_states.shape)}, codec_mask={tuple(codec_mask.shape)}"
        )
    if codec_ids.shape[:2] != codec_mask.shape:
        raise ValueError(
            f"codec_ids and codec_mask must share batch/sequence dimensions: "
            f"got codec_ids={tuple(codec_ids.shape)}, codec_mask={tuple(codec_mask.shape)}"
        )
    return hidden_states[target_codec_mask], codec_ids[:, 1:][target_codec_mask]
