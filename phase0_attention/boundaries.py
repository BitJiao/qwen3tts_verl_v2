"""Exact unified-sequence boundaries for Qwen3-TTS Base inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SequenceBoundaries:
    mode: str
    control_prefix: tuple[int, int]
    reference_text: tuple[int, int]
    target_text: tuple[int, int]
    text_eos: tuple[int, int]
    reference_codec_bos: tuple[int, int]
    reference_audio: tuple[int, int]
    target_audio_start: int
    prefill_length: int

    def to_dict(self) -> dict[str, str | int | list[int]]:
        result = asdict(self)
        for key, value in tuple(result.items()):
            if isinstance(value, tuple):
                result[key] = list(value)
        return result


def non_streaming_icl_boundaries(
    *,
    reference_text_tokens: int,
    target_text_tokens: int,
    reference_audio_tokens: int,
    explicit_language: bool,
    has_speaker_embedding: bool = True,
) -> SequenceBoundaries:
    """Boundaries produced by Qwen3TTSForConditionalGeneration.generate.

    All spans are zero-based half-open intervals in the Talker KV sequence.
    ``explicit_language`` is false only for language="Auto". Voice-clone ICL
    normally has a speaker embedding.
    """
    lengths = (reference_text_tokens, target_text_tokens, reference_audio_tokens)
    if any(value < 0 for value in lengths):
        raise ValueError(f"token counts must be non-negative, got {lengths}")

    role_tokens = 3
    control_tokens = 4 if explicit_language else 3
    speaker_tokens = int(has_speaker_embedding)
    codec_pad_and_bos = 2
    # The final codec BOS is not part of the initial role/control construction;
    # it becomes the first item in generate_icl_prompt's reference-codec span.
    prefix_length = role_tokens + control_tokens + speaker_tokens + codec_pad_and_bos - 1

    ref_text_start = prefix_length
    ref_text_end = ref_text_start + reference_text_tokens
    target_text_end = ref_text_end + target_text_tokens
    text_eos_end = target_text_end + 1
    ref_codec_bos_end = text_eos_end + 1
    ref_audio_end = ref_codec_bos_end + reference_audio_tokens
    return SequenceBoundaries(
        mode="non_streaming_icl",
        control_prefix=(0, prefix_length),
        reference_text=(ref_text_start, ref_text_end),
        target_text=(ref_text_end, target_text_end),
        text_eos=(target_text_end, text_eos_end),
        reference_codec_bos=(text_eos_end, ref_codec_bos_end),
        reference_audio=(ref_codec_bos_end, ref_audio_end),
        target_audio_start=ref_audio_end,
        prefill_length=ref_audio_end,
    )
