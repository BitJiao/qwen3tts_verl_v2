"""ASR-content alignment components for alignment-aware TTS rewards.

The ordinary edit alignment supplies substitution/deletion/insertion counts.
Repeated spans are measured separately with a penalized backward-reset model:
an ordinary Levenshtein path is monotonic, so its backward-jump penalty is
identically zero and must not be used as a repetition reward.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

from recipe.qwen3_tts.segmental_alignment import detect_repeated_segment


@dataclass(frozen=True)
class AlignmentRewardComponents:
    substitutions: int
    deletions: int
    insertions: int
    reference_length: int
    omission_rate: float
    insertion_rate: float
    repeat_detected: bool
    repeat_reset_count: int
    repeat_reset_gain: float
    repeat_penalty: float
    content_penalty: float
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def alignment_reward_components(
    reference: Sequence[Any],
    hypothesis: Sequence[Any],
    *,
    substitutions: int,
    deletions: int,
    insertions: int,
    deletion_weight: float = 1.5,
    insertion_weight: float = 1.5,
    repeat_weight: float = 0.0,
    reset_penalty: float = 1.25,
    reset_min_gain: float = 0.5,
    reset_min_matches: int = 2,
    max_resets: int = 2,
) -> AlignmentRewardComponents:
    """Combine monotonic S/D/I content errors with optional reset evidence."""
    reference_length = len(reference)
    denominator = max(reference_length, 1)
    reset = detect_repeated_segment(
        reference,
        hypothesis,
        reset_penalty=reset_penalty,
        min_gain=reset_min_gain,
        min_reset_matches=reset_min_matches,
        max_resets=max_resets,
    )
    content_penalty = (
        int(substitutions)
        + deletion_weight * int(deletions)
        + insertion_weight * int(insertions)
    ) / denominator
    normalized_reset_gain = max(reset.reset_gain, 0.0) / denominator if reset.detected else 0.0
    repeat_penalty = repeat_weight * normalized_reset_gain
    return AlignmentRewardComponents(
        substitutions=int(substitutions),
        deletions=int(deletions),
        insertions=int(insertions),
        reference_length=reference_length,
        omission_rate=int(deletions) / denominator,
        insertion_rate=int(insertions) / denominator,
        repeat_detected=reset.detected,
        repeat_reset_count=reset.reset_count,
        repeat_reset_gain=reset.reset_gain if reset.detected else 0.0,
        repeat_penalty=repeat_penalty,
        content_penalty=content_penalty,
        score=1.0 - content_penalty - repeat_penalty,
    )
