"""Segmental monotonic alignment with penalized backward reset transitions.

This detector is intentionally separate from the training reward. A standard
Levenshtein path is monotonic and cannot expose repetition via backward jumps;
the extra reset state makes that hypothesis explicit and measurable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class ResetAlignmentResult:
    detected: bool
    monotonic_cost: float
    reset_cost: float
    reset_gain: float
    reset_count: int
    longest_reset_match_run: int
    reference_positions: tuple[int, ...]
    reset_hypothesis_indices: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _matches(reference_token: Any, hypothesis_token: Any) -> bool:
    if isinstance(reference_token, (set, frozenset)) and isinstance(hypothesis_token, (set, frozenset)):
        return not reference_token.isdisjoint(hypothesis_token)
    return reference_token == hypothesis_token


def _emission(reference_token: Any, hypothesis_token: Any, substitution_cost: float) -> float:
    return 0.0 if _matches(reference_token, hypothesis_token) else substitution_cost


def _align_with_resets(
    reference: Sequence[Any],
    hypothesis: Sequence[Any],
    *,
    max_resets: int,
    reset_penalty: float,
    substitution_cost: float,
    insertion_cost: float,
    deletion_cost: float,
) -> tuple[float, tuple[int, ...], tuple[int, ...], int]:
    ref_len, hyp_len = len(reference), len(hypothesis)
    if ref_len == 0 or hyp_len == 0:
        return float(deletion_cost * ref_len + insertion_cost * hyp_len), (), (), 0

    costs = np.full((hyp_len, ref_len, max_resets + 1), np.inf, dtype=np.float64)
    back_ref = np.full((hyp_len, ref_len, max_resets + 1), -1, dtype=np.int32)
    back_reset = np.full((hyp_len, ref_len, max_resets + 1), -1, dtype=np.int16)
    used_reset = np.zeros((hyp_len, ref_len, max_resets + 1), dtype=bool)

    for ref_index in range(ref_len):
        costs[0, ref_index, 0] = (
            deletion_cost * ref_index
            + _emission(reference[ref_index], hypothesis[0], substitution_cost)
        )

    for hyp_index in range(1, hyp_len):
        for ref_index in range(ref_len):
            emission = _emission(reference[ref_index], hypothesis[hyp_index], substitution_cost)
            for resets in range(max_resets + 1):
                best = np.inf
                best_ref = -1
                best_resets = -1
                reset_transition = False
                for previous_ref in range(ref_len):
                    if ref_index > previous_ref:
                        transition = deletion_cost * (ref_index - previous_ref - 1) + emission
                        previous_resets = resets
                        is_reset = False
                    elif ref_index == previous_ref:
                        transition = insertion_cost
                        previous_resets = resets
                        is_reset = False
                    elif resets > 0:
                        transition = reset_penalty + emission
                        previous_resets = resets - 1
                        is_reset = True
                    else:
                        continue
                    candidate = costs[hyp_index - 1, previous_ref, previous_resets] + transition
                    if candidate < best:
                        best = candidate
                        best_ref = previous_ref
                        best_resets = previous_resets
                        reset_transition = is_reset
                costs[hyp_index, ref_index, resets] = best
                back_ref[hyp_index, ref_index, resets] = best_ref
                back_reset[hyp_index, ref_index, resets] = best_resets
                used_reset[hyp_index, ref_index, resets] = reset_transition

    final_cost = np.inf
    final_ref = final_resets = -1
    for ref_index in range(ref_len):
        end_deletions = deletion_cost * (ref_len - ref_index - 1)
        for resets in range(max_resets + 1):
            candidate = costs[-1, ref_index, resets] + end_deletions
            if candidate < final_cost:
                final_cost = candidate
                final_ref = ref_index
                final_resets = resets

    positions = [final_ref]
    reset_indices: list[int] = []
    ref_index, resets = final_ref, final_resets
    for hyp_index in range(hyp_len - 1, 0, -1):
        if used_reset[hyp_index, ref_index, resets]:
            reset_indices.append(hyp_index)
        previous_ref = int(back_ref[hyp_index, ref_index, resets])
        previous_resets = int(back_reset[hyp_index, ref_index, resets])
        positions.append(previous_ref)
        ref_index, resets = previous_ref, previous_resets
    positions.reverse()
    reset_indices.reverse()

    longest_run = 0
    for reset_index in reset_indices:
        run = 0
        previous = positions[reset_index - 1]
        for hyp_index in range(reset_index, hyp_len):
            current = positions[hyp_index]
            if hyp_index > reset_index and current not in {previous, previous + 1}:
                break
            if not _matches(reference[current], hypothesis[hyp_index]):
                break
            run += 1
            previous = current
        longest_run = max(longest_run, run)
    return float(final_cost), tuple(positions), tuple(reset_indices), longest_run


def detect_repeated_segment(
    reference: Sequence[Any],
    hypothesis: Sequence[Any],
    *,
    reset_penalty: float = 1.25,
    min_gain: float = 0.5,
    min_reset_matches: int = 2,
    max_resets: int = 2,
    substitution_cost: float = 1.0,
    insertion_cost: float = 1.0,
    deletion_cost: float = 1.0,
) -> ResetAlignmentResult:
    """Detect repeated spans only when a paid backward reset clearly helps."""
    monotonic_cost, _path, _resets, _run = _align_with_resets(
        reference,
        hypothesis,
        max_resets=0,
        reset_penalty=reset_penalty,
        substitution_cost=substitution_cost,
        insertion_cost=insertion_cost,
        deletion_cost=deletion_cost,
    )
    reset_cost, path, reset_indices, longest_run = _align_with_resets(
        reference,
        hypothesis,
        max_resets=max_resets,
        reset_penalty=reset_penalty,
        substitution_cost=substitution_cost,
        insertion_cost=insertion_cost,
        deletion_cost=deletion_cost,
    )
    gain = monotonic_cost - reset_cost
    detected = bool(reset_indices and gain >= min_gain and longest_run >= min_reset_matches)
    return ResetAlignmentResult(
        detected=detected,
        monotonic_cost=monotonic_cost,
        reset_cost=reset_cost,
        reset_gain=float(gain),
        reset_count=len(reset_indices) if detected else 0,
        longest_reset_match_run=longest_run if detected else 0,
        reference_positions=path,
        reset_hypothesis_indices=reset_indices if detected else (),
    )


def structural_content_score(
    *,
    substitutions: int,
    deletions: int,
    insertions: int,
    reference_length: int,
    repeat_reset_gain: float = 0.0,
    deletion_weight: float = 1.5,
    insertion_weight: float = 1.5,
    repeat_weight: float = 1.0,
) -> float:
    """Length-normalized evaluation score used by reward-ordering tests."""
    denominator = max(int(reference_length), 1)
    penalty = (
        substitutions
        + deletion_weight * deletions
        + insertion_weight * insertions
        + repeat_weight * max(float(repeat_reset_gain), 0.0)
    ) / denominator
    return 1.0 - penalty

