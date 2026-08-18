"""Deterministic sequence-structure annotations and scalar reward components."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from recipe.qwen3_tts import wer_sim_reward


STRUCTURE_VERSION = "adjacent_repeat_v1"


@dataclass(frozen=True)
class StructureComponents:
    count_error: float
    eos_error: float
    trailing_deletions: int
    trailing_insertions: int


def normalized_characters(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", str(text or "")))


def _count_nonoverlapping(sequence: Sequence[str], unit: Sequence[str]) -> int:
    if not unit:
        return 0
    count = 0
    index = 0
    width = len(unit)
    while index + width <= len(sequence):
        if tuple(sequence[index : index + width]) == tuple(unit):
            count += 1
            index += width
        else:
            index += 1
    return count


def adjacent_repeat_runs(text: str, max_unit_size: int = 16) -> list[dict]:
    """Return non-overlapping maximal adjacent repeats using the shortest tied unit."""
    characters = normalized_characters(text)
    runs: list[dict] = []
    index = 0
    while index < len(characters):
        candidates: list[tuple[int, int, int, tuple[str, ...]]] = []
        max_width = min(max_unit_size, (len(characters) - index) // 2)
        for width in range(1, max_width + 1):
            unit = characters[index : index + width]
            count = 1
            while (
                index + (count + 1) * width <= len(characters)
                and characters[index + count * width : index + (count + 1) * width] == unit
            ):
                count += 1
            if count >= 2:
                candidates.append((count * width, -width, count, unit))
        if not candidates:
            index += 1
            continue

        span, negative_width, count, unit = max(candidates)
        width = -negative_width
        unit_text = "".join(unit)
        unit_tone3 = [next(iter(value)) for value in wer_sim_reward._pinyin_tokens(unit_text)]
        runs.append(
            {
                "start": index,
                "end": index + span,
                "unit": unit_text,
                "unit_size": width,
                "unit_tone3": unit_tone3,
                "target_adjacent_count": count,
                "target_total_occurrences": _count_nonoverlapping(characters, unit),
            }
        )
        index += span
    return runs


def annotate_sequence_structure(text: str, eos_anchor_size: int = 4) -> dict:
    target = wer_sim_reward._pinyin_tokens(text)
    target_tone3 = [next(iter(value)) for value in target]
    return {
        "version": STRUCTURE_VERSION,
        "target_token_count": len(target_tone3),
        "repeat_runs": adjacent_repeat_runs(text),
        "eos_anchor_tone3": target_tone3[-eos_anchor_size:],
    }


def _minimum_edit_operations(reference, hypothesis) -> list[str]:
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    costs = [[0] * cols for _ in range(rows)]
    delays = [[0] * cols for _ in range(rows)]
    operations = [[""] * cols for _ in range(rows)]
    for row in range(1, rows):
        costs[row][0], operations[row][0] = row, "D"
    for col in range(1, cols):
        costs[0][col], operations[0][col] = col, "I"
    for row in range(1, rows):
        for col in range(1, cols):
            substitution = reference[row - 1].isdisjoint(hypothesis[col - 1])
            candidates = (
                (
                    costs[row - 1][col - 1] + int(substitution),
                    delays[row - 1][col - 1] + col - 1,
                    0,
                    "S" if substitution else "M",
                ),
                (costs[row - 1][col] + 1, delays[row - 1][col], 1, "D"),
                (costs[row][col - 1] + 1, delays[row][col - 1], 2, "I"),
            )
            costs[row][col], delays[row][col], _, operations[row][col] = min(candidates)

    reversed_operations: list[str] = []
    row, col = len(reference), len(hypothesis)
    while row or col:
        operation = operations[row][col]
        reversed_operations.append(operation)
        if operation in {"M", "S"}:
            row -= 1
            col -= 1
        elif operation == "D":
            row -= 1
        elif operation == "I":
            col -= 1
        else:
            raise RuntimeError(f"invalid edit backtrace at ({row}, {col})")
    return list(reversed(reversed_operations))


def structure_components(
    structure: dict | None,
    reference: tuple[frozenset[str], ...],
    hypothesis: tuple[frozenset[str], ...],
) -> StructureComponents:
    reference_length = max(len(reference), 1)
    count_cost = 0
    for run in (structure or {}).get("repeat_runs", []):
        unit = tuple(str(value) for value in run.get("unit_tone3", []))
        if not unit:
            continue
        hypothesis_values = tuple(next(iter(value)) for value in hypothesis)
        actual = _count_nonoverlapping(hypothesis_values, unit)
        expected = int(run["target_total_occurrences"])
        count_cost += abs(actual - expected) * len(unit)

    operations = _minimum_edit_operations(reference, hypothesis)
    trailing_deletions = trailing_insertions = 0
    for operation in reversed(operations):
        if operation == "D":
            trailing_deletions += 1
        elif operation == "I":
            trailing_insertions += 1
        else:
            break
    return StructureComponents(
        count_error=min(count_cost / reference_length, 1.0),
        eos_error=min((trailing_deletions + trailing_insertions) / reference_length, 1.0),
        trailing_deletions=trailing_deletions,
        trailing_insertions=trailing_insertions,
    )
