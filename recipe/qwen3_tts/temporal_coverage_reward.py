"""ASR-guided temporal coverage reward for Qwen3-TTS GRPO."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from recipe.qwen3_tts import tone_per_reward, wer_sim_reward


@dataclass(frozen=True)
class AlignmentStep:
    operation: str
    reference_index: int | None
    hypothesis_index: int | None


@dataclass(frozen=True)
class TimedToken:
    value: frozenset[str]
    start_time: float
    end_time: float


def _env_float(name: str, default: str) -> float:
    return float(os.environ.get(name, default))


def _edit_alignment(
    reference: tuple[frozenset[str], ...],
    hypothesis: tuple[frozenset[str], ...],
) -> list[AlignmentStep]:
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

    reversed_steps: list[AlignmentStep] = []
    row, col = len(reference), len(hypothesis)
    while row or col:
        operation = operations[row][col]
        if operation in {"M", "S"}:
            reversed_steps.append(AlignmentStep(operation, row - 1, col - 1))
            row -= 1
            col -= 1
        elif operation == "D":
            reversed_steps.append(AlignmentStep(operation, row - 1, None))
            row -= 1
        elif operation == "I":
            reversed_steps.append(AlignmentStep(operation, None, col - 1))
            col -= 1
        else:
            raise RuntimeError(f"invalid edit backtrace at ({row}, {col})")
    return list(reversed(reversed_steps))


def _timed_tokens(transcription) -> list[TimedToken]:
    alignment = getattr(transcription, "time_stamps", None)
    items = list(getattr(alignment, "items", alignment) or [])
    tokens: list[TimedToken] = []
    for item in items:
        values = wer_sim_reward._pinyin_tokens(str(item.text))
        if not values:
            continue
        start = max(float(item.start_time), 0.0)
        end = max(float(item.end_time), start)
        width = (end - start) / len(values)
        for index, value in enumerate(values):
            tokens.append(
                TimedToken(
                    value=value,
                    start_time=start + index * width,
                    end_time=start + (index + 1) * width,
                )
            )
    return tokens


def _frame_span(token: TimedToken, duration: float, frame_count: int) -> tuple[int, int]:
    if frame_count <= 0 or duration <= 0.0:
        return 0, 0
    start = int(math.floor(token.start_time / duration * frame_count))
    end = int(math.ceil(token.end_time / duration * frame_count))
    start = min(max(start, 0), frame_count - 1)
    end = min(max(end, start + 1), frame_count)
    return start, end


def _boundary_frame(
    steps: list[AlignmentStep],
    step_index: int,
    timed_tokens: list[TimedToken],
    duration: float,
    frame_count: int,
) -> int:
    previous = next(
        (step.hypothesis_index for step in reversed(steps[:step_index]) if step.hypothesis_index is not None),
        None,
    )
    following = next(
        (step.hypothesis_index for step in steps[step_index + 1 :] if step.hypothesis_index is not None),
        None,
    )
    if following is not None:
        time = timed_tokens[following].start_time
    elif previous is not None:
        time = timed_tokens[previous].end_time
    else:
        time = 0.0
    return min(max(int(round(time / max(duration, 1e-6) * frame_count)), 0), max(frame_count - 1, 0))


def _local_frame_rewards(
    steps: list[AlignmentStep],
    timed_tokens: list[TimedToken],
    duration: float,
    frame_count: int,
    reference_length: int,
) -> list[float]:
    # The final element belongs to codec-0 EOS; sub-talker actions have no EOS.
    rewards = np.zeros(frame_count + 1, dtype=np.float32)
    deletions = 0
    for step_index, step in enumerate(steps):
        if step.operation == "D":
            deletions += 1
            if frame_count:
                # A boundary shares a frame with a neighboring match; use -2 so
                # the deletion remains negative after that match contributes +1.
                rewards[_boundary_frame(steps, step_index, timed_tokens, duration, frame_count)] -= 2.0
            continue
        token = timed_tokens[step.hypothesis_index]
        start, end = _frame_span(token, duration, frame_count)
        if step.operation == "M":
            rewards[start:end] += 1.0
        elif step.operation in {"S", "I"}:
            rewards[start:end] -= 1.0

    np.clip(rewards[:-1], -1.0, 1.0, out=rewards[:-1])
    rewards[-1] = 1.0 if deletions == 0 else -min(deletions / max(reference_length, 1), 1.0)
    return rewards.tolist()


def compute_reward_results(
    sample,
    wavs,
    sample_rate,
    audio_codes_list,
    reward_metadata=None,
):
    del reward_metadata
    if len(wavs) != len(audio_codes_list):
        raise ValueError("temporal reward requires one codec tensor per waveform")

    target_text = str(sample.get("text") or sample.get("target_text") or "")
    reference = wer_sim_reward._pinyin_tokens(target_text)
    invalid_value = _env_float("REWARD_INVALID_VALUE", "-1.0")
    results = []
    valid_indices, valid_wavs = [], []
    for index, (wav, codes) in enumerate(zip(wavs, audio_codes_list)):
        frame_count = int(codes.shape[0])
        value = np.asarray(wav, dtype=np.float32).reshape(-1) if wav is not None else np.empty(0)
        duration = value.size / float(sample_rate)
        valid = (
            bool(reference)
            and frame_count > 0
            and value.size > 0
            and np.isfinite(value).all()
            and _env_float("REWARD_MIN_DURATION", "0.4") <= duration
            <= _env_float("REWARD_MAX_DURATION", "120.0")
        )
        results.append(
            {
                "score": invalid_value,
                "frame_rewards": [0.0] * frame_count + [-1.0],
                "diagnostics": {"valid": bool(valid)},
            }
        )
        if valid:
            valid_indices.append(index)
            valid_wavs.append(value)

    if not valid_indices:
        return results

    language = sample.get("language") or os.environ.get("ASR_LANGUAGE") or "Chinese"
    transcriptions = wer_sim_reward._transcribe_many_with_timestamps(
        valid_wavs, sample_rate, language=language
    )
    tie_weight = _env_float("TONE_POSTERIOR_TIE_WEIGHT", "0.25")
    posterior_ranks = [0.0] * len(valid_wavs)
    if tie_weight != 0.0:
        posterior = tone_per_reward._asr_reference_logprobs(
            valid_wavs, sample_rate, target_text, language
        )
        posterior_ranks = tone_per_reward._rank01(posterior)

    deletion_weight = _env_float("TONE_DELETION_WEIGHT", "1.5")
    insertion_weight = _env_float("TONE_INSERTION_WEIGHT", "1.5")
    durations = [len(wav) / float(sample_rate) for wav in valid_wavs]
    duration_weight = _env_float("TONE_DURATION_WEIGHT", "0.1")
    duration_target = tone_per_reward._target_duration(sample, len(reference), durations)
    duration_tolerance = _env_float("TONE_DURATION_TOLERANCE", "0.2")

    for local_index, (index, transcription, rank, duration) in enumerate(
        zip(valid_indices, transcriptions, posterior_ranks, durations)
    ):
        timed_tokens = _timed_tokens(transcription)
        hypothesis = tuple(token.value for token in timed_tokens)
        steps = _edit_alignment(reference, hypothesis)
        substitutions = sum(step.operation == "S" for step in steps)
        deletions = sum(step.operation == "D" for step in steps)
        insertions = sum(step.operation == "I" for step in steps)
        weighted_edits = substitutions + deletion_weight * deletions + insertion_weight * insertions
        content = max(0.0, 1.0 - weighted_edits / len(reference))
        duration_guard = tone_per_reward._duration_penalty(
            duration, duration_target, duration_tolerance
        )
        score = content + tie_weight * rank / len(reference) - duration_weight * duration_guard
        frame_count = int(audio_codes_list[index].shape[0])
        results[index] = {
            "score": float(score),
            "frame_rewards": _local_frame_rewards(
                steps, timed_tokens, duration, frame_count, len(reference)
            ),
            "diagnostics": {
                "valid": True,
                "hypothesis": str(transcription.text),
                "substitutions": int(substitutions),
                "deletions": int(deletions),
                "insertions": int(insertions),
                "timed_tokens": len(timed_tokens),
            },
        }
    return results


def compute_scores(sample, wavs, sample_rate, audio_codes_list, reward_metadata=None):
    return [
        float(result["score"])
        for result in compute_reward_results(
            sample, wavs, sample_rate, audio_codes_list, reward_metadata=reward_metadata
        )
    ]


def compute_score(sample, wav, sample_rate, audio_codes):
    return compute_scores(sample, [wav], sample_rate, [audio_codes])[0]
