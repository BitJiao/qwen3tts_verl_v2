"""Tone3-PER rewards for Qwen3-TTS grouped policy optimization."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import soundfile as sf

from recipe.qwen3_tts import wer_sim_reward
from recipe.qwen3_tts.aeam_soft_reward import aeam_soft_penalty, load_thresholds
from recipe.qwen3_tts.alignment_reward import alignment_reward_components
from recipe.qwen3_tts.sequence_structure import structure_components


@dataclass(frozen=True)
class EditStats:
    substitutions: int
    deletions: int
    insertions: int

    @property
    def distance(self) -> int:
        return self.substitutions + self.deletions + self.insertions


def _env_float(name: str, default: str) -> float:
    return float(os.environ.get(name, default))


def _tone3_edit_stats(
    reference: tuple[frozenset[str], ...],
    hypothesis: tuple[frozenset[str], ...],
) -> EditStats:
    """Return a deterministic minimum-edit alignment and its S/D/I counts."""
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    costs = [[0] * cols for _ in range(rows)]
    ops = [[""] * cols for _ in range(rows)]

    for i in range(1, rows):
        costs[i][0] = i
        ops[i][0] = "D"
    for j in range(1, cols):
        costs[0][j] = j
        ops[0][j] = "I"

    # Prefer a diagonal alignment, then deletion, then insertion when costs tie.
    for i in range(1, rows):
        for j in range(1, cols):
            is_substitution = reference[i - 1].isdisjoint(hypothesis[j - 1])
            candidates = [
                (costs[i - 1][j - 1] + int(is_substitution), 0, "S" if is_substitution else "M"),
                (costs[i - 1][j] + 1, 1, "D"),
                (costs[i][j - 1] + 1, 2, "I"),
            ]
            costs[i][j], _, ops[i][j] = min(candidates)

    substitutions = deletions = insertions = 0
    i, j = len(reference), len(hypothesis)
    while i or j:
        op = ops[i][j]
        if op in {"M", "S"}:
            substitutions += int(op == "S")
            i -= 1
            j -= 1
        elif op == "D":
            deletions += 1
            i -= 1
        elif op == "I":
            insertions += 1
            j -= 1
        else:
            raise RuntimeError(f"invalid edit backtrace at ({i}, {j})")
    return EditStats(substitutions, deletions, insertions)


def _rank01(values: list[float]) -> list[float]:
    """Map finite values to average ranks in [0, 1], preserving exact ties."""
    if not values:
        return []
    finite_indices = [index for index, value in enumerate(values) if math.isfinite(value)]
    if len(finite_indices) <= 1:
        return [0.5 if index in finite_indices else 0.0 for index in range(len(values))]

    ordered = sorted(finite_indices, key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        average_rank = 0.5 * (start + end - 1) / (len(ordered) - 1)
        for position in range(start, end):
            ranks[ordered[position]] = average_rank
        start = end
    return ranks


def _qwen3_asr_reference_logprobs(
    wavs: list[np.ndarray],
    sample_rate: int,
    target_text: str,
    language: str | None,
) -> list[float]:
    """Score the correct transcript with Qwen3-ASR teacher forcing."""
    import torch

    asr = wer_sim_reward._get_asr()
    if not asr or asr[0] != "qwen3_asr":
        raise RuntimeError("Tone posterior rewards require REWARD_ASR_BACKEND=qwen3_asr")

    _, wrapper = asr
    if wrapper.backend != "transformers":
        raise RuntimeError("Tone posterior rewards require the Qwen3-ASR transformers backend")

    aliases = {"zh": "Chinese", "zh-cn": "Chinese", "chinese": "Chinese"}
    forced_language = aliases.get(str(language).lower(), language) if language else "Chinese"
    normalized_target = wer_sim_reward._normalize_text(target_text)
    target_ids = wrapper.processor.tokenizer.encode(normalized_target, add_special_tokens=False)
    if not target_ids:
        return [float("-inf")] * len(wavs)

    prompts = [wrapper._build_text_prompt(context="", force_language=forced_language)] * len(wavs)
    full_texts = [prompt + normalized_target for prompt in prompts]
    wavs16 = [wer_sim_reward._prepare_wav(wav, sample_rate, target_sr=16000) for wav in wavs]
    inputs = wrapper.processor(text=full_texts, audio=wavs16, return_tensors="pt", padding=True)
    inputs = inputs.to(wrapper.model.device).to(wrapper.model.dtype)

    with torch.inference_mode():
        outputs = wrapper.model.thinker(**inputs)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        scores: list[float] = []
        expected = torch.tensor(target_ids, device=input_ids.device, dtype=input_ids.dtype)
        for row in range(input_ids.shape[0]):
            nonpadding = torch.nonzero(attention_mask[row], as_tuple=False).flatten()
            target_positions = nonpadding[-len(target_ids) :]
            actual = input_ids[row, target_positions]
            if not torch.equal(actual, expected):
                raise RuntimeError("Qwen3-ASR target tokens are not the suffix of the teacher-forced input")
            target_logits = outputs.logits[row, target_positions - 1].float()
            token_logprobs = target_logits.log_softmax(dim=-1).gather(1, actual.unsqueeze(1)).squeeze(1)
            scores.append(float(token_logprobs.mean().cpu()))
    return scores


def _asr_reference_logprobs(
    wavs: list[np.ndarray],
    sample_rate: int,
    target_text: str,
    language: str | None,
) -> list[float]:
    return _qwen3_asr_reference_logprobs(wavs, sample_rate, target_text, language)


@lru_cache(maxsize=4096)
def _audio_duration(path: str) -> float:
    return float(sf.info(path).duration)


def _target_duration(sample: dict, reference_length: int, candidate_durations: list[float]) -> float:
    explicit = sample.get("target_duration")
    if explicit is not None:
        try:
            value = float(explicit)
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass

    ref_audio = sample.get("ref_audio")
    ref_text = sample.get("ref_text")
    if ref_audio and ref_text:
        source_length = len(wer_sim_reward._pinyin_tokens(str(ref_text)))
        if source_length > 0:
            return _audio_duration(str(ref_audio)) * reference_length / source_length

    return float(np.median(candidate_durations)) if candidate_durations else 0.0


def _duration_penalty(duration: float, target: float, tolerance: float) -> float:
    if target <= 0:
        return 0.0
    relative_error = abs(duration / target - 1.0)
    if tolerance >= 1.0:
        return 0.0
    return float(np.clip((relative_error - tolerance) / max(1.0 - tolerance, 1e-6), 0.0, 1.0))


def compute_score(sample, wav, sample_rate, audio_codes) -> float:
    return compute_scores(sample, [wav], sample_rate, [audio_codes])[0]


def _precision_recall(stats: EditStats, reference_length: int) -> tuple[float, float]:
    matches = max(reference_length - stats.substitutions - stats.deletions, 0)
    hypothesis_length = matches + stats.substitutions + stats.insertions
    precision = matches / hypothesis_length if hypothesis_length else 0.0
    recall = matches / reference_length if reference_length else 0.0
    return precision, recall


def _min_precision_recall(stats: EditStats, reference_length: int) -> float:
    precision, recall = _precision_recall(stats, reference_length)
    return min(precision, recall)


def compute_reward_results(
    sample,
    wavs,
    sample_rate,
    audio_codes_list,
    reward_metadata=None,
) -> list[dict]:
    del audio_codes_list
    if not wavs:
        return []

    mode = os.environ.get("TONE_REWARD_MODE", "exp").lower()
    if mode not in {"linear", "exp", "posterior", "structured", "min_pr", "min_pr_structure"}:
        raise ValueError(f"unknown TONE_REWARD_MODE={mode}")

    invalid_value = _env_float("REWARD_INVALID_VALUE", "-1.0")
    min_duration = _env_float("REWARD_MIN_DURATION", "0.4")
    max_duration = _env_float("REWARD_MAX_DURATION", "120.0")
    valid_indices: list[int] = []
    valid_wavs: list[np.ndarray] = []
    durations: list[float] = []
    results = [
        {"score": invalid_value, "diagnostics": {"valid": False, "mode": mode}}
        for _ in wavs
    ]
    for index, wav in enumerate(wavs):
        if wav is None:
            continue
        value = np.asarray(wav, dtype=np.float32).reshape(-1)
        duration = len(value) / float(sample_rate)
        if value.size == 0 or not np.isfinite(value).all() or not min_duration <= duration <= max_duration:
            continue
        valid_indices.append(index)
        valid_wavs.append(value)
        durations.append(duration)

    if not valid_wavs:
        return results

    target_text = str(sample.get("text") or sample.get("target_text") or "")
    reference = wer_sim_reward._pinyin_tokens(target_text)
    if not reference:
        return results
    language = sample.get("language") or os.environ.get("ASR_LANGUAGE") or "Chinese"
    hypotheses = wer_sim_reward._transcribe_many(valid_wavs, sample_rate, language=language)
    hypothesis_tokens = [wer_sim_reward._pinyin_tokens(hypothesis) for hypothesis in hypotheses]
    edit_stats = [_tone3_edit_stats(reference, tokens) for tokens in hypothesis_tokens]
    reference_length = len(reference)
    for index, hypothesis, tokens, stats, duration in zip(
        valid_indices, hypotheses, hypothesis_tokens, edit_stats, durations
    ):
        precision, recall = _precision_recall(stats, reference_length)
        results[index]["diagnostics"] = {
            "valid": True,
            "mode": mode,
            "hypothesis": hypothesis,
            "reference_length": reference_length,
            "hypothesis_length": len(tokens),
            "substitutions": stats.substitutions,
            "deletions": stats.deletions,
            "insertions": stats.insertions,
            "precision": precision,
            "recall": recall,
            "duration": duration,
        }

    if mode == "linear":
        valid_scores = [
            max(0.0, 1.0 - stats.distance / reference_length) for stats in edit_stats
        ]
    elif mode == "exp":
        beta = _env_float("TONE_REWARD_BETA", "20.0")
        valid_scores = [math.exp(-beta * stats.distance / reference_length) for stats in edit_stats]
    elif mode == "min_pr":
        valid_scores = [_min_precision_recall(stats, reference_length) for stats in edit_stats]
    elif mode == "min_pr_structure":
        count_weight = _env_float("TONE_COUNT_WEIGHT", "0.25")
        eos_weight = _env_float("TONE_EOS_WEIGHT", "0.25")
        structure = sample.get("sequence_structure")
        if not isinstance(structure, dict):
            raise ValueError("TONE_REWARD_MODE=min_pr_structure requires sequence_structure")
        valid_scores = []
        for index, stats, tokens in zip(valid_indices, edit_stats, hypothesis_tokens):
            components = structure_components(structure, reference, tokens)
            valid_scores.append(
                _min_precision_recall(stats, reference_length)
                - count_weight * components.count_error
                - eos_weight * components.eos_error
            )
            results[index]["diagnostics"].update(
                {
                    "count_error": components.count_error,
                    "eos_error": components.eos_error,
                    "trailing_deletions": components.trailing_deletions,
                    "trailing_insertions": components.trailing_insertions,
                }
            )
    else:
        tie_weight = _env_float("TONE_POSTERIOR_TIE_WEIGHT", "0.25")
        posterior_rank = [0.0] * len(valid_wavs)
        if mode == "posterior" or tie_weight != 0.0:
            posterior = _asr_reference_logprobs(valid_wavs, sample_rate, target_text, language)
            posterior_rank = _rank01(posterior)
        if mode == "posterior":
            valid_scores = [
                max(0.0, 1.0 - stats.distance / reference_length) + tie_weight * rank / reference_length
                for stats, rank in zip(edit_stats, posterior_rank)
            ]
        else:
            deletion_weight = _env_float("TONE_DELETION_WEIGHT", "1.5")
            insertion_weight = _env_float("TONE_INSERTION_WEIGHT", "1.5")
            repeat_weight = _env_float("TONE_REPEAT_WEIGHT", "0.0")
            reset_penalty = _env_float("TONE_RESET_PENALTY", "1.25")
            reset_min_gain = _env_float("TONE_RESET_MIN_GAIN", "0.5")
            reset_min_matches = int(_env_float("TONE_RESET_MIN_MATCHES", "2"))
            max_resets = int(_env_float("TONE_MAX_RESETS", "2"))
            duration_weight = _env_float("TONE_DURATION_WEIGHT", "0.1")
            duration_tolerance = _env_float("TONE_DURATION_TOLERANCE", "0.2")
            duration_target = (
                _target_duration(sample, reference_length, durations)
                if duration_weight != 0.0
                else 0.0
            )
            valid_scores = []
            for stats, rank, duration, hypothesis_tokens_for_sample in zip(
                edit_stats, posterior_rank, durations, hypothesis_tokens
            ):
                if repeat_weight != 0.0:
                    alignment = alignment_reward_components(
                        reference,
                        hypothesis_tokens_for_sample,
                        substitutions=stats.substitutions,
                        deletions=stats.deletions,
                        insertions=stats.insertions,
                        deletion_weight=deletion_weight,
                        insertion_weight=insertion_weight,
                        repeat_weight=repeat_weight,
                        reset_penalty=reset_penalty,
                        reset_min_gain=reset_min_gain,
                        reset_min_matches=reset_min_matches,
                        max_resets=max_resets,
                    )
                    # Keep the reset term outside the content floor. Otherwise a
                    # severe insertion case already clipped to zero cannot receive
                    # any additional repetition signal.
                    content = (
                        max(0.0, 1.0 - alignment.content_penalty)
                        - alignment.repeat_penalty
                    )
                else:
                    weighted_edits = (
                        stats.substitutions
                        + deletion_weight * stats.deletions
                        + insertion_weight * stats.insertions
                    )
                    content = max(0.0, 1.0 - weighted_edits / reference_length)
                duration_guard = _duration_penalty(duration, duration_target, duration_tolerance)
                valid_scores.append(
                    content + tie_weight * rank / reference_length - duration_weight * duration_guard
                )

    aeam_weight = _env_float("TONE_AEAM_WEIGHT", "0.0")
    if aeam_weight > 0.0:
        if reward_metadata is None or len(reward_metadata) != len(wavs):
            raise ValueError("TONE_AEAM_WEIGHT requires one rollout metadata record per waveform")
        threshold_path = os.environ.get("TONE_AEAM_THRESHOLDS")
        if not threshold_path:
            raise ValueError("TONE_AEAM_THRESHOLDS is required when TONE_AEAM_WEIGHT > 0")
        thresholds = load_thresholds(threshold_path)
        penalties = [
            aeam_soft_penalty(reward_metadata[index], thresholds) for index in valid_indices
        ]
        valid_scores = [
            score - aeam_weight * penalty for score, penalty in zip(valid_scores, penalties)
        ]
        for index, penalty in zip(valid_indices, penalties):
            results[index]["diagnostics"]["aeam_penalty"] = float(penalty)

    for index, score in zip(valid_indices, valid_scores):
        results[index]["score"] = float(score)
    return results


def compute_scores(
    sample,
    wavs,
    sample_rate,
    audio_codes_list,
    reward_metadata=None,
) -> list[float]:
    return [
        float(result["score"])
        for result in compute_reward_results(
            sample,
            wavs,
            sample_rate,
            audio_codes_list,
            reward_metadata=reward_metadata,
        )
    ]
