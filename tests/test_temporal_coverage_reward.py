from types import SimpleNamespace

import pytest

from recipe.qwen3_tts.temporal_coverage_reward import (
    TimedToken,
    _edit_alignment,
    _local_frame_rewards,
    _timed_tokens,
)


def _token(value: str):
    return frozenset({value})


def test_edit_alignment_marks_repeated_suffix_as_insertions():
    reference = tuple(map(_token, ["a", "b", "c"]))
    hypothesis = tuple(map(_token, ["a", "b", "c", "b", "c"]))

    steps = _edit_alignment(reference, hypothesis)

    assert [step.operation for step in steps] == ["M", "M", "M", "I", "I"]


def test_local_reward_places_deletion_at_neighboring_boundary_and_penalizes_eos():
    reference = tuple(map(_token, ["a", "b", "c"]))
    hypothesis = tuple(map(_token, ["a", "c"]))
    steps = _edit_alignment(reference, hypothesis)
    timed = [TimedToken(hypothesis[0], 0.0, 0.5), TimedToken(hypothesis[1], 0.5, 1.0)]

    rewards = _local_frame_rewards(steps, timed, duration=1.0, frame_count=4, reference_length=3)

    assert len(rewards) == 5
    assert rewards[2] < 0.0
    assert rewards[-1] == pytest.approx(-1.0 / 3.0)


def test_timed_tokens_split_a_multi_token_aligner_item(monkeypatch):
    monkeypatch.setattr(
        "recipe.qwen3_tts.temporal_coverage_reward.wer_sim_reward._pinyin_tokens",
        lambda text: (_token("a"), _token("b")),
    )
    transcription = SimpleNamespace(
        time_stamps=SimpleNamespace(
            items=[SimpleNamespace(text="ab", start_time=1.0, end_time=2.0)]
        )
    )

    tokens = _timed_tokens(transcription)

    assert [(token.start_time, token.end_time) for token in tokens] == [(1.0, 1.5), (1.5, 2.0)]
