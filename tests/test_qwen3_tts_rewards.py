import math

import numpy as np

from recipe.qwen3_tts import aeam_soft_reward, combined_reward, tone_per_reward, wer_sim_reward


def test_pinyin_reward_credits_homophones():
    assert wer_sim_reward._wer_score("期待", "期代") == 0.5
    assert wer_sim_reward._pinyin_score("期待", "期代") == 1.0


def test_pinyin_reward_distinguishes_tones():
    assert wer_sim_reward._pinyin_score("老师", "老是") == 0.5
    assert wer_sim_reward._pinyin_score("可以", "刻意") == 0.0


def test_pinyin_reward_uses_contextual_polyphone_reading():
    assert wer_sim_reward._pinyin_score("重", "崇") == 0.0


def test_pinyin_reward_compares_complete_readings():
    assert wer_sim_reward._pinyin_score("刘", "林") == 0.0


def test_pinyin_reward_penalizes_deletions():
    assert wer_sim_reward._pinyin_score("今天", "今") == 0.5


def test_combined_reward_averages_character_and_pinyin_scores(monkeypatch):
    monkeypatch.setenv("REWARD_WER_WEIGHT", "1.0")
    monkeypatch.setenv("REWARD_PINYIN_WEIGHT", "1.0")
    monkeypatch.setenv("REWARD_SIM_WEIGHT", "0.0")
    monkeypatch.setenv("REWARD_JUDGE_WEIGHT", "0.0")
    monkeypatch.setenv("REWARD_DURATION_WEIGHT", "0.0")
    monkeypatch.setattr(
        combined_reward,
        "_wer_sim_components",
        lambda *args, **kwargs: ([0.75], [1.0], [0.0]),
    )

    scores = combined_reward.compute_scores(
        sample={"text": "醋溜鱼片"},
        wavs=[np.ones(16000, dtype=np.float32)],
        sample_rate=16000,
        audio_codes_list=[None],
    )

    assert scores == [0.875]


def test_pinyin_reward_keeps_character_score_for_diagnostics(monkeypatch):
    monkeypatch.setattr(combined_reward.wer_sim_reward, "_transcribe_many", lambda *args, **kwargs: ["期代"])

    wer_scores, pinyin_scores, _ = combined_reward._wer_sim_components(
        sample={"text": "期待"},
        valid_wavs=[np.ones(16000, dtype=np.float32)],
        sample_rate=16000,
        use_wer=False,
        use_pinyin=True,
        use_sim=False,
    )

    assert wer_scores == [0.5]
    assert pinyin_scores == [1.0]


def test_tone3_edit_stats_separates_substitutions_deletions_and_insertions():
    reference = wer_sim_reward._pinyin_tokens("老师今天")

    substitution = tone_per_reward._tone3_edit_stats(reference, wer_sim_reward._pinyin_tokens("老是今天"))
    deletion = tone_per_reward._tone3_edit_stats(reference, wer_sim_reward._pinyin_tokens("老师今"))
    insertion = tone_per_reward._tone3_edit_stats(reference, wer_sim_reward._pinyin_tokens("老师今天天"))

    assert substitution == tone_per_reward.EditStats(substitutions=1, deletions=0, insertions=0)
    assert deletion == tone_per_reward.EditStats(substitutions=0, deletions=1, insertions=0)
    assert insertion == tone_per_reward.EditStats(substitutions=0, deletions=0, insertions=1)


def test_tone_rank_preserves_ties():
    assert tone_per_reward._rank01([-3.0, -1.0, -1.0, -2.0]) == [0.0, 5 / 6, 5 / 6, 1 / 3]


def test_min_tone3_precision_recall_orders_content_errors():
    normal = tone_per_reward.EditStats(0, 0, 0)
    substitution = tone_per_reward.EditStats(1, 0, 0)
    omission = tone_per_reward.EditStats(0, 1, 0)
    insertion = tone_per_reward.EditStats(0, 0, 1)

    assert tone_per_reward._min_precision_recall(normal, 4) == 1.0
    assert tone_per_reward._min_precision_recall(substitution, 4) == 0.75
    assert tone_per_reward._min_precision_recall(omission, 4) == 0.75
    assert tone_per_reward._min_precision_recall(insertion, 4) == 0.8


def _aeam_metadata(*, backward=1.0, forward=1.0, coverage=1.0, endpoint=0.0):
    return {
        "heads": [
            {
                "layer": 3,
                "head": head,
                "text_tokens": 10,
                "max_backward_jump": backward,
                "max_forward_jump": forward,
                "soft_coverage": coverage,
                "endpoint_gap": endpoint,
            }
            for head in (0, 1, 13)
        ]
    }


def test_aeam_soft_penalty_orders_normal_repeat_and_omission():
    thresholds = {
        "heads": {
            f"3:{head}": {
                "max_backward_jump": 2.0,
                "max_forward_jump": 2.0,
                "soft_coverage": 0.9,
                "absolute_endpoint_gap": 0.1,
            }
            for head in (0, 1, 13)
        }
    }
    normal = aeam_soft_reward.aeam_soft_penalty(_aeam_metadata(), thresholds)
    local_repeat = aeam_soft_reward.aeam_soft_penalty(
        _aeam_metadata(backward=4.0), thresholds
    )
    whole_repeat = aeam_soft_reward.aeam_soft_penalty(
        _aeam_metadata(backward=8.0), thresholds
    )
    omission = aeam_soft_reward.aeam_soft_penalty(
        _aeam_metadata(forward=7.0, coverage=0.4, endpoint=0.7), thresholds
    )

    assert normal == 0.0
    assert normal < local_repeat < whole_repeat
    assert normal < omission


def _patch_tone_reward_dependencies(monkeypatch, hypotheses, posterior=None):
    monkeypatch.setattr(tone_per_reward.wer_sim_reward, "_transcribe_many", lambda *args, **kwargs: hypotheses)
    if posterior is not None:
        monkeypatch.setattr(tone_per_reward, "_asr_reference_logprobs", lambda *args, **kwargs: posterior)


def test_exponential_tone_reward_uses_tone3_per(monkeypatch):
    monkeypatch.setenv("TONE_REWARD_MODE", "exp")
    monkeypatch.setenv("TONE_REWARD_BETA", "20")
    _patch_tone_reward_dependencies(monkeypatch, ["老师"])

    score = tone_per_reward.compute_scores(
        sample={"text": "老是", "language": "Chinese"},
        wavs=[np.ones(16000, dtype=np.float32)],
        sample_rate=16000,
        audio_codes_list=[None],
    )[0]

    assert math.isclose(score, math.exp(-10.0))


def test_linear_tone_reward_matches_one_minus_tone3_per(monkeypatch):
    monkeypatch.setenv("TONE_REWARD_MODE", "linear")
    _patch_tone_reward_dependencies(monkeypatch, ["老师今天", "老是今天"])

    scores = tone_per_reward.compute_scores(
        sample={"text": "老师今天", "language": "Chinese"},
        wavs=[np.ones(16000, dtype=np.float32), np.ones(16000, dtype=np.float32)],
        sample_rate=16000,
        audio_codes_list=[None, None],
    )

    assert scores == [1.0, 0.75]


def test_posterior_reward_breaks_equal_tone_per_ties(monkeypatch):
    monkeypatch.setenv("TONE_REWARD_MODE", "posterior")
    monkeypatch.setenv("TONE_POSTERIOR_TIE_WEIGHT", "0.25")
    _patch_tone_reward_dependencies(monkeypatch, ["老师", "老师"], posterior=[-3.0, -1.0])

    scores = tone_per_reward.compute_scores(
        sample={"text": "老师", "language": "Chinese"},
        wavs=[np.ones(16000, dtype=np.float32), np.ones(16000, dtype=np.float32)],
        sample_rate=16000,
        audio_codes_list=[None, None],
    )

    assert scores == [1.0, 1.125]


def test_min_pr_mode_does_not_run_asr_posterior(monkeypatch):
    monkeypatch.setenv("TONE_REWARD_MODE", "min_pr")
    monkeypatch.setattr(
        tone_per_reward,
        "_asr_reference_logprobs",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("posterior called")),
    )
    _patch_tone_reward_dependencies(monkeypatch, ["老师", "老师师"])

    scores = tone_per_reward.compute_scores(
        sample={"text": "老师", "language": "Chinese"},
        wavs=[np.ones(16000, dtype=np.float32), np.ones(16000, dtype=np.float32)],
        sample_rate=16000,
        audio_codes_list=[None, None],
    )

    assert scores == [1.0, 2 / 3]


def test_tone_reward_results_expose_content_diagnostics(monkeypatch):
    monkeypatch.setenv("TONE_REWARD_MODE", "min_pr")
    _patch_tone_reward_dependencies(monkeypatch, ["老师", "老师师"])

    results = tone_per_reward.compute_reward_results(
        sample={"text": "老师", "language": "Chinese"},
        wavs=[np.ones(16000, dtype=np.float32), np.ones(32000, dtype=np.float32)],
        sample_rate=16000,
        audio_codes_list=[None, None],
    )

    assert [result["score"] for result in results] == [1.0, 2 / 3]
    assert results[0]["diagnostics"] == {
        "valid": True,
        "mode": "min_pr",
        "hypothesis": "老师",
        "reference_length": 2,
        "hypothesis_length": 2,
        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,
        "precision": 1.0,
        "recall": 1.0,
        "duration": 1.0,
    }
    assert results[1]["diagnostics"]["insertions"] == 1
    assert results[1]["diagnostics"]["precision"] == 2 / 3
    assert results[1]["diagnostics"]["recall"] == 1.0


def test_min_pr_structure_reward_orders_normal_repeat_and_early_eos(monkeypatch):
    monkeypatch.setenv("TONE_REWARD_MODE", "min_pr_structure")
    monkeypatch.setenv("TONE_COUNT_WEIGHT", "0.25")
    monkeypatch.setenv("TONE_EOS_WEIGHT", "0.25")
    hypotheses = ["甲乙甲乙甲乙结束", "甲乙甲乙甲乙甲乙结束", "甲乙甲乙甲乙"]
    _patch_tone_reward_dependencies(monkeypatch, hypotheses)
    from recipe.qwen3_tts.sequence_structure import annotate_sequence_structure

    results = tone_per_reward.compute_reward_results(
        sample={
            "text": "甲乙甲乙甲乙结束",
            "language": "Chinese",
            "sequence_structure": annotate_sequence_structure("甲乙甲乙甲乙结束"),
        },
        wavs=[np.ones(16000, dtype=np.float32) for _ in hypotheses],
        sample_rate=16000,
        audio_codes_list=[None] * len(hypotheses),
    )

    scores = [result["score"] for result in results]
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
    assert results[1]["diagnostics"]["count_error"] > 0.0
    assert results[2]["diagnostics"]["eos_error"] > 0.0


def test_pure_weighted_sdi_skips_posterior_duration_and_reset(monkeypatch):
    monkeypatch.setenv("TONE_REWARD_MODE", "structured")
    monkeypatch.setenv("TONE_DELETION_WEIGHT", "1.5")
    monkeypatch.setenv("TONE_INSERTION_WEIGHT", "1.5")
    monkeypatch.setenv("TONE_REPEAT_WEIGHT", "0")
    monkeypatch.setenv("TONE_DURATION_WEIGHT", "0")
    monkeypatch.setenv("TONE_POSTERIOR_TIE_WEIGHT", "0")
    _patch_tone_reward_dependencies(monkeypatch, ["老"])
    for name in ("_asr_reference_logprobs", "_target_duration", "alignment_reward_components"):
        monkeypatch.setattr(
            tone_per_reward,
            name,
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("disabled component called")),
        )

    score = tone_per_reward.compute_scores(
        sample={"text": "老师", "language": "Chinese"},
        wavs=[np.ones(16000, dtype=np.float32)],
        sample_rate=16000,
        audio_codes_list=[None],
    )[0]

    assert score == 0.25


def test_structured_reward_penalizes_deletion_and_duration(monkeypatch):
    monkeypatch.setenv("TONE_REWARD_MODE", "structured")
    monkeypatch.setenv("TONE_DELETION_WEIGHT", "1.5")
    monkeypatch.setenv("TONE_INSERTION_WEIGHT", "1.5")
    monkeypatch.setenv("TONE_DURATION_WEIGHT", "0.1")
    monkeypatch.setenv("TONE_DURATION_TOLERANCE", "0.2")
    _patch_tone_reward_dependencies(monkeypatch, ["老", "老"], posterior=[-1.0, -1.0])
    monkeypatch.setattr(tone_per_reward, "_target_duration", lambda *args, **kwargs: 1.0)

    scores = tone_per_reward.compute_scores(
        sample={"text": "老师", "language": "Chinese"},
        wavs=[np.ones(16000, dtype=np.float32), np.ones(32000, dtype=np.float32)],
        sample_rate=16000,
        audio_codes_list=[None, None],
    )

    # One weighted deletion gives content 0.25. The 2-second candidate also
    # receives the maximum 0.1 duration penalty.
    assert scores == [0.3125, 0.2125]


def test_duration_target_does_not_treat_source_text_as_prompt_transcript():
    target = tone_per_reward._target_duration(
        {
            "source_text": "这是目标文本的原始版本，不是提示音频转写。",
            "ref_audio": "/path/that/must/not/be/opened.wav",
        },
        reference_length=12,
        candidate_durations=[2.0, 4.0, 9.0],
    )

    assert target == 4.0


def test_structured_reward_optionally_penalizes_reset_repetition(monkeypatch):
    monkeypatch.setenv("TONE_REWARD_MODE", "structured")
    monkeypatch.setenv("TONE_DELETION_WEIGHT", "1.5")
    monkeypatch.setenv("TONE_INSERTION_WEIGHT", "1.5")
    monkeypatch.setenv("TONE_REPEAT_WEIGHT", "1.0")
    monkeypatch.setenv("TONE_DURATION_WEIGHT", "0.0")
    monkeypatch.setenv("TONE_POSTERIOR_TIE_WEIGHT", "0.0")
    _patch_tone_reward_dependencies(monkeypatch, ["甲乙丙丁", "甲乙丙丁甲乙丙丁"], posterior=[-1.0, -1.0])
    monkeypatch.setattr(tone_per_reward, "_target_duration", lambda *args, **kwargs: 1.0)

    scores = tone_per_reward.compute_scores(
        sample={"text": "甲乙丙丁", "language": "Chinese"},
        wavs=[np.ones(16000, dtype=np.float32), np.ones(16000, dtype=np.float32)],
        sample_rate=16000,
        audio_codes_list=[None, None],
    )

    assert scores[0] == 1.0
    assert scores[1] < 0.0
