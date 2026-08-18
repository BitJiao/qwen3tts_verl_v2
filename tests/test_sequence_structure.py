from recipe.qwen3_tts import wer_sim_reward
from recipe.qwen3_tts.sequence_structure import (
    adjacent_repeat_runs,
    annotate_sequence_structure,
    structure_components,
)


def test_adjacent_repeat_runs_choose_shortest_unit_for_tied_span():
    runs = adjacent_repeat_runs("甲乙甲乙甲乙，结束")

    assert runs == [
        {
            "start": 0,
            "end": 6,
            "unit": "甲乙",
            "unit_size": 2,
            "unit_tone3": ["jia3", "yi3"],
            "target_adjacent_count": 3,
            "target_total_occurrences": 3,
        }
    ]


def test_structure_annotation_keeps_empty_repeat_control_and_eos_anchor():
    structure = annotate_sequence_structure("今天回家吃饭")

    assert structure["repeat_runs"] == []
    assert structure["target_token_count"] == 6
    assert structure["eos_anchor_tone3"] == ["hui2", "jia1", "chi1", "fan4"]


def test_count_and_eos_components_separate_repeat_and_tail_errors():
    reference = wer_sim_reward._pinyin_tokens("甲乙甲乙甲乙结束")
    structure = annotate_sequence_structure("甲乙甲乙甲乙结束")

    normal = structure_components(structure, reference, reference)
    missing_repeat = structure_components(
        structure, reference, wer_sim_reward._pinyin_tokens("甲乙甲乙结束")
    )
    extra_repeat = structure_components(
        structure, reference, wer_sim_reward._pinyin_tokens("甲乙甲乙甲乙甲乙结束")
    )
    early_eos = structure_components(
        structure, reference, wer_sim_reward._pinyin_tokens("甲乙甲乙甲乙")
    )
    late_eos = structure_components(
        structure, reference, wer_sim_reward._pinyin_tokens("甲乙甲乙甲乙结束结束")
    )

    assert normal.count_error == 0.0
    assert normal.eos_error == 0.0
    assert missing_repeat.count_error > 0.0
    assert extra_repeat.count_error > 0.0
    assert early_eos.trailing_deletions == 2
    assert early_eos.eos_error > 0.0
    assert late_eos.trailing_insertions == 2
    assert late_eos.eos_error > 0.0
