from recipe.qwen3_tts.alignment_reward import alignment_reward_components
from recipe.qwen3_tts.segmental_alignment import detect_repeated_segment, structural_content_score


REFERENCE = tuple("ABCD")


def test_reset_detector_rejects_normal_omission_insertion_and_substitution():
    negatives = {
        "normal": tuple("ABCD"),
        "omission": tuple("ACD"),
        "ordinary_insertion": tuple("ABXCD"),
        "substitution": tuple("ABXD"),
        "single_token_duplicate": tuple("ABBCD"),
    }
    for name, hypothesis in negatives.items():
        result = detect_repeated_segment(REFERENCE, hypothesis)
        assert not result.detected, (name, result)


def test_reset_detector_finds_local_and_whole_segment_repetition():
    local = detect_repeated_segment(REFERENCE, tuple("ABCBCD"))
    whole = detect_repeated_segment(REFERENCE, tuple("ABCDABCD"))
    assert local.detected
    assert local.longest_reset_match_run >= 2
    assert whole.detected
    assert whole.longest_reset_match_run >= 4
    assert whole.reset_gain > local.reset_gain


def test_structural_score_orders_constructed_error_types():
    normal = structural_content_score(
        substitutions=0, deletions=0, insertions=0, reference_length=4
    )
    substitution = structural_content_score(
        substitutions=1, deletions=0, insertions=0, reference_length=4
    )
    omission = structural_content_score(
        substitutions=0, deletions=1, insertions=0, reference_length=4
    )
    local_repeat_result = detect_repeated_segment(REFERENCE, tuple("ABCBCD"))
    local_repeat = structural_content_score(
        substitutions=0,
        deletions=0,
        insertions=2,
        reference_length=4,
        repeat_reset_gain=local_repeat_result.reset_gain,
    )
    whole_repeat_result = detect_repeated_segment(REFERENCE, tuple("ABCDABCD"))
    whole_repeat = structural_content_score(
        substitutions=0,
        deletions=0,
        insertions=4,
        reference_length=4,
        repeat_reset_gain=whole_repeat_result.reset_gain,
    )
    assert normal > substitution > omission > local_repeat > whole_repeat


def test_standard_monotonic_alignment_cannot_produce_backward_jump_reward():
    result = detect_repeated_segment(REFERENCE, tuple("ABCD"), max_resets=0)
    path = result.reference_positions
    old_repeat_term = sum(max(path[i - 1] - path[i], 0) for i in range(1, len(path)))
    assert old_repeat_term == 0


def _alignment_components(hypothesis, *, substitutions=0, deletions=0, insertions=0):
    return alignment_reward_components(
        REFERENCE,
        tuple(hypothesis),
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        repeat_weight=1.0,
    )


def test_alignment_reward_components_order_constructed_cases():
    normal = _alignment_components("ABCD")
    substitution = _alignment_components("ABXD", substitutions=1)
    omission = _alignment_components("ACD", deletions=1)
    local_repeat = _alignment_components("ABCBCD", insertions=2)
    whole_repeat = _alignment_components("ABCDABCD", insertions=4)

    assert normal.score > substitution.score > omission.score > local_repeat.score > whole_repeat.score
    assert omission.omission_rate == 0.25
    assert local_repeat.repeat_detected
    assert whole_repeat.repeat_penalty > local_repeat.repeat_penalty > 0.0


def test_alignment_reward_does_not_call_plain_insertion_a_repeat():
    insertion = _alignment_components("ABXCD", insertions=1)
    assert insertion.insertion_rate == 0.25
    assert not insertion.repeat_detected
    assert insertion.repeat_penalty == 0.0
