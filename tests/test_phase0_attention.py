from __future__ import annotations

import numpy as np

from phase0_attention.aci_metrics import (
    aci_cmask,
    aci_alignment_cost_from_centers,
    aci_dp_path,
    aci_entropy_cost,
    structural_metrics,
    structural_metrics_from_trace,
    trajectory_penalty,
)
from phase0_attention.boundaries import non_streaming_icl_boundaries
from phase0_attention.analyze_heads import _auc, _cliffs_delta, _group


def _peaked_attention(centers: list[int], columns: int, peak: float = 0.98) -> np.ndarray:
    matrix = np.full((len(centers), columns), (1.0 - peak) / (columns - 1))
    matrix[np.arange(len(centers)), centers] = peak
    return matrix


def test_non_streaming_icl_boundaries_for_explicit_language():
    bounds = non_streaming_icl_boundaries(
        reference_text_tokens=5,
        target_text_tokens=7,
        reference_audio_tokens=11,
        explicit_language=True,
    )
    assert bounds.control_prefix == (0, 9)
    assert bounds.reference_text == (9, 14)
    assert bounds.target_text == (14, 21)
    assert bounds.text_eos == (21, 22)
    assert bounds.reference_codec_bos == (22, 23)
    assert bounds.reference_audio == (23, 34)
    assert bounds.target_audio_start == 34


def test_aci_entropy_prefers_concentrated_rows():
    sharp = _peaked_attention([0, 1, 2, 3], 4)
    diffuse = np.full((4, 4), 0.25)
    assert aci_entropy_cost(sharp) < aci_entropy_cost(diffuse)


def test_aci_dp_enforces_stay_or_advance_and_endpoints():
    path, loss = aci_dp_path(np.array([0.1, 0.2, 1.2, 1.9, 2.8]), 4, require_end=True)
    assert path.tolist() == [0, 0, 1, 2, 3]
    assert loss >= 0.0
    assert np.all((np.diff(path) == 0) | (np.diff(path) == 1))


def test_cmask_matches_paper_interval():
    assert aci_cmask(center=3, text_tokens=7, rho=2).tolist() == [False, False, True, True, True, False, False]


def test_repeat_and_skip_trajectories_have_expected_failure_signals():
    normal = _peaked_attention([0, 0, 1, 1, 2, 2, 3, 3], 4)
    repeat = _peaked_attention([0, 1, 2, 1, 1, 2, 3, 3], 4)
    skip = _peaked_attention([0, 0, 3, 3], 4)

    normal_metrics = structural_metrics(normal)
    repeat_metrics = structural_metrics(repeat)
    skip_metrics = structural_metrics(skip)

    assert repeat_metrics.backward_jump_count > normal_metrics.backward_jump_count
    assert repeat_metrics.max_backward_jump > normal_metrics.max_backward_jump
    assert skip_metrics.max_forward_jump > normal_metrics.max_forward_jump
    assert skip_metrics.argmax_coverage < normal_metrics.argmax_coverage


def test_alignment_reward_uses_attention_trajectory_not_edit_path_and_orders_cases():
    normal = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=float)
    local_repeat = np.array([0, 1, 2, 1, 1, 2, 3, 3], dtype=float)
    whole_repeat = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=float)
    omission = np.array([0, 0, 3, 3], dtype=float)

    normal_penalty = trajectory_penalty(normal, 4)
    assert normal_penalty < trajectory_penalty(local_repeat, 4)
    assert normal_penalty < trajectory_penalty(whole_repeat, 4)
    assert normal_penalty < trajectory_penalty(omission, 4)
    assert trajectory_penalty(whole_repeat, 4) > trajectory_penalty(local_repeat, 4)


def test_streaming_sufficient_statistics_match_matrix_metrics():
    matrix = _peaked_attention([0, 0, 1, 2, 2, 3], 4)
    direct = structural_metrics(matrix)
    normalized = matrix / matrix.sum(axis=1, keepdims=True)
    centers = normalized @ np.arange(4)
    entropies = -np.sum(normalized * np.log(normalized), axis=1)
    visited = np.zeros(4, dtype=bool)
    visited[np.argmax(normalized, axis=1)] = True
    streamed = structural_metrics_from_trace(
        centers=centers,
        row_entropies=entropies,
        argmax_visited=visited,
        column_maxima=normalized.max(axis=0),
    )
    for field in (
        "entropy_cost",
        "normalized_entropy",
        "monotonic_projection_mse",
        "monotonic_violation_rate",
        "max_backward_jump",
        "max_forward_jump",
        "argmax_coverage",
        "soft_coverage",
        "endpoint_gap",
    ):
        assert np.isclose(getattr(direct, field), getattr(streamed, field))


def test_auc_and_cliffs_delta_have_explicit_direction():
    success = np.array([0.0, 0.1, 0.2])
    failure = np.array([0.8, 0.9, 1.0])
    assert _auc(success, failure) == 1.0
    assert _auc(failure, success) == 0.0
    assert _cliffs_delta(failure, success) == 1.0


def test_streamed_paper_alignment_cost_is_finite_and_uses_reference_shape():
    centers = np.array([0.0, 0.2, 1.0, 1.8, 2.7, 3.0])
    reference = np.array([0.0, 0.4, 1.0, 1.6, 2.5, 3.0])
    paper, corrected = aci_alignment_cost_from_centers(centers, 4, reference)
    assert np.isfinite(paper)
    assert np.isclose(paper * len(centers), corrected)


def test_run_error_labels_map_to_analysis_groups():
    assert _group("success") == "success"
    assert _group("repeat_or_insertion_mixed") == "repeat"
    assert _group("omission_mixed") == "omission"
