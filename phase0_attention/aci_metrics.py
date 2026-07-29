"""ACI-paper metrics and additional trajectory diagnostics.

The paper equations are implemented literally. In particular, Eq. 3 applies
an additional ``1 / T`` to two MSE terms that are already averaged by the
paper's definition of E. ``alignment_cost_corrected`` is reported separately
for scale diagnostics but is never substituted for the paper criterion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


_EPS = np.finfo(np.float64).tiny


@dataclass(frozen=True)
class HeadMetrics:
    rows: int
    text_tokens: int
    entropy_cost: float
    normalized_entropy: float
    monotonic_projection_mse: float
    monotonic_violation_rate: float
    backward_jump_count: int
    max_backward_jump: float
    large_forward_jump_rate: float
    max_forward_jump: float
    argmax_coverage: float
    soft_coverage: float
    endpoint_gap: float
    startpoint_gap: float
    center_slope: float
    alignment_cost_paper: float | None = None
    alignment_cost_corrected: float | None = None
    aeam_cost_paper: float | None = None

    def to_dict(self) -> dict[str, int | float | None]:
        return asdict(self)


def normalize_attention(attention: np.ndarray) -> np.ndarray:
    matrix = np.asarray(attention, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"attention must have shape [audio, text], got {matrix.shape}")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("attention must have at least one audio row and text column")
    if not np.isfinite(matrix).all() or np.any(matrix < 0.0):
        raise ValueError("attention must be finite and non-negative")
    row_sums = matrix.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("every attention row must have positive mass on the text span")
    return matrix / row_sums


def aci_entropy_cost(attention: np.ndarray) -> float:
    """Paper Eq. 1, using natural logarithms as written."""
    matrix = normalize_attention(attention)
    return float(-np.sum(matrix * np.log(np.maximum(matrix, _EPS))) / matrix.shape[0])


def attention_centers(attention: np.ndarray) -> np.ndarray:
    matrix = normalize_attention(attention)
    positions = np.arange(matrix.shape[1], dtype=np.float64)
    return matrix @ positions


def aci_dp_path(centers: np.ndarray, text_tokens: int, require_end: bool = True) -> tuple[np.ndarray, float]:
    """Paper Eq. 2 with stay/advance-by-one transitions.

    Positions are zero-based here; this is algebraically identical to the
    paper's one-based formulation. The returned loss is mean squared error.
    """
    values = np.asarray(centers, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("centers must be a non-empty vector")
    if text_tokens <= 0:
        raise ValueError("text_tokens must be positive")
    if require_end and values.size < text_tokens:
        raise ValueError(
            "the paper DP cannot start at the first and end at the last text token "
            f"with {values.size} rows and {text_tokens} columns"
        )

    rows = values.size
    costs = np.full((rows, text_tokens), np.inf, dtype=np.float64)
    back = np.full((rows, text_tokens), -1, dtype=np.int32)
    costs[0, 0] = values[0] ** 2
    for row in range(1, rows):
        costs[row, 0] = costs[row - 1, 0] + values[row] ** 2
        back[row, 0] = 0
        for column in range(1, text_tokens):
            stay = costs[row - 1, column]
            advance = costs[row - 1, column - 1]
            predecessor = column if stay <= advance else column - 1
            costs[row, column] = min(stay, advance) + (values[row] - column) ** 2
            back[row, column] = predecessor

    final_column = text_tokens - 1 if require_end else int(np.argmin(costs[-1]))
    if not np.isfinite(costs[-1, final_column]):
        raise ValueError("no valid monotonic DP path reaches the requested endpoint")
    path = np.empty(rows, dtype=np.int32)
    path[-1] = final_column
    for row in range(rows - 1, 0, -1):
        path[row - 1] = back[row, path[row]]
    return path, float(costs[-1, final_column] / rows)


def _best_global_offset_mse(path: np.ndarray, reference: np.ndarray) -> float:
    delta = np.asarray(reference, dtype=np.float64) - np.asarray(path, dtype=np.float64)
    offset = float(delta.mean())
    return float(np.mean((np.asarray(path, dtype=np.float64) + offset - reference) ** 2))


def aci_alignment_cost_from_centers(
    centers: np.ndarray, text_tokens: int, reference_alignment: np.ndarray
) -> tuple[float, float]:
    """Paper Eq. 3 from a streamed center trace and forced alignment."""
    values = np.asarray(centers, dtype=np.float64)
    reference = np.asarray(reference_alignment, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or reference.shape != values.shape:
        raise ValueError("centers and reference_alignment must be matching non-empty vectors")
    path, projection_mse = aci_dp_path(values, text_tokens, require_end=True)
    corrected = projection_mse + _best_global_offset_mse(path, reference)
    return corrected / values.size, corrected


def aci_alignment_cost(attention: np.ndarray, reference_alignment: np.ndarray) -> tuple[float, float]:
    """Return the literal paper Eq. 3 and its non-double-normalized variant."""
    matrix = normalize_attention(attention)
    reference = np.asarray(reference_alignment, dtype=np.float64)
    if reference.shape != (matrix.shape[0],):
        raise ValueError(
            f"reference alignment must have {matrix.shape[0]} rows, got {reference.shape}"
        )
    centers = attention_centers(matrix)
    path, projection_mse = aci_dp_path(centers, matrix.shape[1], require_end=True)
    reference_mse = _best_global_offset_mse(path, reference)
    corrected = projection_mse + reference_mse
    paper = corrected / matrix.shape[0]
    return paper, corrected


def aci_radius(entropy_cost: float) -> int:
    """Paper Section 3.3: rho = round(8 * C_E) + 1."""
    return int(np.rint(8.0 * float(entropy_cost))) + 1


def aci_cmask(center: int, text_tokens: int, rho: int) -> np.ndarray:
    """Boolean unmask vector for [center-rho+1, center+rho-1]."""
    if text_tokens <= 0 or rho <= 0:
        raise ValueError("text_tokens and rho must be positive")
    positions = np.arange(text_tokens)
    return (positions >= center - rho + 1) & (positions <= center + rho - 1)


def structural_metrics(
    attention: np.ndarray,
    reference_alignment: np.ndarray | None = None,
    *,
    backward_tolerance: float = 0.5,
    forward_jump_threshold: float = 2.0,
    coverage_mass_threshold: float = 0.1,
) -> HeadMetrics:
    matrix = normalize_attention(attention)
    rows, text_tokens = matrix.shape
    centers = attention_centers(matrix)
    diffs = np.diff(centers)
    backward = np.maximum(-diffs, 0.0)
    forward = np.maximum(diffs, 0.0)
    path, projection_mse = aci_dp_path(centers, text_tokens, require_end=False)
    entropy = aci_entropy_cost(matrix)
    normalized_entropy = entropy / np.log(text_tokens) if text_tokens > 1 else 0.0

    argmax_positions = np.argmax(matrix, axis=1)
    argmax_coverage = np.unique(argmax_positions).size / text_tokens
    soft_coverage = float(np.mean(matrix.max(axis=0) >= coverage_mass_threshold))
    scale = max(text_tokens - 1, 1)
    alignment_paper = alignment_corrected = aeam_cost = None
    if reference_alignment is not None:
        alignment_paper, alignment_corrected = aci_alignment_cost(matrix, reference_alignment)
        aeam_cost = entropy + alignment_paper

    x = np.arange(rows, dtype=np.float64)
    slope = float(np.polyfit(x, centers, 1)[0]) if rows > 1 else 0.0
    return HeadMetrics(
        rows=rows,
        text_tokens=text_tokens,
        entropy_cost=entropy,
        normalized_entropy=float(normalized_entropy),
        monotonic_projection_mse=projection_mse,
        monotonic_violation_rate=float(np.mean(diffs < -backward_tolerance)) if diffs.size else 0.0,
        backward_jump_count=int(np.sum(diffs < -backward_tolerance)),
        max_backward_jump=float(backward.max(initial=0.0)),
        large_forward_jump_rate=float(np.mean(diffs > forward_jump_threshold)) if diffs.size else 0.0,
        max_forward_jump=float(forward.max(initial=0.0)),
        argmax_coverage=float(argmax_coverage),
        soft_coverage=soft_coverage,
        endpoint_gap=float((text_tokens - 1 - centers[-1]) / scale),
        startpoint_gap=float(centers[0] / scale),
        center_slope=slope,
        alignment_cost_paper=alignment_paper,
        alignment_cost_corrected=alignment_corrected,
        aeam_cost_paper=aeam_cost,
    )


def structural_metrics_from_trace(
    *,
    centers: np.ndarray,
    row_entropies: np.ndarray,
    argmax_visited: np.ndarray,
    column_maxima: np.ndarray,
    reference_alignment: np.ndarray | None = None,
    backward_tolerance: float = 0.5,
    forward_jump_threshold: float = 2.0,
    coverage_mass_threshold: float = 0.1,
) -> HeadMetrics:
    """Compute metrics from streaming sufficient statistics.

    This is equivalent to :func:`structural_metrics` for all reported fields,
    while avoiding retention of the full audio-by-text attention matrix.
    """
    values = np.asarray(centers, dtype=np.float64)
    entropies = np.asarray(row_entropies, dtype=np.float64)
    visited = np.asarray(argmax_visited, dtype=bool)
    maxima = np.asarray(column_maxima, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("centers must be a non-empty vector")
    if entropies.shape != values.shape:
        raise ValueError("row_entropies must match centers")
    if visited.ndim != 1 or maxima.shape != visited.shape or visited.size == 0:
        raise ValueError("coverage vectors must be non-empty and have matching shapes")

    rows = values.size
    text_tokens = visited.size
    diffs = np.diff(values)
    backward = np.maximum(-diffs, 0.0)
    forward = np.maximum(diffs, 0.0)
    _, projection_mse = aci_dp_path(values, text_tokens, require_end=False)
    entropy = float(entropies.mean())
    normalized_entropy = entropy / np.log(text_tokens) if text_tokens > 1 else 0.0
    scale = max(text_tokens - 1, 1)

    alignment_paper = alignment_corrected = aeam_cost = None
    if reference_alignment is not None:
        alignment_paper, alignment_corrected = aci_alignment_cost_from_centers(
            values, text_tokens, reference_alignment
        )
        aeam_cost = entropy + alignment_paper

    x = np.arange(rows, dtype=np.float64)
    slope = float(np.polyfit(x, values, 1)[0]) if rows > 1 else 0.0
    return HeadMetrics(
        rows=rows,
        text_tokens=text_tokens,
        entropy_cost=entropy,
        normalized_entropy=float(normalized_entropy),
        monotonic_projection_mse=projection_mse,
        monotonic_violation_rate=float(np.mean(diffs < -backward_tolerance)) if diffs.size else 0.0,
        backward_jump_count=int(np.sum(diffs < -backward_tolerance)),
        max_backward_jump=float(backward.max(initial=0.0)),
        large_forward_jump_rate=float(np.mean(diffs > forward_jump_threshold)) if diffs.size else 0.0,
        max_forward_jump=float(forward.max(initial=0.0)),
        argmax_coverage=float(visited.mean()),
        soft_coverage=float(np.mean(maxima >= coverage_mass_threshold)),
        endpoint_gap=float((text_tokens - 1 - values[-1]) / scale),
        startpoint_gap=float(values[0] / scale),
        center_slope=slope,
        alignment_cost_paper=alignment_paper,
        alignment_cost_corrected=alignment_corrected,
        aeam_cost_paper=aeam_cost,
    )


def trajectory_penalty(
    centers: np.ndarray,
    text_tokens: int,
    *,
    backward_tolerance: float = 0.5,
    forward_jump_threshold: float = 2.0,
) -> float:
    """Length-normalized structural penalty for later reward smoke tests.

    This consumes an attention-center trajectory, not a Levenshtein/DTW path.
    """
    values = np.asarray(centers, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or text_tokens <= 0:
        raise ValueError("centers must be non-empty and text_tokens positive")
    scale = max(text_tokens - 1, 1)
    diffs = np.diff(values)
    backward = np.maximum(-(diffs + backward_tolerance), 0.0).sum() / scale
    forward = np.maximum(diffs - forward_jump_threshold, 0.0).sum() / scale
    visited = np.unique(np.clip(np.rint(values), 0, text_tokens - 1).astype(int)).size
    uncovered = 1.0 - visited / text_tokens
    endpoint = abs(text_tokens - 1 - values[-1]) / scale
    return float(backward + forward + uncovered + endpoint)
