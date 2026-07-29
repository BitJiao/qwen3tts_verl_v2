#!/usr/bin/env python3
"""Aggregate head metrics with bootstrap CIs, effect sizes, and AUROC."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _group(label: str | None) -> str:
    label = str(label or "")
    if label == "success":
        return "success"
    if label.startswith("repeat"):
        return "repeat"
    if label.startswith("omission"):
        return "omission"
    return "other_failure"


def _auc(negative: np.ndarray, positive: np.ndarray) -> float:
    """Probability a random positive has a larger score, with half credit for ties."""
    if negative.size == 0 or positive.size == 0:
        return float("nan")
    comparisons = positive[:, None] - negative[None, :]
    return float((np.sum(comparisons > 0.0) + 0.5 * np.sum(comparisons == 0.0)) / comparisons.size)


def _cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("nan")
    differences = a[:, None] - b[None, :]
    return float((np.sum(differences > 0.0) - np.sum(differences < 0.0)) / differences.size)


def _bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    rng: np.random.Generator,
    iterations: int,
) -> tuple[float, float]:
    if a.size == 0 or b.size == 0:
        return float("nan"), float("nan")
    values = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sample_a = a[rng.integers(0, a.size, a.size)]
        sample_b = b[rng.integers(0, b.size, b.size)]
        values[index] = statistic(sample_a, sample_b)
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def _comparison(
    success: np.ndarray,
    failure: np.ndarray,
    *,
    failure_high: bool,
    rng: np.random.Generator,
    iterations: int,
) -> dict[str, float | int]:
    difference = float(failure.mean() - success.mean())
    auc_raw = _auc(success, failure)
    auc_oriented = auc_raw if failure_high else 1.0 - auc_raw
    diff_low, diff_high = _bootstrap(
        success,
        failure,
        lambda ok, bad: float(bad.mean() - ok.mean()),
        rng,
        iterations,
    )
    auc_low, auc_high = _bootstrap(
        success,
        failure,
        lambda ok, bad: _auc(ok, bad) if failure_high else 1.0 - _auc(ok, bad),
        rng,
        iterations,
    )
    pooled = np.sqrt(
        ((success.size - 1) * success.var(ddof=1) + (failure.size - 1) * failure.var(ddof=1))
        / max(success.size + failure.size - 2, 1)
    ) if success.size > 1 and failure.size > 1 else float("nan")
    cohen_d = difference / pooled if np.isfinite(pooled) and pooled > 0.0 else float("nan")
    return {
        "success_n": int(success.size),
        "failure_n": int(failure.size),
        "success_mean": float(success.mean()),
        "failure_mean": float(failure.mean()),
        "failure_minus_success": difference,
        "difference_ci95_low": diff_low,
        "difference_ci95_high": diff_high,
        "cohen_d": float(cohen_d),
        "cliffs_delta_failure_vs_success": _cliffs_delta(failure, success),
        "auroc": float(auc_oriented),
        "auroc_ci95_low": auc_low,
        "auroc_ci95_high": auc_high,
        "failure_high": failure_high,
    }


def run(args: argparse.Namespace) -> None:
    manifest = {row["id"]: row for row in _read_jsonl(Path(args.manifest))}
    evaluated = (
        {row["id"]: row for row in _read_jsonl(Path(args.evaluated_samples))}
        if args.evaluated_samples
        else {}
    )
    rows = _read_jsonl(Path(args.head_metrics))
    selected_heads = None
    if args.heads:
        selected_heads = {
            tuple(int(value) for value in item.split(":"))
            for item in args.heads.split(",")
            if item.strip()
        }
        rows = [row for row in rows if (int(row["layer"]), int(row["head"])) in selected_heads]
    calibration_ids = {
        sample_id
        for sample_id, row in manifest.items()
        if row.get("split") == args.split
    }
    rows = [row for row in rows if row["id"] in calibration_ids]
    if not rows:
        raise ValueError(f"no head metrics match split={args.split!r}")

    by_head: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        row = dict(row)
        labels = evaluated.get(row["id"], manifest[row["id"]])
        row["failure_group"] = _group(
            labels.get("manual_failure_label")
            or labels.get("run_failure_label")
            or labels.get("provisional_failure_label")
        )
        by_head[(int(row["layer"]), int(row["head"]))].append(row)

    rng = np.random.default_rng(args.seed)
    summaries: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    for (layer, head), head_rows in sorted(by_head.items()):
        success_rows = [row for row in head_rows if row["failure_group"] == "success"]
        if not success_rows:
            continue
        paper_values = [row["aeam_cost_paper"] for row in success_rows if row.get("aeam_cost_paper") is not None]
        projection_normalized = [
            row["monotonic_projection_mse"] / max((row["text_tokens"] - 1) ** 2, 1)
            for row in success_rows
        ]
        entropy = float(np.mean([row["entropy_cost"] for row in success_rows]))
        text_mass = float(np.mean([row["target_text_attention_mass_mean"] for row in success_rows]))
        projection = float(np.mean(projection_normalized))
        preliminary_score = entropy + projection + max(0.0, args.min_text_mass - text_mass)
        summaries.append(
            {
                "layer": layer,
                "head": head,
                "success_n": len(success_rows),
                "success_entropy_cost_mean": entropy,
                "success_normalized_entropy_mean": float(np.mean([row["normalized_entropy"] for row in success_rows])),
                "success_projection_mse_text_normalized_mean": projection,
                "success_target_text_mass_mean": text_mass,
                "success_argmax_coverage_mean": float(np.mean([row["argmax_coverage"] for row in success_rows])),
                "paper_alignment_samples": len(paper_values),
                "paper_aeam_cost_mean": float(np.mean(paper_values)) if paper_values else None,
                "paper_aeam_tau_pass": bool(paper_values and np.mean(paper_values) < 2.0 * args.paper_tau),
                "text_mass_pass": text_mass >= args.min_text_mass,
                "preliminary_nonpaper_score": preliminary_score,
            }
        )

        specifications = (
            ("all_failure", "entropy_cost", True),
            ("all_failure", "normalized_entropy", True),
            ("sequence_failure", "entropy_cost", True),
            ("sequence_failure", "normalized_entropy", True),
            ("repeat", "entropy_cost", True),
            ("repeat", "normalized_entropy", True),
            ("omission", "entropy_cost", True),
            ("omission", "normalized_entropy", True),
            ("other_failure", "entropy_cost", True),
            ("other_failure", "normalized_entropy", True),
            ("repeat", "monotonic_violation_rate", True),
            ("repeat", "max_backward_jump", True),
            ("repeat", "backward_jump_count", True),
            ("omission", "large_forward_jump_rate", True),
            ("omission", "max_forward_jump", True),
            ("omission", "argmax_coverage", False),
            ("omission", "soft_coverage", False),
            ("omission", "endpoint_gap", True),
        )
        for failure_group, metric, failure_high in specifications:
            if failure_group == "all_failure":
                failure_rows = [row for row in head_rows if row["failure_group"] != "success"]
            elif failure_group == "sequence_failure":
                failure_rows = [row for row in head_rows if row["failure_group"] in {"repeat", "omission"}]
            else:
                failure_rows = [row for row in head_rows if row["failure_group"] == failure_group]
            if not failure_rows:
                continue
            result = _comparison(
                np.asarray([row[metric] for row in success_rows], dtype=np.float64),
                np.asarray([row[metric] for row in failure_rows], dtype=np.float64),
                failure_high=failure_high,
                rng=rng,
                iterations=args.bootstrap_iterations,
            )
            comparisons.append(
                {"layer": layer, "head": head, "failure_group": failure_group, "metric": metric, **result}
            )

    summaries.sort(
        key=lambda row: (
            not row["text_mass_pass"],
            row["paper_aeam_cost_mean"] is None,
            row["paper_aeam_cost_mean"] if row["paper_aeam_cost_mean"] is not None else row["preliminary_nonpaper_score"],
        )
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "head_summary.json").write_text(
        json.dumps(
            {
                "split": args.split,
                "samples_with_metrics": len({row["id"] for row in rows}),
                "heads": len(summaries),
                "paper_criterion_available": any(row["paper_alignment_samples"] for row in summaries),
                "paper_tau": args.paper_tau,
                "min_text_mass_dev_threshold": args.min_text_mass,
                "warning": "preliminary_nonpaper_score is only a smoke ranking when forced alignment is absent.",
                "label_source": str(args.evaluated_samples) if args.evaluated_samples else str(args.manifest),
                "ranking": summaries,
                "comparisons": comparisons,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    if summaries:
        with (output / "head_summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    if comparisons:
        with (output / "group_comparisons.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
    print(json.dumps({"samples": len({row["id"] for row in rows}), "heads": len(summaries)}, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="phase0_attention/data/diagnostic_manifest.jsonl")
    parser.add_argument("--head_metrics", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", default="calibration")
    parser.add_argument("--paper_tau", type=float, default=1.0)
    parser.add_argument("--min_text_mass", type=float, default=0.01)
    parser.add_argument("--bootstrap_iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--heads", help="Optional comma-separated layer:head filter")
    parser.add_argument(
        "--evaluated_samples",
        help="Same-run ASR/manual labels; overrides stale labels embedded in the source manifest.",
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
