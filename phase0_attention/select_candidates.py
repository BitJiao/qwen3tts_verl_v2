#!/usr/bin/env python3
"""Lock top-K AEAM candidates from ground-truth sweeping with bootstrap CIs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _mean_ci(values: np.ndarray, rng: np.random.Generator, iterations: int) -> list[float]:
    boot = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        boot[index] = values[rng.integers(0, values.size, values.size)].mean()
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def run(args: argparse.Namespace) -> None:
    by_head = defaultdict(list)
    for row in _read_jsonl(Path(args.head_metrics)):
        if row.get("aeam_cost_paper") is not None:
            by_head[(int(row["layer"]), int(row["head"]))].append(row)
    rng = np.random.default_rng(args.seed)
    heads = []
    metric_names = (
        "aeam_cost_paper",
        "entropy_cost",
        "normalized_entropy",
        "target_text_attention_mass_mean",
        "monotonic_violation_rate",
        "argmax_coverage",
        "endpoint_gap",
    )
    for (layer, head), rows in sorted(by_head.items()):
        summary = {"layer": layer, "head": head, "samples": len(rows)}
        for metric in metric_names:
            values = np.asarray([row[metric] for row in rows], dtype=np.float64)
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_ci95"] = _mean_ci(values, rng, args.bootstrap_iterations)
        costs = np.asarray([row["aeam_cost_paper"] for row in rows], dtype=np.float64)
        summary["per_sample_paper_tau_pass_rate"] = float(np.mean(costs < 2.0 * args.paper_tau))
        summary["average_paper_tau_pass"] = bool(costs.mean() < 2.0 * args.paper_tau)
        summary["text_mass_pass"] = bool(
            summary["target_text_attention_mass_mean_mean"] >= args.min_text_mass
        )
        heads.append(summary)
    eligible = [row for row in heads if row["average_paper_tau_pass"] and row["text_mass_pass"]]
    eligible.sort(key=lambda row: row["aeam_cost_paper_mean"])
    result = {
        "selection_data": "ground-truth teacher-forced AEAM sweep only",
        "samples": len(next(iter(by_head.values()))) if by_head else 0,
        "heads_scanned": len(heads),
        "paper_tau": args.paper_tau,
        "min_target_text_mass_dev_threshold": args.min_text_mass,
        "top_k": args.top_k,
        "bootstrap_iterations": args.bootstrap_iterations,
        "bootstrap_seed": args.seed,
        "selected_heads_cli": ",".join(
            f"{row['layer']}:{row['head']}" for row in eligible[: args.top_k]
        ),
        "selected": eligible[: args.top_k],
        "eligible": eligible,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_heads_cli": result["selected_heads_cli"], "eligible": len(eligible)}))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head_metrics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--paper_tau", type=float, default=1.0)
    parser.add_argument("--min_text_mass", type=float, default=0.1)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--bootstrap_iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260727)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
