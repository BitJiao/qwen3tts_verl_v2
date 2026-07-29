#!/usr/bin/env python3
"""Plot paper-style Attention Sweeping costs for all layer/head candidates."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run(args: argparse.Namespace) -> None:
    by_head = defaultdict(list)
    for row in _read_jsonl(Path(args.head_metrics)):
        by_head[(int(row["layer"]), int(row["head"]))].append(row)
    selected = {
        tuple(int(value) for value in item.split(":"))
        for item in args.selected_heads.split(",")
        if item
    }
    points = []
    for key, rows in by_head.items():
        points.append(
            {
                "key": key,
                "entropy": float(np.mean([row["entropy_cost"] for row in rows])),
                "alignment": float(np.mean([row["alignment_cost_paper"] for row in rows])),
                "mass": float(np.mean([row["target_text_attention_mass_mean"] for row in rows])),
            }
        )
    figure, axis = plt.subplots(figsize=(7.2, 5.6))
    ordinary = [point for point in points if point["key"] not in selected]
    axis.scatter(
        [max(point["alignment"], 1e-6) for point in ordinary],
        [max(point["entropy"], 1e-6) for point in ordinary],
        c=[point["key"][0] for point in ordinary],
        cmap="viridis",
        s=15,
        alpha=0.6,
        linewidths=0,
        label="other heads",
    )
    for point in points:
        if point["key"] not in selected:
            continue
        layer, head = point["key"]
        axis.scatter(point["alignment"], point["entropy"], c="crimson", s=65, marker="x")
        axis.annotate(f"L{layer}H{head}", (point["alignment"], point["entropy"]), xytext=(5, 4), textcoords="offset points")
    x = np.logspace(-6, np.log10(max(2.0 * args.paper_tau - 1e-4, 1e-3)), 500)
    y = 2.0 * args.paper_tau - x
    valid = y > 0
    axis.plot(x[valid], y[valid], color="seagreen", linewidth=1.2, label=f"paper tau={args.paper_tau:g}")
    axis.set_xscale("log", base=10)
    axis.set_yscale("log", base=2)
    axis.set_xlabel("mean paper alignment cost")
    axis.set_ylabel("mean entropy cost")
    axis.set_title("Qwen3-TTS all-layer Attention Sweeping (16 ground-truth pairs)")
    axis.legend(loc="best")
    figure.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head_metrics", required=True)
    parser.add_argument("--selected_heads", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--paper_tau", type=float, default=1.0)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
