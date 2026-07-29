#!/usr/bin/env python3
"""Summarize Base and ACI calibration runs under all required content metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


CONDITIONS = (
    "dp_top1_rho1",
    "dp_top1_rho2",
    "dp_top1_rho3",
    "dp_top3_rho1",
    "dp_top3_rho2",
    "dp_top3_rho3",
    "argmax_top1_rho2",
    "argmax_top3_rho2",
    "dp_top3_paper_rho",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _row(name: str, run_dir: Path) -> dict[str, Any]:
    summary = _read_json(run_dir / "evaluated_samples.summary.json")
    samples = _read_jsonl(run_dir / "samples.jsonl")
    config = _read_json(run_dir / "config.json") if (run_dir / "config.json").is_file() else {}
    token_counts = np.asarray([row["generated_audio_tokens"] for row in samples], dtype=np.int64)
    durations = np.asarray([row["duration"] for row in samples], dtype=np.float64)
    generation_seconds = np.asarray([row["generation_seconds"] for row in samples], dtype=np.float64)
    return {
        "condition": name,
        "strategy": config.get("strategy", "none"),
        "selected_heads": config.get("selected_heads", "none"),
        "rho": config.get("resolved_rho", "none"),
        **summary,
        "duration_mean": float(durations.mean()),
        "duration_p95": float(np.quantile(durations, 0.95)),
        "max_token_rate": float(np.mean(token_counts >= 2047)),
        "generation_seconds_mean": float(generation_seconds.mean()),
    }


def run(args: argparse.Namespace) -> None:
    root = Path(args.runs_root)
    rows = [_row("Base", Path(args.base_run))]
    rows.extend(_row(name, root / name) for name in CONDITIONS)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "calibration_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "calibration_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    columns = (
        "condition",
        "seedtts_official_macro_error_rate",
        "corpus_error_rate",
        "corpus_substitution_rate",
        "corpus_deletion_rate",
        "corpus_insertion_rate",
        "pinyin_per_macro",
        "tone3_per_macro",
        "duration_mean",
        "max_token_rate",
    )
    labels = ("Condition", "Official", "Corpus", "S", "D", "I", "Pinyin", "Tone3", "Duration", "Max-token")
    lines = ["# ACI calibration summary", "", "| " + " | ".join(labels) + " |", "|" + "---|" * len(labels)]
    for row in rows:
        values = [str(row[columns[0]])]
        values.extend(f"{100.0 * float(row[key]):.3f}%" for key in columns[1:8])
        values.append(f"{float(row['duration_mean']):.2f}s")
        values.append(f"{100.0 * float(row['max_token_rate']):.1f}%")
        lines.append("| " + " | ".join(values) + " |")
    (output / "calibration_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs_root", default="phase1_aci/runs")
    parser.add_argument(
        "--base_run",
        default="phase0_attention/runs/base_eager_calibration_seed20260727_with_centers",
    )
    parser.add_argument("--output_dir", default="phase1_aci/results")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

