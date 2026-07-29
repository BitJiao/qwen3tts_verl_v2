#!/usr/bin/env python3
"""Aggregate repeated official Seed-TTS evaluations into mean/std tables."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_seedtts_pinyin_tone_er import evaluate  # noqa: E402


@dataclass(frozen=True)
class Run:
    model: str
    seed: int
    dataset: str
    samples: int
    wer: float
    pinyin_per: float | None
    tone3_per: float | None


def _read_wer(path: Path) -> tuple[int, float]:
    values: list[float] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line or line.startswith("utt\t") or line.startswith("WER:"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 7:
                raise ValueError(f"Malformed official WER row in {path}: {line[:120]!r}")
            values.append(float(fields[1]))
    if not values:
        raise ValueError(f"No utterance rows in {path}")
    return len(values), 100.0 * mean(values)


def _format(values: list[float]) -> str:
    deviation = stdev(values) if len(values) > 1 else 0.0
    return f"{mean(values):.3f}% +/- {deviation:.3f}"


def _write_csv(path: Path, rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result",
        action="append",
        nargs=4,
        metavar=("MODEL", "SEED", "DATASET", "OFFICIAL_WER_FILE"),
        required=True,
    )
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs: list[Run] = []
    for model, seed_text, dataset, path_text in args.result:
        seed = int(seed_text)
        path = Path(path_text)
        samples, wer = _read_wer(path)
        pinyin_per: float | None = None
        tone3_per: float | None = None
        if dataset.startswith("zh/"):
            result = evaluate(model, dataset, path)
            if result.samples != samples:
                raise ValueError(
                    f"Chinese metric sample mismatch for {path}: {result.samples} != {samples}"
                )
            pinyin_per = result.pinyin_per
            tone3_per = result.tone3_per
        runs.append(Run(model, seed, dataset, samples, wer, pinyin_per, tone3_per))

    grouped: dict[tuple[str, str], list[Run]] = defaultdict(list)
    model_order: list[str] = []
    for run in runs:
        if run.model not in model_order:
            model_order.append(run.model)
        grouped[(run.model, run.dataset)].append(run)

    expected_datasets = ("zh/meta", "en/meta", "zh/hardcase")
    for model in model_order:
        for dataset in expected_datasets:
            items = grouped[(model, dataset)]
            seeds = sorted(item.seed for item in items)
            if seeds != [1, 2, 3]:
                raise ValueError(f"{model} {dataset}: expected seeds 1,2,3, got {seeds}")

    prefix = args.output_prefix
    raw_csv = prefix.with_name(prefix.name + "_raw.csv")
    summary_csv = prefix.with_suffix(".csv")
    markdown = prefix.with_suffix(".md")

    raw_rows: list[list[object]] = [[
        "model", "seed", "dataset", "samples", "wer_percent",
        "pinyin_per_percent", "tone3_per_percent",
    ]]
    for run in runs:
        raw_rows.append([
            run.model,
            run.seed,
            run.dataset,
            run.samples,
            f"{run.wer:.6f}",
            "" if run.pinyin_per is None else f"{run.pinyin_per:.6f}",
            "" if run.tone3_per is None else f"{run.tone3_per:.6f}",
        ])
    _write_csv(raw_csv, raw_rows)

    summary_rows: list[list[object]] = [[
        "model", "dataset", "runs", "wer_mean_percent", "wer_std_percent",
        "pinyin_per_mean_percent", "pinyin_per_std_percent",
        "tone3_per_mean_percent", "tone3_per_std_percent",
    ]]
    for model in model_order:
        for dataset in expected_datasets:
            items = grouped[(model, dataset)]
            wers = [item.wer for item in items]
            pinyins = [item.pinyin_per for item in items if item.pinyin_per is not None]
            tones = [item.tone3_per for item in items if item.tone3_per is not None]
            summary_rows.append([
                model,
                dataset,
                len(items),
                f"{mean(wers):.6f}",
                f"{stdev(wers):.6f}",
                "" if not pinyins else f"{mean(pinyins):.6f}",
                "" if not pinyins else f"{stdev(pinyins):.6f}",
                "" if not tones else f"{mean(tones):.6f}",
                "" if not tones else f"{stdev(tones):.6f}",
            ])
    _write_csv(summary_csv, summary_rows)

    lines = [
        "# Seed-TTS: five-model comparison over three generation seeds",
        "",
        "Values are mean +/- sample standard deviation over generation seeds 1, 2 and 3. Lower is better.",
        "Chinese uses the official Seed-TTS Paraformer pipeline; English uses Whisper large-v3.",
        "",
        "| Model | zh/meta WER | en/meta WER | zh/hardcase WER |",
        "|---|---:|---:|---:|",
    ]
    for model in model_order:
        values = {
            dataset: [item.wer for item in grouped[(model, dataset)]]
            for dataset in expected_datasets
        }
        lines.append(
            f"| {model} | {_format(values['zh/meta'])} | {_format(values['en/meta'])} "
            f"| {_format(values['zh/hardcase'])} |"
        )

    lines.extend([
        "",
        "## Chinese pronunciation metrics",
        "",
        "| Model | zh/meta Pinyin-PER | zh/meta Tone3-PER | zh/hard Pinyin-PER | zh/hard Tone3-PER |",
        "|---|---:|---:|---:|---:|",
    ])
    for model in model_order:
        zh_meta = grouped[(model, "zh/meta")]
        zh_hard = grouped[(model, "zh/hardcase")]
        lines.append(
            f"| {model} "
            f"| {_format([item.pinyin_per for item in zh_meta if item.pinyin_per is not None])} "
            f"| {_format([item.tone3_per for item in zh_meta if item.tone3_per is not None])} "
            f"| {_format([item.pinyin_per for item in zh_hard if item.pinyin_per is not None])} "
            f"| {_format([item.tone3_per for item in zh_hard if item.tone3_per is not None])} |"
        )

    lines.extend([
        "",
        f"Raw per-seed values: `{raw_csv}`",
        "",
    ])
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines), encoding="utf-8")
    print(markdown.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
