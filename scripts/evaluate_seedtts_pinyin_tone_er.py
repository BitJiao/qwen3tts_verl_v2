#!/usr/bin/env python3
"""Compute pinyin error rates from completed official Seed-TTS ASR output."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from recipe.qwen3_tts.wer_sim_reward import (  # noqa: E402
    _pinyin_edit_distance,
    _pinyin_tokens,
)


@dataclass(frozen=True)
class Evaluation:
    model: str
    dataset: str
    samples: int
    official_wer: float
    pinyin_per: float
    tone3_per: float
    tone_delta: float
    tone3_reward: float


def _without_tone(tokens: tuple[frozenset[str], ...]) -> tuple[frozenset[str], ...]:
    return tuple(
        frozenset(re.sub(r"[1-5]$", "", value) for value in alternatives)
        for alternatives in tokens
    )


def _read_official_rows(path: Path) -> list[tuple[float, str, str]]:
    rows: list[tuple[float, str, str]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.rstrip("\n")
            if not line or line.startswith("utt\t") or line.startswith("WER:"):
                continue
            fields = line.split("\t")
            if len(fields) != 7:
                raise ValueError(
                    f"{path}:{line_number}: expected 7 tab-separated fields, got {len(fields)}"
                )
            _, wer, reference, hypothesis, _, _, _ = fields
            rows.append((float(wer), reference, hypothesis))
    if not rows:
        raise ValueError(f"No utterance rows found in {path}")
    return rows


def evaluate(model: str, dataset: str, path: Path) -> Evaluation:
    rows = _read_official_rows(path)
    wers: list[float] = []
    pinyin_rates: list[float] = []
    tone3_rates: list[float] = []
    tone3_rewards: list[float] = []

    for wer, reference, hypothesis in rows:
        ref_tone3 = _pinyin_tokens(reference)
        hyp_tone3 = _pinyin_tokens(hypothesis)
        if not ref_tone3:
            continue

        tone3_rate = _pinyin_edit_distance(ref_tone3, hyp_tone3) / len(ref_tone3)
        ref_pinyin = _without_tone(ref_tone3)
        hyp_pinyin = _without_tone(hyp_tone3)
        pinyin_rate = _pinyin_edit_distance(ref_pinyin, hyp_pinyin) / len(ref_pinyin)

        wers.append(wer)
        pinyin_rates.append(pinyin_rate)
        tone3_rates.append(tone3_rate)
        # This is exactly the clipping used by the GRPO pinyin reward.
        tone3_rewards.append(max(0.0, 1.0 - tone3_rate))

    return Evaluation(
        model=model,
        dataset=dataset,
        samples=len(tone3_rates),
        official_wer=mean(wers) * 100.0,
        pinyin_per=mean(pinyin_rates) * 100.0,
        tone3_per=mean(tone3_rates) * 100.0,
        tone_delta=(mean(tone3_rates) - mean(pinyin_rates)) * 100.0,
        tone3_reward=mean(tone3_rewards) * 100.0,
    )


def _write_csv(path: Path, evaluations: list[Evaluation]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "dataset",
                "samples",
                "official_wer_percent",
                "pinyin_per_no_tone_percent",
                "tone3_per_percent",
                "tone_delta_pp",
                "tone3_reward_mean_percent",
            ]
        )
        for result in evaluations:
            writer.writerow(
                [
                    result.model,
                    result.dataset,
                    result.samples,
                    f"{result.official_wer:.3f}",
                    f"{result.pinyin_per:.3f}",
                    f"{result.tone3_per:.3f}",
                    f"{result.tone_delta:.3f}",
                    f"{result.tone3_reward:.3f}",
                ]
            )


def _write_markdown(path: Path, evaluations: list[Evaluation]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Seed-TTS pinyin-tone error-rate comparison",
        "",
        "All error rates are utterance-level macro averages. Lower is better; Tone3 reward is higher is better.",
        "",
        "| Model | Dataset | N | Official WER | Pinyin-PER (no tone) | Tone3-PER | Tone delta | Tone3 reward |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in evaluations:
        lines.append(
            f"| {result.model} | {result.dataset} | {result.samples} "
            f"| {result.official_wer:.3f}% | {result.pinyin_per:.3f}% "
            f"| {result.tone3_per:.3f}% | {result.tone_delta:+.3f} pp "
            f"| {result.tone3_reward:.3f}% |"
        )
    lines.extend(
        [
            "",
            "`Tone3-PER` uses the same `Style.TONE3`, neutral-tone-as-5 conversion and edit distance as the GRPO pinyin reward.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result",
        action="append",
        nargs=3,
        metavar=("MODEL", "DATASET", "OFFICIAL_WER_FILE"),
        required=True,
    )
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--output-md", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluations = [
        evaluate(model, dataset, Path(path))
        for model, dataset, path in args.result
    ]
    if args.output_csv:
        _write_csv(args.output_csv, evaluations)
    if args.output_md:
        _write_markdown(args.output_md, evaluations)

    print("model\tdataset\tn\twer\tpinyin_per\ttone3_per\ttone_delta\ttone3_reward")
    for result in evaluations:
        print(
            f"{result.model}\t{result.dataset}\t{result.samples}"
            f"\t{result.official_wer:.3f}%\t{result.pinyin_per:.3f}%"
            f"\t{result.tone3_per:.3f}%\t{result.tone_delta:+.3f} pp"
            f"\t{result.tone3_reward:.3f}%"
        )


if __name__ == "__main__":
    main()
