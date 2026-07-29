#!/usr/bin/env python3
"""Validate temporal coverage credit on controlled real-audio corruptions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from recipe.qwen3_tts.temporal_coverage_reward import compute_reward_results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--evaluated-jsonl",
        default="results/seedtts_base_zh_hardcase/evaluated_samples.jsonl",
    )
    parser.add_argument(
        "--output",
        default="results/temporal_coverage_real_audio_validation.json",
    )
    parser.add_argument("--omit-ratio", type=float, default=0.7)
    parser.add_argument("--repeat-start-ratio", type=float, default=0.6)
    return parser.parse_args()


def load_best_sample(path: str) -> dict:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("status") != "ok" or float(row.get("duration", 0.0)) < 5.0:
                continue
            errors = sum(int(row.get(name, 0)) for name in ("substitutions", "deletions", "insertions"))
            rows.append((errors, int(row.get("index", 0)), row))
    if not rows:
        raise RuntimeError(f"no usable real-audio sample in {path}")
    return min(rows)[2]


def negative_frame_summary(frame_rewards: list[float]) -> dict:
    values = np.asarray(frame_rewards[:-1], dtype=np.float32)
    indices = np.flatnonzero(values < 0.0)
    return {
        "count": int(indices.size),
        "first": int(indices[0]) if indices.size else None,
        "last": int(indices[-1]) if indices.size else None,
        "mean_position": float(indices.mean() / max(len(values) - 1, 1)) if indices.size else None,
        "eos": float(frame_rewards[-1]),
    }


def main():
    args = parse_args()
    row = load_best_sample(args.evaluated_jsonl)
    wav, sample_rate = sf.read(row["wav_path"], dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    variants = {
        "original": wav,
        "omit_tail": wav[: int(len(wav) * args.omit_ratio)],
        "repeat_tail": np.concatenate([wav, wav[int(len(wav) * args.repeat_start_ratio) :]]),
    }
    names = list(variants)
    wavs = [variants[name] for name in names]
    codes = [
        torch.zeros((max(1, round(len(value) / sample_rate * 12)), 16), dtype=torch.long)
        for value in wavs
    ]
    sample = {
        "text": row["text"],
        "language": row.get("language", "Chinese"),
        "ref_audio": row.get("ref_audio"),
        "ref_text": row.get("ref_text"),
    }
    results = compute_reward_results(sample, wavs, sample_rate, codes)
    report = {
        "source": {
            "id": row.get("id"),
            "wav_path": row["wav_path"],
            "text": row["text"],
            "prior_asr_errors": {
                name: int(row.get(name, 0))
                for name in ("substitutions", "deletions", "insertions")
            },
        },
        "variants": {},
    }
    for name, wav_value, result in zip(names, wavs, results):
        report["variants"][name] = {
            "duration": len(wav_value) / sample_rate,
            "score": float(result["score"]),
            "diagnostics": result["diagnostics"],
            "negative_frames": negative_frame_summary(result["frame_rewards"]),
        }

    original = report["variants"]["original"]
    omission = report["variants"]["omit_tail"]
    repetition = report["variants"]["repeat_tail"]
    checks = {
        "omission_has_more_deletions": (
            omission["diagnostics"]["deletions"] > original["diagnostics"]["deletions"]
        ),
        "omission_eos_is_negative": omission["negative_frames"]["eos"] < 0.0,
        "omission_score_is_lower": omission["score"] < original["score"],
        "repetition_has_more_insertions": (
            repetition["diagnostics"]["insertions"] > original["diagnostics"]["insertions"]
        ),
        "repetition_score_is_lower": repetition["score"] < original["score"],
        "repetition_has_negative_frames": repetition["negative_frames"]["count"] > 0,
    }
    report["checks"] = checks
    report["passed"] = all(checks.values())

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
