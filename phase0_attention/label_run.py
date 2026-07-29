#!/usr/bin/env python3
"""Attach official ASR/edit labels and pinyin metrics to one capture run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from phase0_attention.build_diagnostic_manifest import _align, _classify, _read_official, _tone3, _tokens


def _without_tone(tokens: list[str] | None) -> list[str] | None:
    if tokens is None:
        return None
    return [token[:-1] if token and token[-1].isdigit() else token for token in tokens]


def _rate(reference: list[str] | None, hypothesis: list[str] | None) -> tuple[int | None, int | None, float | None]:
    if reference is None or hypothesis is None:
        return None, None, None
    counts, _ = _align(reference, hypothesis)
    distance = sum(counts.values())
    return distance, len(reference), distance / max(len(reference), 1)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run(args: argparse.Namespace) -> None:
    samples_path = Path(args.samples)
    official_path = Path(args.official_wer)
    output_path = Path(args.output)
    official = _read_official(official_path)
    rows = []
    for sample in _read_jsonl(samples_path):
        sample_id = str(sample["id"])
        if sample_id not in official:
            raise KeyError(f"official result missing sample {sample_id}")
        score = official[sample_id]
        reference = _tokens(score["reference"])
        hypothesis = _tokens(score["asr_transcript"])
        counts, edit_path = _align(reference, hypothesis)
        ref_tone3 = _tone3(score["reference"])
        hyp_tone3 = _tone3(score["asr_transcript"])
        pinyin_distance, pinyin_length, pinyin_per = _rate(_without_tone(ref_tone3), _without_tone(hyp_tone3))
        tone3_distance, tone3_length, tone3_per = _rate(ref_tone3, hyp_tone3)
        rows.append(
            {
                **sample,
                "asr_transcript": score["asr_transcript"],
                "substitutions": counts["substitutions"],
                "deletions": counts["deletions"],
                "insertions": counts["insertions"],
                "reference_length": len(reference),
                "edit_path": edit_path,
                "official_utterance_error_rate": score["official_utterance_error_rate"],
                "official_insertion_rate": score["official_insertion_rate"],
                "official_deletion_rate": score["official_deletion_rate"],
                "official_substitution_rate": score["official_substitution_rate"],
                "reference_tone3_pinyin": ref_tone3,
                "hypothesis_tone3_pinyin": hyp_tone3,
                "pinyin_distance": pinyin_distance,
                "pinyin_length": pinyin_length,
                "pinyin_per": pinyin_per,
                "tone3_distance": tone3_distance,
                "tone3_length": tone3_length,
                "tone3_per": tone3_per,
                "run_failure_label": _classify(counts),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    ref_total = sum(row["reference_length"] for row in rows)
    summary = {
        "samples": len(rows),
        "seedtts_official_macro_error_rate": float(np.mean([row["official_utterance_error_rate"] for row in rows])),
        "corpus_error_rate": sum(row["substitutions"] + row["deletions"] + row["insertions"] for row in rows) / max(ref_total, 1),
        "corpus_substitution_rate": sum(row["substitutions"] for row in rows) / max(ref_total, 1),
        "corpus_deletion_rate": sum(row["deletions"] for row in rows) / max(ref_total, 1),
        "corpus_insertion_rate": sum(row["insertions"] for row in rows) / max(ref_total, 1),
        "pinyin_per_macro": float(np.mean([row["pinyin_per"] for row in rows if row["pinyin_per"] is not None])),
        "pinyin_per_corpus": sum(row["pinyin_distance"] for row in rows if row["pinyin_distance"] is not None)
        / max(sum(row["pinyin_length"] for row in rows if row["pinyin_length"] is not None), 1),
        "tone3_per_macro": float(np.mean([row["tone3_per"] for row in rows if row["tone3_per"] is not None])),
        "tone3_per_corpus": sum(row["tone3_distance"] for row in rows if row["tone3_distance"] is not None)
        / max(sum(row["tone3_length"] for row in rows if row["tone3_length"] is not None), 1),
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--official_wer", required=True)
    parser.add_argument("--output", required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
