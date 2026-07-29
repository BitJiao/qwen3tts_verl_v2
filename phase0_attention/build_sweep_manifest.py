#!/usr/bin/env python3
"""Build a deterministic Seed-TTS ground-truth set for faithful Attention Sweeping."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def run(args: argparse.Namespace) -> None:
    meta = Path(args.meta).resolve()
    rows = []
    for line in meta.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample_id, ref_text, ref_audio, text = line.split("|")[:4]
        target_audio = meta.parent / "wavs" / f"{Path(sample_id).stem}.wav"
        prompt_audio = Path(ref_audio)
        if not prompt_audio.is_absolute():
            prompt_audio = meta.parent / prompt_audio
        if target_audio.is_file() and prompt_audio.is_file():
            rows.append(
                {
                    "id": Path(sample_id).stem,
                    "text": text,
                    "ref_text": ref_text,
                    "ref_audio": str(prompt_audio.resolve()),
                    "target_audio": str(target_audio.resolve()),
                    "language": "Chinese",
                    "split": "aeam_sweep_calibration",
                    "run_failure_label": "success",
                    "pair_provenance": "Seed-TTS ground-truth target waveform and official transcript",
                }
            )
    rows.sort(key=lambda row: (len(row["text"]), row["id"]))
    if len(rows) < args.count:
        raise ValueError(f"only {len(rows)} ground-truth pairs available, requested {args.count}")
    indices = [round(index * (len(rows) - 1) / (args.count - 1)) for index in range(args.count)]
    selected = [rows[index] for index in indices]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(json.dumps({"samples": len(selected), "sha256": digest, "output": str(output)}))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", default="data/seed-tts-eval/zh/meta.lst")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--output", default="phase0_attention/data/aeam_sweep_manifest.jsonl")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
