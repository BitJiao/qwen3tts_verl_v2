#!/usr/bin/env python3
"""Build the locked hardcase/curated-text mixture for alignment experiments."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not str(row.get("text", "")).strip():
                raise ValueError(f"{path}:{line_number}: missing text")
            rows.append(row)
    return rows


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hard", default="/opt/data/private/jsj/zh_hardcase_augmented_x10.grpo.jsonl"
    )
    parser.add_argument(
        "--curated", default="/opt/data/private/jsj/zh_poetry_broadcast_chat_2000.grpo.jsonl"
    )
    parser.add_argument(
        "--ref-audio",
        default="/opt/data/private/jsj/Qwen3-TTS-main/data/minds14_qwen3tts/wavs/zh-CN/ref.wav",
    )
    parser.add_argument(
        "--output", default="data/alignment_train_hard4000_curated2000_seed20260729.jsonl"
    )
    parser.add_argument("--seed", type=int, default=20260729)
    args = parser.parse_args()

    hard_path = Path(args.hard).expanduser().resolve()
    curated_path = Path(args.curated).expanduser().resolve()
    ref_audio = Path(args.ref_audio).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not ref_audio.is_file():
        raise FileNotFoundError(f"reference audio not found: {ref_audio}")

    hard = read_jsonl(hard_path)
    curated = read_jsonl(curated_path)
    hard_texts = {str(row["text"]) for row in hard}
    curated_texts = [str(row["text"]) for row in curated]
    if len(hard_texts) != len(hard):
        raise ValueError("hardcase input contains duplicate text")
    if len(set(curated_texts)) != len(curated):
        raise ValueError("curated input contains duplicate text")
    overlap = hard_texts.intersection(curated_texts)
    if overlap:
        raise ValueError(f"hardcase and curated inputs overlap by {len(overlap)} texts")

    rows = [{**row, "mixture_source": "hardcase"} for row in hard]
    rows.extend(
        {
            **row,
            "ref_audio": str(ref_audio),
            "language": "Chinese",
            "mixture_source": "curated_ordinary",
        }
        for row in curated
    )
    random.Random(args.seed).shuffle(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )

    report = {
        "seed": args.seed,
        "samples": len(rows),
        "hard_samples": len(hard),
        "curated_samples": len(curated),
        "curated_fraction": len(curated) / len(rows),
        "curated_categories": dict(
            sorted(collections.Counter(str(row.get("category")) for row in curated).items())
        ),
        "reference_audio": str(ref_audio),
        "reference_audio_sha256": digest(ref_audio),
        "reference_mode": "speaker embedding only; ref_text intentionally absent",
        "hard_input": str(hard_path),
        "hard_sha256": digest(hard_path),
        "curated_input": str(curated_path),
        "curated_sha256": digest(curated_path),
        "output": str(output),
        "output_sha256": digest(output),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
