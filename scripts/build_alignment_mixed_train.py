#!/usr/bin/env python3
"""Build the locked hard/ordinary mixture used by alignment reward runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard", default="/opt/data/private/jsj/zh_hardcase_augmented_x10.grpo.jsonl")
    parser.add_argument(
        "--ordinary",
        default="/opt/data/private/jsj/Qwen3-TTS-main/data/minds14_qwen3tts_all/all_grpo.jsonl",
    )
    parser.add_argument("--output", default="data/alignment_train_hard4000_ordinary502_seed20260729.jsonl")
    parser.add_argument("--seed", type=int, default=20260729)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    hard_path, ordinary_path = Path(args.hard), Path(args.ordinary)
    hard = read_jsonl(hard_path)
    ordinary = []
    for row in read_jsonl(ordinary_path):
        if not str(row.get("source_path", "")).startswith("zh-CN"):
            continue
        ordinary.append(
            {
                **row,
                "language": "Chinese",
                "category": "ordinary_control",
                "difficulty": "ordinary",
                "tags": ["ordinary_control", "minds14_zh_cn"],
            }
        )
    rows = [({**row, "mixture_source": "hard"}) for row in hard]
    rows.extend({**row, "mixture_source": "ordinary"} for row in ordinary)
    random.Random(args.seed).shuffle(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    report = {
        "seed": args.seed,
        "samples": len(rows),
        "hard_samples": len(hard),
        "ordinary_samples": len(ordinary),
        "ordinary_fraction": len(ordinary) / len(rows),
        "hard_input": str(hard_path.resolve()),
        "hard_sha256": digest(hard_path),
        "ordinary_input": str(ordinary_path.resolve()),
        "ordinary_sha256": digest(ordinary_path),
        "output": str(output.resolve()),
        "output_sha256": digest(output),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
