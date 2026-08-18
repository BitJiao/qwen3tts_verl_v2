#!/usr/bin/env python3
"""Add deterministic adjacent-repeat and EOS fields to a JSONL manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from recipe.qwen3_tts.sequence_structure import annotate_sequence_structure


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output.exists() or args.manifest.exists():
        raise FileExistsError("refusing to overwrite structure annotation outputs")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as target:
        for line_number, line in enumerate(source, start=1):
            row = json.loads(line)
            if "sequence_structure" in row:
                raise ValueError(f"{args.input}:{line_number} already contains sequence_structure")
            structure = annotate_sequence_structure(row.get("text", ""))
            row["sequence_structure"] = structure
            counts["samples"] += 1
            counts["repeat_samples"] += int(bool(structure["repeat_runs"]))
            counts[f"mixture:{row.get('mixture_source', 'unknown')}"] += 1
            target.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "input": str(args.input.resolve()),
        "input_sha256": file_sha256(args.input),
        "output": str(args.output.resolve()),
        "output_sha256": file_sha256(args.output),
        **dict(counts),
    }
    args.manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
