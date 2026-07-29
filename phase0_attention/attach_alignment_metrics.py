#!/usr/bin/env python3
"""Add the formal ACI alignment/AEAM costs to streamed head records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from phase0_attention.aci_metrics import aci_alignment_cost_from_centers


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run(args: argparse.Namespace) -> None:
    alignments = {row["id"]: row for row in _read_jsonl(Path(args.alignments))}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"rows": 0, "paper_available": 0, "paper_unavailable": 0}
    with output.open("w", encoding="utf-8") as handle:
        for row in _read_jsonl(Path(args.head_metrics)):
            row = dict(row)
            reference = alignments.get(row["id"])
            try:
                if reference is None:
                    raise ValueError("forced alignment missing")
                paper, corrected = aci_alignment_cost_from_centers(
                    np.asarray(row["centers"], dtype=np.float64),
                    int(row["text_tokens"]),
                    np.asarray(reference["reference_alignment"], dtype=np.float64),
                )
                row["alignment_cost_paper"] = paper
                row["alignment_cost_corrected"] = corrected
                row["aeam_cost_paper"] = float(row["entropy_cost"] + paper)
                row["paper_alignment_status"] = "ok"
                counts["paper_available"] += 1
            except ValueError as exc:
                row["alignment_cost_paper"] = None
                row["alignment_cost_corrected"] = None
                row["aeam_cost_paper"] = None
                row["paper_alignment_status"] = str(exc)
                counts["paper_unavailable"] += 1
            counts["rows"] += 1
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(counts))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head_metrics", required=True)
    parser.add_argument("--alignments", required=True)
    parser.add_argument("--output", required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
