#!/usr/bin/env python3
"""Dev-select and test the reset detector on deterministic synthetic cases."""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from recipe.qwen3_tts.segmental_alignment import detect_repeated_segment


TOKENS = (
    "ba1", "pa2", "ma3", "fa4", "da1", "ta2", "na3", "la4",
    "ge1", "ke2", "he3", "ji4", "qi1", "xi2", "zhi3", "chi4",
)


@dataclass(frozen=True)
class Case:
    case_id: str
    split: str
    kind: str
    expected_repeat: bool
    reference: tuple[str, ...]
    hypothesis: tuple[str, ...]


def build_cases(seed: int, per_kind_per_split: int) -> list[Case]:
    rng = random.Random(seed)
    rows: list[Case] = []
    for split in ("dev", "test"):
        for index in range(per_kind_per_split):
            length = rng.randint(6, 10)
            reference = tuple(rng.sample(TOKENS, length))
            start = rng.randint(0, length - 3)
            width = rng.randint(2, min(4, length - start))
            end = start + width
            insertion_at = rng.randint(end, length)
            repeated = reference[start:end]
            variants = {
                "local_repeat": (
                    reference[:insertion_at] + repeated + reference[insertion_at:], True
                ),
                "whole_repeat": (reference + reference, True),
                "ordinary_insertion": (
                    reference[:insertion_at] + (f"noise{index}",) + reference[insertion_at:], False
                ),
                "omission": (reference[:start] + reference[end:], False),
                "homophone_substitution": (reference, False),
                "nonhomophone_substitution": (
                    reference[:start] + (f"other{index}",) + reference[start + 1 :], False
                ),
                "normal": (reference, False),
            }
            for kind, (hypothesis, expected) in variants.items():
                rows.append(
                    Case(
                        case_id=f"{split}-{kind}-{index:03d}",
                        split=split,
                        kind=kind,
                        expected_repeat=expected,
                        reference=reference,
                        hypothesis=hypothesis,
                    )
                )
    return rows


def evaluate(cases: list[Case], params: dict) -> tuple[dict, list[dict]]:
    counts = Counter()
    rows = []
    for case in cases:
        result = detect_repeated_segment(case.reference, case.hypothesis, **params)
        predicted = result.detected
        counts["tp" if predicted and case.expected_repeat else
               "fp" if predicted else
               "fn" if case.expected_repeat else "tn"] += 1
        rows.append({**asdict(case), "predicted_repeat": predicted, **result.to_dict()})
    tp, fp, fn, tn = (counts[name] for name in ("tp", "fp", "fn", "tn"))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "samples": len(cases), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
    }, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default="results/reset_detector_validation_seed20260729")
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--per_kind_per_split", type=int, default=32)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    cases = build_cases(args.seed, args.per_kind_per_split)
    dev = [case for case in cases if case.split == "dev"]
    test = [case for case in cases if case.split == "test"]
    candidates = []
    for reset_penalty, min_gain, min_matches in itertools.product(
        (0.75, 1.0, 1.25, 1.5), (0.25, 0.5, 0.75, 1.0), (2, 3, 4)
    ):
        params = {
            "reset_penalty": reset_penalty,
            "min_gain": min_gain,
            "min_reset_matches": min_matches,
            "max_resets": 2,
        }
        metrics, _rows = evaluate(dev, params)
        candidates.append({"params": params, "metrics": metrics})

    # Prefer zero false positives, then recall/F1, then the more conservative setting.
    selected = max(
        candidates,
        key=lambda row: (
            row["metrics"]["fp"] == 0,
            row["metrics"]["recall"],
            row["metrics"]["f1"],
            row["params"]["min_reset_matches"],
            row["params"]["reset_penalty"],
            row["params"]["min_gain"],
        ),
    )
    test_metrics, test_rows = evaluate(test, selected["params"])
    summary = {
        "seed": args.seed,
        "selection_policy": "zero dev FP, then recall/F1, then conservative thresholds",
        "dev": selected["metrics"],
        "test": test_metrics,
        "selected_params": selected["params"],
        "limitations": [
            "Synthetic token-level validation is necessary but not a replacement for human-labelled ASR outputs.",
            "Homophone substitution is represented by an unchanged pinyin observation.",
        ],
    }
    (output / "manifest.jsonl").write_text(
        "".join(json.dumps(asdict(case), ensure_ascii=False) + "\n" for case in cases), encoding="utf-8"
    )
    (output / "dev_sweep.json").write_text(
        json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "test_predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in test_rows), encoding="utf-8"
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
