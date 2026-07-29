#!/usr/bin/env python3
"""Build a deterministic hard/control Phase-0 manifest from completed Base runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _read_official(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.rstrip("\n")
            if not line or line.startswith("utt\t") or line.startswith("WER:"):
                continue
            fields = line.split("\t")
            if len(fields) != 7:
                raise ValueError(f"{path}:{line_number}: expected seven fields, got {len(fields)}")
            wav, wer, reference, hypothesis, ins, deletion, substitution = fields
            rows[Path(wav).stem] = {
                "official_utterance_error_rate": float(wer),
                "reference": reference,
                "asr_transcript": hypothesis.replace(" ", ""),
                "official_insertion_rate": float(ins),
                "official_deletion_rate": float(deletion),
                "official_substitution_rate": float(substitution),
            }
    return rows


def _tokens(text: str) -> list[str]:
    return [
        char
        for char in text
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    ]


def _align(reference: list[str], hypothesis: list[str]) -> tuple[dict[str, int], list[dict[str, str | None]]]:
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    costs = [[0] * columns for _ in range(rows)]
    back = [[0] * columns for _ in range(rows)]
    for i in range(1, rows):
        costs[i][0], back[i][0] = i, 1
    for j in range(1, columns):
        costs[0][j], back[0][j] = j, 2
    for i in range(1, rows):
        for j in range(1, columns):
            diagonal = costs[i - 1][j - 1] + int(reference[i - 1] != hypothesis[j - 1])
            deletion = costs[i - 1][j] + 1
            insertion = costs[i][j - 1] + 1
            best = min(diagonal, deletion, insertion)
            costs[i][j] = best
            back[i][j] = 0 if diagonal == best else (1 if deletion == best else 2)

    operations: list[dict[str, str | None]] = []
    counts = {"substitutions": 0, "deletions": 0, "insertions": 0}
    i, j = len(reference), len(hypothesis)
    while i or j:
        action = back[i][j]
        if i and j and action == 0:
            operation = "equal" if reference[i - 1] == hypothesis[j - 1] else "substitute"
            if operation == "substitute":
                counts["substitutions"] += 1
            operations.append({"operation": operation, "reference": reference[i - 1], "hypothesis": hypothesis[j - 1]})
            i -= 1
            j -= 1
        elif i and (j == 0 or action == 1):
            counts["deletions"] += 1
            operations.append({"operation": "delete", "reference": reference[i - 1], "hypothesis": None})
            i -= 1
        else:
            counts["insertions"] += 1
            operations.append({"operation": "insert", "reference": None, "hypothesis": hypothesis[j - 1]})
            j -= 1
    operations.reverse()
    return counts, operations


def _tone3(text: str) -> list[str] | None:
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return None
    return lazy_pinyin(
        "".join(_tokens(text)),
        style=Style.TONE3,
        neutral_tone_with_five=True,
        errors=lambda value: list(value),
    )


def _classify(counts: dict[str, int]) -> str:
    substitution, deletion, insertion = (counts["substitutions"], counts["deletions"], counts["insertions"])
    if substitution + deletion + insertion == 0:
        return "success"
    if insertion > 0 and deletion == 0:
        return "repeat_or_insertion"
    if deletion > 0 and insertion == 0:
        return "omission"
    if insertion > deletion:
        return "repeat_or_insertion_mixed"
    if deletion > insertion:
        return "omission_mixed"
    return "substitution_or_balanced_mixed"


def _enrich(manifest: dict[str, Any], official: dict[str, Any], source: str, seed: int) -> dict[str, Any]:
    reference = _tokens(official["reference"])
    hypothesis = _tokens(official["asr_transcript"])
    counts, edit_path = _align(reference, hypothesis)
    reference_tone3 = _tone3(official["reference"])
    hypothesis_tone3 = _tone3(official["asr_transcript"])
    return {
        "id": str(manifest["id"]),
        "source": source,
        "text": manifest["text"],
        "ref_text": manifest.get("ref_text"),
        "ref_audio": manifest.get("ref_audio"),
        "base_audio": manifest.get("wav_path"),
        "language": manifest.get("language", "Chinese"),
        "duration": manifest.get("duration"),
        "diagnostic_seed": seed,
        "base_generation_seed": None,
        "base_generation_seed_provenance": "The legacy 4-worker run seeded each worker once; per-sample RNG states were not recorded.",
        "asr_transcript": official["asr_transcript"],
        "reference_tone3_pinyin": reference_tone3,
        "hypothesis_tone3_pinyin": hypothesis_tone3,
        **counts,
        "reference_length": len(reference),
        "edit_path": edit_path,
        "official_utterance_error_rate": official["official_utterance_error_rate"],
        "official_insertion_rate": official["official_insertion_rate"],
        "official_deletion_rate": official["official_deletion_rate"],
        "official_substitution_rate": official["official_substitution_rate"],
        "provisional_failure_label": _classify(counts),
        "manual_failure_label": None,
        "manual_label_status": "pending",
        "token_boundaries": None,
    }


def _choose_target_lengths(hard: list[dict[str, Any]], count: int) -> list[int]:
    lengths = sorted(len(_tokens(row["text"])) for row in hard)
    if count <= 0 or count > len(lengths):
        raise ValueError(f"control_count must be in [1, {len(lengths)}], got {count}")
    if count == 1:
        return [lengths[len(lengths) // 2]]
    return [lengths[round(index * (len(lengths) - 1) / (count - 1))] for index in range(count)]


def _synthetic_controls(
    hard: list[dict[str, Any]],
    control_manifest: list[dict[str, Any]],
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Concatenate ordinary sentences to cover the hard-set length distribution."""
    rng = random.Random(seed + 17)
    pool = [dict(row) for row in control_manifest]
    rng.shuffle(pool)
    pool_lengths = {str(row["id"]): len(_tokens(str(row["text"]))) for row in pool}
    max_component_length = max(pool_lengths.values())
    cursor = 0
    controls: list[dict[str, Any]] = []
    for index, target_length in enumerate(_choose_target_lengths(hard, count)):
        components: list[dict[str, Any]] = []
        current_length = 0
        while current_length < target_length:
            remaining = target_length - current_length
            used_ids = {str(item["id"]) for item in components}
            if remaining <= max_component_length:
                candidates = [row for row in pool if str(row["id"]) not in used_ids]
                component = min(
                    candidates,
                    key=lambda row: (abs(pool_lengths[str(row["id"])] - remaining), str(row["id"])),
                )
            else:
                if cursor >= len(pool):
                    rng.shuffle(pool)
                    cursor = 0
                component = pool[cursor]
                cursor += 1
                if str(component["id"]) in used_ids:
                    continue
            components.append(component)
            current_length += pool_lengths[str(component["id"])]
        prompt = components[0]
        text = "；".join(str(component["text"]).rstrip("。！？；") for component in components) + "。"
        controls.append(
            {
                "id": f"length-control-{index:04d}",
                "source": "length_matched_control",
                "source_component_ids": [str(component["id"]) for component in components],
                "matched_hard_character_length": target_length,
                "text": text,
                "ref_text": prompt.get("ref_text"),
                "ref_audio": prompt.get("ref_audio"),
                "base_audio": None,
                "language": "Chinese",
                "duration": None,
                "diagnostic_seed": seed + 100000 + index,
                "base_generation_seed": None,
                "base_generation_seed_provenance": "Pending deterministic Phase-0 Base rerun.",
                "asr_transcript": None,
                "reference_tone3_pinyin": _tone3(text),
                "hypothesis_tone3_pinyin": None,
                "substitutions": None,
                "deletions": None,
                "insertions": None,
                "reference_length": len(_tokens(text)),
                "edit_path": None,
                "official_utterance_error_rate": None,
                "official_insertion_rate": None,
                "official_deletion_rate": None,
                "official_substitution_rate": None,
                "provisional_failure_label": "pending_generation",
                "manual_failure_label": None,
                "manual_label_status": "pending",
                "token_boundaries": None,
            }
        )
    return controls


def _assign_splits(rows: list[dict[str, Any]], calibration_size: int, rng: random.Random) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        label = row["provisional_failure_label"]
        if label == "success":
            group = "success"
        elif label.startswith("repeat"):
            group = "repeat"
        elif label.startswith("omission"):
            group = "omission"
        else:
            group = "other_failure"
        if row["source"] == "hard":
            groups[group].append(row)
        row["split"] = "test"

    quotas = {name: calibration_size // 4 for name in ("success", "repeat", "omission", "other_failure")}
    quotas["other_failure"] += calibration_size - sum(quotas.values())
    selected: list[dict[str, Any]] = []
    for name, quota in quotas.items():
        candidates = sorted(groups[name], key=lambda row: row["id"])
        rng.shuffle(candidates)
        if len(candidates) < quota:
            raise ValueError(f"not enough {name} samples for calibration: {len(candidates)} < {quota}")
        selected.extend(candidates[:quota])
    for row in selected:
        row["split"] = "calibration"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args: argparse.Namespace) -> None:
    hard_manifest_path = Path(args.hard_manifest).resolve()
    hard_official_path = Path(args.hard_official).resolve()
    control_manifest_path = Path(args.control_manifest).resolve()
    control_official_path = Path(args.control_official).resolve()
    output = Path(args.output).resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {output}")

    hard_manifest = _read_jsonl(hard_manifest_path)
    hard_official = _read_official(hard_official_path)
    control_manifest = _read_jsonl(control_manifest_path)
    control_official = _read_official(control_official_path)
    rng = random.Random(args.seed)

    hard = [
        _enrich(row, hard_official[str(row["id"])], "hard", args.seed + index)
        for index, row in enumerate(hard_manifest)
        if str(row["id"]) in hard_official
    ]
    # Existing standard-set audio is shorter than the hard set. Build new
    # ordinary-text controls and mark them for deterministic Base generation.
    controls = _synthetic_controls(hard, control_manifest, args.control_count, args.seed)
    rows = hard + controls
    _assign_splits(rows, args.calibration_size, rng)
    rows.sort(key=lambda row: (row["split"] != "calibration", row["source"] != "hard", row["id"]))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {
        "schema_version": 1,
        "rows": len(rows),
        "hard_rows": len(hard),
        "control_rows": len(controls),
        "calibration_rows": sum(row["split"] == "calibration" for row in rows),
        "test_rows": sum(row["split"] == "test" for row in rows),
        "seed": args.seed,
        "output_sha256": _sha256(output),
        "inputs": {
            str(path): _sha256(path)
            for path in (hard_manifest_path, hard_official_path, control_manifest_path, control_official_path)
        },
        "warning": "Provisional ASR edit labels are not manual failure labels. Test remains locked after manual adjudication.",
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard_manifest", default="results/seedtts_base_zh_hardcase/manifest.jsonl")
    parser.add_argument("--hard_official", default="results/seedtts_base_zh_hardcase/official_wer.txt")
    parser.add_argument("--control_manifest", default="results/seedtts_base_zh_meta/manifest.jsonl")
    parser.add_argument("--control_official", default="results/seedtts_base_zh_meta/official_wer.txt")
    parser.add_argument("--output", default="phase0_attention/data/diagnostic_manifest.jsonl")
    parser.add_argument("--control_count", type=int, default=200)
    parser.add_argument("--calibration_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--overwrite", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
