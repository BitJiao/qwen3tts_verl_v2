#!/usr/bin/env python3
"""Export and summarize Base-model errors on Seed-TTS zh/hardcase."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from recipe.qwen3_tts.tone_per_reward import _tone3_edit_stats  # noqa: E402
from recipe.qwen3_tts.wer_sim_reward import _pinyin_tokens  # noqa: E402


def _without_tone(tokens: tuple[frozenset[str], ...]) -> tuple[frozenset[str], ...]:
    return tuple(
        frozenset(re.sub(r"[1-5]$", "", value) for value in alternatives)
        for alternatives in tokens
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _read_official_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\n")
            if not line or line.startswith("utt\t") or line.startswith("WER:"):
                continue
            fields = line.split("\t")
            if len(fields) != 7:
                raise ValueError(f"{path}:{line_number}: expected 7 fields, got {len(fields)}")
            wav_path, wer, reference, hypothesis, ins, deletion, substitution = fields
            rows.append(
                {
                    "id": Path(wav_path).stem,
                    "wav_path": str(Path(wav_path).resolve()),
                    "wer": float(wer),
                    "reference": reference,
                    "hypothesis": hypothesis,
                    "wer_insertion_rate": float(ins),
                    "wer_deletion_rate": float(deletion),
                    "wer_substitution_rate": float(substitution),
                }
            )
    return rows


def _augmentation_metadata(path: Path) -> dict[str, dict[str, Any]]:
    categories: dict[str, Counter[str]] = defaultdict(Counter)
    tags: dict[str, Counter[str]] = defaultdict(Counter)
    difficulties: dict[str, Counter[str]] = defaultdict(Counter)
    rationales: dict[str, list[str]] = defaultdict(list)
    source_texts: dict[str, str] = {}
    for item in _read_jsonl(path):
        source_id = str(item["source_id"])
        source_texts[source_id] = str(item.get("source_text", ""))
        if item.get("category"):
            categories[source_id][str(item["category"])] += 1
        if item.get("difficulty"):
            difficulties[source_id][str(item["difficulty"])] += 1
        tags[source_id].update(str(tag) for tag in item.get("tags", []))
        if item.get("rationale"):
            rationales[source_id].append(str(item["rationale"]))

    result: dict[str, dict[str, Any]] = {}
    for source_id in source_texts:
        result[source_id] = {
            "source_text": source_texts[source_id],
            "category": categories[source_id].most_common(1)[0][0] if categories[source_id] else None,
            "difficulty": difficulties[source_id].most_common(1)[0][0] if difficulties[source_id] else None,
            "tags": [tag for tag, _ in tags[source_id].most_common(5)],
            "rationale_examples": rationales[source_id][:2],
            "metadata_inferred_from_augmented_variants": True,
        }
    return result


def _text_characters(text: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text))


def _repeat_features(text: str) -> dict[str, Any]:
    characters = _text_characters(text)
    best_count = 1
    best_unit = ""
    best_span = 0
    repeated_positions: set[int] = set()
    max_unit_size = min(12, len(characters) // 2)
    for unit_size in range(1, max_unit_size + 1):
        index = 0
        while index + 2 * unit_size <= len(characters):
            unit = characters[index : index + unit_size]
            count = 1
            while characters[
                index + count * unit_size : index + (count + 1) * unit_size
            ] == unit:
                count += 1
            if count >= 2:
                repeated_positions.update(range(index + unit_size, index + count * unit_size))
                span = count * unit_size
                if (count, span) > (best_count, best_span):
                    best_count, best_unit, best_span = count, unit, span
                index += span
            else:
                index += 1
    return {
        "character_count": len(characters),
        "segment_count": len([part for part in re.split(r"[，。！？；,.!?;]+", text) if part.strip()]),
        "erhua_character_count": text.count("\u513f"),
        "max_adjacent_repeat_count": best_count,
        "max_adjacent_repeat_unit": best_unit or None,
        "max_adjacent_repeat_span": best_span,
        "repeated_extra_character_ratio": (
            len(repeated_positions) / len(characters) if characters else 0.0
        ),
    }


def _rate_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(items)
    if not items:
        return {"samples": 0}
    wer_errors = [item for item in items if item["wer"] > 0]
    pronunciation_errors = [item for item in items if item["tone3_per"] > 0]
    return {
        "samples": count,
        "official_wer_macro_percent": 100.0 * mean(item["wer"] for item in items),
        "pinyin_per_macro_percent": 100.0 * mean(item["pinyin_per"] for item in items),
        "tone3_per_macro_percent": 100.0 * mean(item["tone3_per"] for item in items),
        "wer_error_samples": len(wer_errors),
        "wer_error_sample_rate_percent": 100.0 * len(wer_errors) / count,
        "pronunciation_error_samples": len(pronunciation_errors),
        "pronunciation_error_sample_rate_percent": 100.0 * len(pronunciation_errors) / count,
        "orthographic_asr_only_samples": sum(
            item["error_kind"] == "orthographic_asr_only" for item in items
        ),
        "tone_only_error_samples": sum(item["error_kind"] == "tone_only" for item in items),
    }


def _group_summary(items: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        values = item.get(field)
        if not isinstance(values, list):
            values = [values]
        for value in values:
            if value:
                groups[str(value)].append(item)
    return {
        key: _rate_summary(group)
        for key, group in sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    }


def _length_bucket(character_count: int) -> str:
    if character_count <= 30:
        return "01_<=30"
    if character_count <= 60:
        return "02_31-60"
    if character_count <= 90:
        return "03_61-90"
    return "04_>90"


def _repeat_density_bucket(ratio: float) -> str:
    if ratio < 0.05:
        return "01_<5%"
    if ratio < 0.30:
        return "02_5-30%"
    if ratio < 0.60:
        return "03_30-60%"
    return "04_>=60%"


def _repeat_count_bucket(count: int) -> str:
    if count <= 1:
        return "01_no_adjacent_repeat"
    if count <= 3:
        return "02_2-3"
    if count <= 5:
        return "03_4-5"
    return "04_>=6"


def _erhua_bucket(count: int) -> str:
    if count == 0:
        return "01_0"
    if count <= 2:
        return "02_1-2"
    return "03_>=3"


def analyze(
    official_path: Path,
    manifest_path: Path,
    augmentation_path: Path,
) -> dict[str, Any]:
    rows = _read_official_rows(official_path)
    manifests = {str(item["id"]): item for item in _read_jsonl(manifest_path)}
    augmentation = _augmentation_metadata(augmentation_path)
    if len(rows) != len(manifests):
        raise ValueError(f"row/manifest mismatch: {len(rows)} != {len(manifests)}")

    evaluated: list[dict[str, Any]] = []
    for row in rows:
        utt_id = row["id"]
        manifest = manifests[utt_id]
        if manifest["text"] != row["reference"]:
            raise ValueError(f"reference mismatch for {utt_id}")
        ref_tone3 = _pinyin_tokens(row["reference"])
        hyp_tone3 = _pinyin_tokens(row["hypothesis"])
        tone_stats = _tone3_edit_stats(ref_tone3, hyp_tone3)
        pinyin_stats = _tone3_edit_stats(_without_tone(ref_tone3), _without_tone(hyp_tone3))
        ref_length = max(len(ref_tone3), 1)
        tone3_per = tone_stats.distance / ref_length
        pinyin_per = pinyin_stats.distance / ref_length
        if row["wer"] == 0:
            error_kind = "exact"
        elif tone_stats.distance == 0:
            error_kind = "orthographic_asr_only"
        elif pinyin_stats.distance == 0:
            error_kind = "tone_only"
        else:
            error_kind = "syllable_or_mixed_pronunciation"

        partition = "tongue_twister" if utt_id.startswith("raokouling-") else "repetition_hardcase"
        inferred = augmentation.get(utt_id, {}) if partition == "repetition_hardcase" else {}
        features = _repeat_features(row["reference"])
        evaluated.append(
            {
                **row,
                "dataset_index": int(manifest["index"]),
                "partition": partition,
                "category": inferred.get("category") or partition,
                "difficulty": inferred.get("difficulty") or "hard",
                "tags": inferred.get("tags", []),
                "rationale_examples": inferred.get("rationale_examples", []),
                "metadata_inferred_from_augmented_variants": bool(inferred),
                "prompt_text": manifest.get("ref_text"),
                "prompt_audio": manifest.get("ref_audio"),
                "duration_seconds": manifest.get("duration"),
                "pinyin_per": pinyin_per,
                "tone3_per": tone3_per,
                "tone_delta": tone3_per - pinyin_per,
                "tone3_edits": {
                    "substitutions": tone_stats.substitutions,
                    "deletions": tone_stats.deletions,
                    "insertions": tone_stats.insertions,
                },
                "pinyin_edits": {
                    "substitutions": pinyin_stats.substitutions,
                    "deletions": pinyin_stats.deletions,
                    "insertions": pinyin_stats.insertions,
                },
                "error_kind": error_kind,
                "has_official_wer_error": row["wer"] > 0,
                "has_tone3_error": tone_stats.distance > 0,
                "features": features,
                "length_bucket": _length_bucket(features["character_count"]),
                "repeat_density_bucket": _repeat_density_bucket(
                    features["repeated_extra_character_ratio"]
                ),
                "repeat_count_bucket": _repeat_count_bucket(
                    features["max_adjacent_repeat_count"]
                ),
                "erhua_bucket": _erhua_bucket(features["erhua_character_count"]),
            }
        )

    errors = [item for item in evaluated if item["wer"] > 0]
    errors.sort(key=lambda item: (-item["tone3_per"], -item["wer"], item["dataset_index"]))
    return {
        "metadata": {
            "model": "Qwen3-TTS-12Hz-1.7B-Base",
            "dataset": "Seed-TTS zh/hardcase.lst",
            "selection": "official per-utterance WER > 0",
            "interpretation": {
                "orthographic_asr_only": "WER differs but Tone3 pinyin is identical",
                "tone_only": "base pinyin is identical but Tone3 differs",
                "syllable_or_mixed_pronunciation": "at least one non-tone pinyin edit",
            },
            "official_scores": str(official_path.resolve()),
            "manifest": str(manifest_path.resolve()),
            "augmentation_metadata": str(augmentation_path.resolve()),
        },
        "summary": {
            "overall": _rate_summary(evaluated),
            "by_partition": _group_summary(evaluated, "partition"),
            "by_category": _group_summary(evaluated, "category"),
            "by_tag": _group_summary(evaluated, "tags"),
            "by_length_bucket": _group_summary(evaluated, "length_bucket"),
            "by_repeat_density_bucket": _group_summary(evaluated, "repeat_density_bucket"),
            "by_repeat_count_bucket": _group_summary(evaluated, "repeat_count_bucket"),
            "by_erhua_bucket": _group_summary(evaluated, "erhua_bucket"),
            "error_kind_counts": dict(Counter(item["error_kind"] for item in evaluated)),
            "exported_error_samples": len(errors),
            "exported_pronunciation_error_samples": sum(
                item["tone3_per"] > 0 for item in errors
            ),
            "tone3_edit_totals_on_errors": {
                operation: sum(item["tone3_edits"][operation] for item in errors)
                for operation in ("substitutions", "deletions", "insertions")
            },
        },
        "errors": errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--official",
        type=Path,
        default=REPO_ROOT / "results/seedtts_base_zh_hardcase/official_wer.txt",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "results/seedtts_base_zh_hardcase/manifest.jsonl",
    )
    parser.add_argument(
        "--augmentation",
        type=Path,
        default=Path("/opt/data/private/jsj/zh_hardcase_augmented_x10.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results/base_zh_hardcase_errors.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = analyze(args.official, args.manifest, args.augmentation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = report["summary"]["overall"]
    print(
        f"wrote {args.output}: {summary['wer_error_samples']}/{summary['samples']} WER-error samples, "
        f"{report['summary']['exported_pronunciation_error_samples']} with Tone3 errors"
    )


if __name__ == "__main__":
    main()
