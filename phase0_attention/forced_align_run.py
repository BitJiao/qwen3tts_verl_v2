#!/usr/bin/env python3
"""Create audio-query to TTS-BPE forced-alignment references for a capture run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoProcessor


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _target_token_offsets(processor, text: str) -> list[tuple[int, int]]:
    prefix = "<|im_start|>assistant\n"
    wrapped = f"{prefix}{text}<|im_end|>\n<|im_start|>assistant\n"
    encoded = processor(text=wrapped, return_tensors="pt", return_offsets_mapping=True)
    offsets = encoded["offset_mapping"][0, 3:-5].tolist()
    start = len(prefix)
    return [(max(0, left - start), min(len(text), right - start)) for left, right in offsets]


def _unit_character_spans(text: str, items) -> list[tuple[int, int, float, float]]:
    spans = []
    cursor = 0
    for item in items:
        unit = str(item.text)
        left = text.find(unit, cursor)
        if left < 0:
            # The aligner removes punctuation; tolerate it while preserving order.
            compact_cursor = cursor
            while compact_cursor < len(text) and not text[compact_cursor].isalnum():
                compact_cursor += 1
            left = text.find(unit, compact_cursor)
        if left < 0:
            raise ValueError(f"cannot locate forced-alignment unit {unit!r} after character {cursor}")
        right = left + len(unit)
        spans.append((left, right, float(item.start_time), float(item.end_time)))
        cursor = right
    return spans


def _token_mid_times(
    text: str, offsets: list[tuple[int, int]], items
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    unit_spans = _unit_character_spans(text, items)
    mid_times = np.full(len(offsets), np.nan, dtype=np.float64)
    for token_index, (left, right) in enumerate(offsets):
        overlaps = [
            (start_time, end_time)
            for unit_left, unit_right, start_time, end_time in unit_spans
            if max(left, unit_left) < min(right, unit_right)
        ]
        if overlaps:
            mid_times[token_index] = float(np.mean([(start + end) / 2.0 for start, end in overlaps]))
    known = np.flatnonzero(np.isfinite(mid_times))
    if known.size == 0:
        raise ValueError("no TTS BPE token overlaps any forced-alignment unit")
    missing = np.flatnonzero(~np.isfinite(mid_times))
    mid_times[missing] = np.interp(missing, known, mid_times[known])
    mid_times = np.maximum.accumulate(mid_times)
    details = [
        {
            "text": str(item.text),
            "start_time": float(item.start_time),
            "end_time": float(item.end_time),
        }
        for item in items
    ]
    return mid_times, details


def run(args: argparse.Namespace) -> None:
    from qwen_asr import Qwen3ForcedAligner

    samples = _read_jsonl(Path(args.samples))
    aligner = Qwen3ForcedAligner.from_pretrained(
        args.aligner_model,
        dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype],
        device_map=args.device,
    )
    tts_processor = AutoProcessor.from_pretrained(args.tts_model, fix_mistral_regex=True)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for begin in range(0, len(samples), args.batch_size):
        batch = samples[begin : begin + args.batch_size]
        results = aligner.align(
            audio=[row["audio"] for row in batch],
            text=[row["text"] for row in batch],
            language=[row.get("language", "Chinese") for row in batch],
        )
        for sample, result in zip(batch, results):
            offsets = _target_token_offsets(tts_processor, str(sample["text"]))
            expected = sample["sequence_boundaries"]["target_text"]
            expected_tokens = int(expected[1] - expected[0])
            if len(offsets) != expected_tokens:
                raise ValueError(
                    f"{sample['id']}: tokenizer offsets={len(offsets)} but captured target span={expected_tokens}"
                )
            token_times, items = _token_mid_times(str(sample["text"]), offsets, result.items)
            aligned_start = min(item["start_time"] for item in items)
            aligned_end = max(item["end_time"] for item in items)
            duration = float(sample["duration"])
            aligned_fraction = max(0.0, aligned_end - aligned_start) / max(duration, 1e-9)
            unique_time_ratio = len(np.unique(token_times)) / max(len(token_times), 1)
            if aligned_fraction < args.min_aligned_fraction or unique_time_ratio < args.min_unique_time_ratio:
                raise ValueError(
                    f"{sample['id']}: degenerate forced alignment: aligned_fraction={aligned_fraction:.3f}, "
                    f"unique_time_ratio={unique_time_ratio:.3f}"
                )
            query_rows = int(sample["captured_audio_query_rows"])
            query_times = (np.arange(query_rows, dtype=np.float64) + 0.5) * float(sample["duration"]) / query_rows
            reference = np.interp(query_times, token_times, np.arange(len(token_times), dtype=np.float64))
            rows.append(
                {
                    "id": sample["id"],
                    "reference_alignment": reference.tolist(),
                    "query_rows": query_rows,
                    "text_tokens": len(offsets),
                    "tts_token_offsets": offsets,
                    "tts_token_mid_times": token_times.tolist(),
                    "forced_alignment_items": items,
                    "aligned_duration_fraction": aligned_fraction,
                    "unique_token_time_ratio": unique_time_ratio,
                    "aligner_model": str(args.aligner_model),
                }
            )
            print(json.dumps({"id": sample["id"], "rows": query_rows, "text_tokens": len(offsets)}), flush=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--aligner_model", default="/opt/data/private/jsj/Qwen3-ForcedAligner-0.6B")
    parser.add_argument("--tts_model", default="/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--min_aligned_fraction", type=float, default=0.5)
    parser.add_argument("--min_unique_time_ratio", type=float, default=0.25)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
