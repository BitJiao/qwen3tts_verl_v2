#!/usr/bin/env python3
"""Replay saved generated codec sequences and persist only selected attention maps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from phase0_attention.capture_attention import _parse_selected_heads, _prepare_prompt, load_tts, torch_dtype
from phase0_attention.capture_teacher_forced import _capture_icl_prefill, _target_frame_embeddings
from phase0_attention.streaming_capture import TeacherForcedAttentionCapture


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run(args: argparse.Namespace) -> None:
    samples_path = Path(args.samples)
    samples = _read_jsonl(samples_path)
    original_metrics = {
        (row["id"], int(row["layer"]), int(row["head"])): row
        for row in _read_jsonl(Path(args.head_metrics))
    }
    selected = _parse_selected_heads(args.selected_heads)
    if not selected:
        raise ValueError("--selected_heads must contain at least one layer:head pair")
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output}")
    map_dir = output / "attention_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    tts = load_tts(args.model_path, torch_dtype(args.dtype), torch.device(args.device))
    tts.model.eval()
    parity_rows = []
    for index, sample in enumerate(samples):
        prepared = _prepare_prompt(tts, sample)
        boundaries = prepared[3]
        prefill = _capture_icl_prefill(tts, prepared, args)
        codes = torch.from_numpy(np.load(sample["codes"])).long().to(tts.model.device)
        with torch.inference_mode():
            target_embeddings = _target_frame_embeddings(tts, codes, prefill["tts_pad_embed"])
            inputs = torch.cat([prefill["inputs_embeds"], target_embeddings], dim=1)
        target_span = (boundaries.target_audio_start, boundaries.target_audio_start + codes.shape[0])
        capture = TeacherForcedAttentionCapture(
            tts.model.talker.model,
            target_audio_span=target_span,
            target_text_span=boundaries.target_text,
            save_centers=True,
            selected_heads=selected,
        )
        with torch.inference_mode(), capture:
            tts.model.talker(
                inputs_embeds=inputs,
                attention_mask=torch.ones(inputs.shape[:2], dtype=torch.long, device=inputs.device),
                use_cache=False,
                output_hidden_states=False,
            )
        np.savez_compressed(
            map_dir / f"{sample['id']}.npz",
            **{f"layer_{layer:02d}_head_{head:02d}": matrix for (layer, head), matrix in capture.matrices.items()},
        )
        replay_metrics = {(row["layer"], row["head"]): row for row in capture.records}
        for layer, head in sorted(selected):
            online = original_metrics[(sample["id"], layer, head)]
            replay = replay_metrics[(layer, head)]
            online_centers = np.asarray(online["centers"], dtype=np.float64)
            replay_centers = np.asarray(replay["centers"], dtype=np.float64)
            parity_rows.append(
                {
                    "id": sample["id"],
                    "layer": layer,
                    "head": head,
                    "rows": len(replay_centers),
                    "max_center_abs_difference": float(np.max(np.abs(online_centers - replay_centers))),
                    "mean_center_abs_difference": float(np.mean(np.abs(online_centers - replay_centers))),
                }
            )
        print(json.dumps({"id": sample["id"], "sample": f"{index + 1}/{len(samples)}"}), flush=True)
    with (output / "replay_parity.jsonl").open("w", encoding="utf-8") as handle:
        for row in parity_rows:
            handle.write(json.dumps(row) + "\n")
    (output / "samples.jsonl").write_bytes(samples_path.read_bytes())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--head_metrics", required=True)
    parser.add_argument("--selected_heads", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_path", default="/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--subtalker_top_k", type=int, default=50)
    parser.add_argument("--subtalker_top_p", type=float, default=1.0)
    parser.add_argument("--subtalker_temperature", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=2)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
