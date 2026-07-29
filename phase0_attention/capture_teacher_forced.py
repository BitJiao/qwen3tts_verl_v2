#!/usr/bin/env python3
"""Faithful all-layer Attention Sweeping on ground-truth text-speech pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from phase0_attention.capture_attention import (
    _generate_codes,
    _load_samples,
    _parse_selected_heads,
    _prepare_prompt,
    load_tts,
    torch_dtype,
)
from phase0_attention.streaming_capture import TeacherForcedAttentionCapture


class _PrefillCaptured(RuntimeError):
    pass


def _capture_icl_prefill(tts, prepared, args) -> dict:
    captured = {}
    original = tts.model.talker.generate

    def intercept(**kwargs):
        captured.update(kwargs)
        raise _PrefillCaptured

    tts.model.talker.generate = intercept
    try:
        _generate_codes(tts, prepared, args, max_new_tokens=2)
    except _PrefillCaptured:
        pass
    finally:
        tts.model.talker.generate = original
    required = {"inputs_embeds", "attention_mask", "tts_pad_embed"}
    if not required.issubset(captured):
        raise RuntimeError(f"failed to capture ICL prefill kwargs: {sorted(captured)}")
    return captured


def _encode_audio(tts, path: str) -> torch.Tensor:
    (wav, sample_rate), = tts._normalize_audio_inputs([path])
    return tts.model.speech_tokenizer.encode([wav], sr=sample_rate).audio_codes[0].to(tts.model.device)


def _target_frame_embeddings(tts, codes: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
    talker = tts.model.talker
    embeddings = talker.get_input_embeddings()(codes[:, 0])
    for group in range(1, talker.config.num_code_groups):
        embeddings = embeddings + talker.code_predictor.get_input_embeddings()[group - 1](codes[:, group])
    return embeddings.unsqueeze(0) + pad


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(args: argparse.Namespace) -> None:
    input_path = Path(args.input).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    map_dir = output / "attention_maps"
    selected_heads = _parse_selected_heads(args.selected_heads)
    if selected_heads:
        map_dir.mkdir(exist_ok=True)
    samples = _load_samples(input_path, args.max_samples, "all")
    tts = load_tts(args.model_path, torch_dtype(args.dtype), torch.device(args.device))
    tts.model.eval()
    records = []
    sample_records = []
    for index, sample in enumerate(samples):
        prepared = _prepare_prompt(tts, sample)
        boundaries = prepared[3]
        prefill = _capture_icl_prefill(tts, prepared, args)
        with torch.inference_mode():
            target_codes = _encode_audio(tts, str(sample["target_audio"]))
            target_embeddings = _target_frame_embeddings(tts, target_codes, prefill["tts_pad_embed"])
            inputs = torch.cat([prefill["inputs_embeds"], target_embeddings], dim=1)
        attention_mask = torch.ones(inputs.shape[:2], dtype=torch.long, device=inputs.device)
        target_span = (boundaries.target_audio_start, boundaries.target_audio_start + target_codes.shape[0])
        capture = TeacherForcedAttentionCapture(
            tts.model.talker.model,
            target_audio_span=target_span,
            target_text_span=boundaries.target_text,
            save_centers=True,
            selected_heads=selected_heads,
        )
        with torch.inference_mode(), capture:
            tts.model.talker(
                inputs_embeds=inputs,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=False,
            )
        for record in capture.records:
            records.append({"id": sample["id"], **record})
        if capture.matrices:
            np.savez_compressed(
                map_dir / f"{sample['id']}.npz",
                **{f"layer_{layer:02d}_head_{head:02d}": value for (layer, head), value in capture.matrices.items()},
            )
        (target_wav, target_sample_rate), = tts._normalize_audio_inputs([sample["target_audio"]])
        sample_records.append(
            {
                **sample,
                "audio": sample["target_audio"],
                "duration": len(target_wav) / target_sample_rate,
                "captured_audio_query_rows": int(target_codes.shape[0]),
                "generated_audio_tokens": int(target_codes.shape[0]),
                "sequence_boundaries": boundaries.to_dict(),
                "target_token_ids": prepared[0][0, 3:-5].detach().cpu().tolist(),
                "teacher_forced": True,
                "target_codec_sha256": hashlib.sha256(target_codes.detach().cpu().numpy().tobytes()).hexdigest(),
            }
        )
        _write_jsonl(output / "samples.jsonl", sample_records)
        _write_jsonl(output / "head_metrics.jsonl", records)
        print(json.dumps({"id": sample["id"], "sample": f"{index + 1}/{len(samples)}", "rows": int(target_codes.shape[0])}), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_path", default="/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--max_samples", type=int)
    parser.add_argument("--selected_heads")
    parser.add_argument("--resume", action="store_true")
    # Reused only to enter the official prefill builder before interception.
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
