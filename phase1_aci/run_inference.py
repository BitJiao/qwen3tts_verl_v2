#!/usr/bin/env python3
"""Generate Qwen3-TTS audio with per-AEAM Attention-Constrained Inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from phase0_attention.capture_attention import (
    _decode_target,
    _generate_codes,
    _load_samples,
    _memory_available_gib,
    _parse_selected_heads,
    _prepare_prompt,
    _safe_id,
    _set_seed,
    _sha256,
    _write_jsonl,
    _write_seedtts_meta,
    load_tts,
    torch_dtype,
)
from phase1_aci.controller import ACIController


PAPER_ENTROPY_COSTS = {(3, 0): 0.3193788991, (3, 1): 0.3508148882, (3, 13): 0.8645314853}


def _resolve_rho(value: str, heads: set[tuple[int, int]]) -> int | dict[tuple[int, int], int]:
    if value != "paper":
        return int(value)
    missing = sorted(heads - PAPER_ENTROPY_COSTS.keys())
    if missing:
        raise ValueError(f"paper rho has no locked dev entropy for heads: {missing}")
    return {head: int(np.rint(8.0 * PAPER_ENTROPY_COSTS[head])) + 1 for head in heads}


def _controller_config_rho(rho: int | dict[tuple[int, int], int]) -> int | dict[str, int]:
    if isinstance(rho, int):
        return rho
    return {f"{layer}:{head}": value for (layer, head), value in sorted(rho.items())}


def _read_jsonl_if_present(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _short_parity(tts, prepared, args, controller: ACIController, seed: int) -> dict[str, Any]:
    tokens = min(args.parity_tokens, args.max_new_tokens)
    _set_seed(seed)
    baseline = _generate_codes(tts, prepared, args, max_new_tokens=tokens)[0].detach().cpu()
    controller.reset(prepared[3].target_text)
    _set_seed(seed)
    with controller:
        observed = _generate_codes(tts, prepared, args, max_new_tokens=tokens)[0].detach().cpu()
    return {
        "equal": bool(torch.equal(baseline, observed)),
        "tokens": int(baseline.shape[0]),
        "baseline_sha256": hashlib.sha256(baseline.numpy().tobytes()).hexdigest(),
        "controller_sha256": hashlib.sha256(observed.numpy().tobytes()).hexdigest(),
    }


def run(args: argparse.Namespace) -> None:
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / "audio"
    code_dir = output_dir / "codes"
    map_dir = output_dir / "attention_maps"
    for directory in (audio_dir, code_dir, map_dir):
        directory.mkdir(exist_ok=True)

    samples = _load_samples(input_path, args.max_samples, args.split)
    _write_seedtts_meta(output_dir / "meta.lst", samples)
    selected_heads = _parse_selected_heads(args.selected_heads)
    rho = _resolve_rho(args.rho, selected_heads)
    device = torch.device(args.device)
    tts = load_tts(args.model_path, torch_dtype(args.dtype), device)
    tts.model.eval()
    controller = ACIController(
        tts.model.talker.model,
        selected_heads=selected_heads,
        strategy=args.strategy,
        rho=rho,
        ensemble=args.ensemble,
    )

    config = {
        **vars(args),
        "input": str(input_path),
        "output_dir": str(output_dir),
        "input_sha256": _sha256(input_path),
        "resolved_rho": _controller_config_rho(rho),
        "attention_implementation": "eager",
        "mask_scope": "selected AEAM heads only; current/last query row",
        "torch_version": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    samples_path = output_dir / "samples.jsonl"
    traces_path = output_dir / "aci_traces.jsonl"
    sample_records = _read_jsonl_if_present(samples_path) if args.resume else []
    trace_records = _read_jsonl_if_present(traces_path) if args.resume else []
    completed_ids = {str(row["id"]) for row in sample_records}
    parity_done = False
    for sample_index, sample in enumerate(samples):
        sample_id = _safe_id(str(sample["id"]))
        wav_path = audio_dir / f"{sample_id}.wav"
        code_path = code_dir / f"{sample_id}.npy"
        if args.resume and sample_id in completed_ids and wav_path.is_file() and code_path.is_file():
            continue
        free_gib = _memory_available_gib(device)
        if free_gib is not None and free_gib < args.min_free_gib:
            raise RuntimeError(
                f"free memory on {device} is {free_gib:.2f} GiB, below --min_free_gib={args.min_free_gib}"
            )

        seed = int(sample.get("seed", args.seed + sample_index))
        prepared = _prepare_prompt(tts, sample)
        if args.strategy == "none" and args.verify_parity and not parity_done:
            parity = _short_parity(tts, prepared, args, controller, seed)
            (output_dir / "no_mask_parity.json").write_text(
                json.dumps(parity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            if not parity["equal"]:
                raise RuntimeError("no-mask ACI controller changed generated codec tokens")
            parity_done = True

        controller.reset(prepared[3].target_text)
        _set_seed(seed)
        started = time.perf_counter()
        with controller:
            generated = _generate_codes(tts, prepared, args)[0]
        elapsed = time.perf_counter() - started
        reference = prepared[2]["ref_code"][0]
        wav, sample_rate = _decode_target(tts, generated, reference)
        sf.write(wav_path, wav, sample_rate)
        np.save(code_path, generated.detach().cpu().numpy())
        if args.save_attention_maps:
            matrices = controller.matrices()
            np.savez_compressed(
                map_dir / f"{sample_id}.npz",
                **{
                    f"layer_{layer:02d}_head_{head:02d}": matrix
                    for (layer, head), matrix in matrices.items()
                },
            )

        sample_traces = controller.records()
        for trace in sample_traces:
            trace_records.append({"id": sample_id, "seed": seed, **trace})
        sample_records.append(
            {
                **sample,
                "id": sample_id,
                "seed": seed,
                "audio": str(wav_path),
                "codes": str(code_path),
                "sample_rate": sample_rate,
                "duration": len(wav) / sample_rate,
                "generation_seconds": elapsed,
                "generated_audio_tokens": int(generated.shape[0]),
                "sequence_boundaries": prepared[3].to_dict(),
                "selected_heads": sorted(f"{layer}:{head}" for layer, head in selected_heads),
                "strategy": args.strategy,
                "ensemble": args.ensemble,
                "resolved_rho": _controller_config_rho(rho),
                "free_gib_before": free_gib,
            }
        )
        _write_jsonl(samples_path, sample_records)
        _write_jsonl(traces_path, trace_records)
        print(
            json.dumps(
                {
                    "id": sample_id,
                    "sample": f"{sample_index + 1}/{len(samples)}",
                    "audio_tokens": int(generated.shape[0]),
                    "seconds": elapsed,
                    "strategy": args.strategy,
                    "ensemble": args.ensemble,
                    "rho": _controller_config_rho(rho),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="phase0_attention/data/diagnostic_manifest.jsonl")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_path", default="/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--split", default="calibration", choices=("all", "calibration", "test"))
    parser.add_argument("--max_samples", type=int)
    parser.add_argument("--selected_heads", default="3:0")
    parser.add_argument("--strategy", default="dp", choices=("none", "argmax", "dp"))
    parser.add_argument("--ensemble", default="independent", choices=("independent", "median"))
    parser.add_argument("--rho", default="2", help="Positive integer, or 'paper' for per-head dev radius")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--subtalker_top_k", type=int, default=50)
    parser.add_argument("--subtalker_top_p", type=float, default=1.0)
    parser.add_argument("--subtalker_temperature", type=float, default=0.9)
    parser.add_argument("--min_free_gib", type=float, default=10.0)
    parser.add_argument("--verify_parity", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--parity_tokens", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--save_attention_maps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save full selected-head maps; traces are always saved.",
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
