#!/usr/bin/env python3
"""Run Qwen3-TTS inference while streaming target-audio-to-text statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase0_attention.boundaries import non_streaming_icl_boundaries  # noqa: E402
from phase0_attention.streaming_capture import StreamingAttentionCapture  # noqa: E402
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel  # noqa: E402


def torch_dtype(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def load_tts(model_path: str, dtype: torch.dtype, device: torch.device):
    tts = Qwen3TTSModel.from_pretrained(
        model_path,
        dtype=dtype,
        attn_implementation="eager",
    )
    tts.model.to(device)
    tts.device = device
    speech_tokenizer = getattr(tts.model, "speech_tokenizer", None)
    if speech_tokenizer is not None and getattr(speech_tokenizer, "model", None) is not None:
        speech_tokenizer.model.to(device)
        speech_tokenizer.device = device
    return tts


def _resolve_path(value: str | None, base: Path) -> str | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve())


def _load_samples(path: Path, max_samples: int | None, split: str) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for index, raw_line in enumerate(handle):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("{"):
                row = json.loads(line)
                sample = dict(row)
                sample.setdefault("id", row.get("sample_id") or row.get("utt_id") or f"{index:06d}")
                sample.setdefault("text", row.get("target_text"))
                sample.setdefault("ref_text", row.get("reference_text") or row.get("prompt_text"))
                sample.setdefault("ref_audio", row.get("reference_audio") or row.get("prompt_audio"))
                sample.setdefault("language", "Chinese" if any("\u4e00" <= c <= "\u9fff" for c in str(sample.get("text", ""))) else "English")
            else:
                fields = [field.strip() for field in line.split("|")]
                if len(fields) < 4:
                    raise ValueError(f"{path}:{index + 1}: expected at least four pipe-separated fields")
                sample = {
                    "id": Path(fields[0]).stem,
                    "ref_text": fields[1],
                    "ref_audio": fields[2],
                    "text": fields[3],
                    "language": "Chinese" if any("\u4e00" <= c <= "\u9fff" for c in fields[3]) else "English",
                }
            if not sample.get("text") or not sample.get("ref_audio") or sample.get("ref_text") is None:
                raise ValueError(f"{path}:{index + 1}: sample needs id, text, ref_text, and ref_audio")
            if split != "all" and sample.get("split") != split:
                continue
            sample["ref_audio"] = _resolve_path(str(sample["ref_audio"]), path.parent)
            sample.setdefault("seed", sample.get("diagnostic_seed") or (1 + len(samples)))
            samples.append(sample)
            if max_samples is not None and len(samples) >= max_samples:
                break
    return samples


def _safe_id(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value) or "sample"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_selected_heads(value: str | None) -> set[tuple[int, int]]:
    if not value:
        return set()
    selected = set()
    for item in value.split(","):
        layer, head = item.strip().split(":", 1)
        selected.add((int(layer), int(head)))
    return selected


def _memory_available_gib(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    free, _total = torch.cuda.mem_get_info(device)
    return free / (1024**3)


def _prepare_prompt(tts, sample: dict[str, Any]):
    target_ids = tts._tokenize_texts([tts._build_assistant_text(str(sample["text"]))])[0]
    prompt_items = tts.create_voice_clone_prompt(
        ref_audio=str(sample["ref_audio"]),
        ref_text=str(sample["ref_text"]),
        x_vector_only_mode=False,
    )
    voice_prompt = tts._prompt_items_to_voice_clone_prompt(prompt_items)
    ref_ids = [tts._tokenize_texts([tts._build_ref_text(str(prompt_items[0].ref_text))])[0]]

    reference_text_tokens = int(ref_ids[0][:, 3:-2].shape[1])
    target_text_tokens = int(target_ids[:, 3:-5].shape[1])
    reference_audio_tokens = int(voice_prompt["ref_code"][0].shape[0])
    language = str(sample.get("language") or "Auto")
    boundaries = non_streaming_icl_boundaries(
        reference_text_tokens=reference_text_tokens,
        target_text_tokens=target_text_tokens,
        reference_audio_tokens=reference_audio_tokens,
        explicit_language=language.lower() != "auto",
        has_speaker_embedding=True,
    )
    return target_ids, ref_ids, voice_prompt, boundaries, language


def _generate_codes(tts, prepared, args, *, max_new_tokens: int | None = None):
    target_ids, ref_ids, voice_prompt, _boundaries, language = prepared
    return tts.model.generate(
        input_ids=[target_ids],
        ref_ids=ref_ids,
        voice_clone_prompt=voice_prompt,
        languages=[language],
        non_streaming_mode=True,
        do_sample=args.do_sample,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        subtalker_dosample=args.do_sample,
        subtalker_top_k=args.subtalker_top_k,
        subtalker_top_p=args.subtalker_top_p,
        subtalker_temperature=args.subtalker_temperature,
        max_new_tokens=max_new_tokens or args.max_new_tokens,
    )[0]


def _decode_target(tts, generated: torch.Tensor, reference: torch.Tensor) -> tuple[np.ndarray, int]:
    combined = torch.cat([reference.to(generated.device), generated], dim=0)
    wavs, sample_rate = tts.model.speech_tokenizer.decode([{"audio_codes": combined}])
    wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
    cut = int(reference.shape[0] / max(combined.shape[0], 1) * wav.shape[0])
    return wav[cut:], int(sample_rate)


def _verify_hook_parity(tts, capture: StreamingAttentionCapture, prepared, args, seed: int) -> dict[str, Any]:
    boundaries = prepared[3]
    parity_tokens = min(args.parity_tokens, args.max_new_tokens)
    _set_seed(seed)
    without_hooks = _generate_codes(tts, prepared, args, max_new_tokens=parity_tokens)[0].detach().cpu()
    capture.reset(boundaries.target_text)
    _set_seed(seed)
    with capture:
        with_hooks = _generate_codes(tts, prepared, args, max_new_tokens=parity_tokens)[0].detach().cpu()
    equal = torch.equal(without_hooks, with_hooks)
    return {
        "equal": bool(equal),
        "tokens": int(without_hooks.shape[0]),
        "without_hook_sha256": hashlib.sha256(without_hooks.numpy().tobytes()).hexdigest(),
        "with_hook_sha256": hashlib.sha256(with_hooks.numpy().tobytes()).hexdigest(),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl_if_present(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_seedtts_meta(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write metadata for exactly the audio generated by this run."""
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            fields = (row["id"], row["ref_text"], row["ref_audio"], row["text"])
            if any("|" in str(field) or "\n" in str(field) for field in fields):
                raise ValueError(f"Seed-TTS metadata fields cannot contain pipes/newlines: {row['id']}")
            handle.write("|".join(str(field) for field in fields) + "\n")


def run(args: argparse.Namespace) -> None:
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / "audio"
    code_dir = output_dir / "codes"
    map_dir = output_dir / "attention_maps"
    audio_dir.mkdir(exist_ok=True)
    code_dir.mkdir(exist_ok=True)
    if args.selected_heads:
        map_dir.mkdir(exist_ok=True)

    device = torch.device(args.device)
    samples = _load_samples(input_path, args.max_samples, args.split)
    _write_seedtts_meta(output_dir / "meta.lst", samples)
    tts = load_tts(args.model_path, torch_dtype(args.dtype), device)
    tts.model.eval()
    selected_heads = _parse_selected_heads(args.selected_heads)
    capture = StreamingAttentionCapture(
        tts.model.talker.model,
        selected_heads=selected_heads,
        capture_selected_only=args.capture_selected_only,
    )

    config = {
        **vars(args),
        "input": str(input_path),
        "output_dir": str(output_dir),
        "input_sha256": _sha256(input_path),
        "attention_implementation": "eager",
        "torch_version": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    (output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    samples_path = output_dir / "samples.jsonl"
    metrics_path = output_dir / "head_metrics.jsonl"
    sample_records = _read_jsonl_if_present(samples_path) if args.resume else []
    head_records = _read_jsonl_if_present(metrics_path) if args.resume else []
    completed_ids = {str(row["id"]) for row in sample_records}
    parity_done = args.resume and (output_dir / "hook_parity.json").is_file()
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
        _set_seed(seed)
        prepared = _prepare_prompt(tts, sample)
        boundaries = prepared[3]
        if args.verify_hook_parity and not parity_done:
            parity = _verify_hook_parity(tts, capture, prepared, args, seed)
            (output_dir / "hook_parity.json").write_text(
                json.dumps(parity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            if not parity["equal"]:
                raise RuntimeError("passive attention hooks changed generated codec tokens")
            parity_done = True

        capture.reset(boundaries.target_text)
        _set_seed(seed)
        started = time.perf_counter()
        with capture:
            generated = _generate_codes(tts, prepared, args)[0]
        elapsed = time.perf_counter() - started
        reference = prepared[2]["ref_code"][0]
        wav, sample_rate = _decode_target(tts, generated, reference)
        sf.write(wav_path, wav, sample_rate)
        np.save(code_path, generated.detach().cpu().numpy())

        reference_alignment = sample.get("reference_alignment")
        if reference_alignment is not None:
            reference_alignment = np.asarray(reference_alignment, dtype=np.float64)
        per_head = capture.finalize(reference_alignment=reference_alignment)
        selected_matrices = capture.selected_matrices()
        if selected_matrices:
            np.savez_compressed(
                map_dir / f"{sample_id}.npz",
                **{f"layer_{layer:02d}_head_{head:02d}": matrix for (layer, head), matrix in selected_matrices.items()},
            )
        for record in per_head:
            centers = record.pop("centers")
            if args.save_centers:
                record["centers"] = centers
            head_records.append({"id": sample_id, "seed": seed, **record})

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
                "captured_audio_query_rows": per_head[0]["rows"] if per_head else 0,
                "head_records": len(per_head),
                "sequence_boundaries": boundaries.to_dict(),
                "target_token_ids": prepared[0][0, 3:-5].detach().cpu().tolist(),
                "free_gib_before": free_gib,
            }
        )
        _write_jsonl(samples_path, sample_records)
        _write_jsonl(metrics_path, head_records)
        print(
            json.dumps(
                {
                    "id": sample_id,
                    "sample": f"{sample_index + 1}/{len(samples)}",
                    "audio_tokens": int(generated.shape[0]),
                    "head_records": len(per_head),
                    "seconds": elapsed,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Seed-TTS .lst or diagnostic JSONL")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_path", default="/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--split", default="all", choices=("all", "calibration", "test"))
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--subtalker_top_k", type=int, default=50)
    parser.add_argument("--subtalker_top_p", type=float, default=1.0)
    parser.add_argument("--subtalker_temperature", type=float, default=0.9)
    parser.add_argument("--min_free_gib", type=float, default=12.0)
    parser.add_argument("--save_centers", action="store_true")
    parser.add_argument(
        "--selected_heads",
        default=None,
        help="Comma-separated layer:head pairs whose normalized 2-D text crops are saved, e.g. 12:3,18:7",
    )
    parser.add_argument(
        "--capture_selected_only",
        action="store_true",
        help="After dev head selection, compute records only for --selected_heads.",
    )
    parser.add_argument("--verify_hook_parity", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--parity_tokens", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
