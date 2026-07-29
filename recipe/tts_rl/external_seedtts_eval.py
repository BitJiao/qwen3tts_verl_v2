#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from recipe.tts_rl.common import PinyinRewardClient, text_error_counts  # noqa: E402


MODEL_PATHS = {
    "cosyvoice2": "/opt/data/private/jsj/CosyVoice/pretrained_models/CosyVoice2-0.5B",
    "cosyvoice3": "/opt/data/private/jsj/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B-2512",
}


@dataclass
class EvalSample:
    sample_id: str
    ref_text: str
    ref_audio: str
    text: str


def load_samples(path: str, max_samples: int) -> list[EvalSample]:
    input_path = Path(path).resolve()
    samples = []
    with input_path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                row = json.loads(line)
                sample_id = str(row.get("id") or row.get("source_id") or index)
                ref_text = str(row.get("ref_text") or row.get("source_text") or "")
                ref_audio = str(row["ref_audio"])
                text = str(row["text"])
            else:
                fields = [field.strip() for field in line.split("|")]
                if len(fields) < 4:
                    raise ValueError(f"{input_path}:{index + 1} needs four pipe-separated fields")
                sample_id, ref_text, ref_audio, text = fields[:4]
            ref_path = Path(ref_audio)
            if not ref_path.is_absolute():
                ref_path = (input_path.parent / ref_path).resolve()
            samples.append(EvalSample(sample_id, ref_text, str(ref_path), text))
            if len(samples) >= max_samples:
                break
    return samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Held-out pinyin evaluation for external TTS architectures")
    parser.add_argument("--model", choices=("cosyvoice2", "cosyvoice3", "f5tts"), required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--max_samples", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--asr_python", default="/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python")
    parser.add_argument("--asr_overlay", default="/opt/data/private/jsj/envs/qwen3asr_overlay")
    parser.add_argument("--asr_model", default="/opt/data/private/jsj/Qwen3-ASR-1.7B")
    parser.add_argument("--asr_device_index", type=int, default=0)
    parser.add_argument(
        "--generate_only",
        action="store_true",
        help="Generate wavs and skip the Qwen3-ASR reward pass",
    )
    return parser.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_backend(args: argparse.Namespace):
    if args.model.startswith("cosyvoice"):
        from cosyvoice.cli.cosyvoice import AutoModel

        kwargs = dict(
            model_dir=MODEL_PATHS[args.model],
            load_trt=False,
            load_vllm=False,
            fp16=False,
        )
        if args.model == "cosyvoice2":
            kwargs["load_jit"] = False
        backend = AutoModel(**kwargs)
        if args.checkpoint:
            backend.model.llm.load_state_dict(torch.load(args.checkpoint, map_location="cpu"), strict=True)
        return backend

    from f5_tts.api import F5TTS

    base_dir = Path("/opt/data/private/jsj/F5-TTS/ckpts/F5TTS_v1_Base")
    return F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=args.checkpoint or str(base_dir / "model_1250000.safetensors"),
        vocab_file=str(base_dir / "vocab.txt"),
        vocoder_local_path="/opt/data/private/jsj/F5-TTS/ckpts/vocos-mel-24khz",
        device=args.device,
        ode_method="euler",
    )


def generate(backend, model_name: str, sample, seed: int) -> tuple[np.ndarray, int]:
    seed_all(seed)
    if model_name.startswith("cosyvoice"):
        prompt_text = sample.ref_text or ""
        if model_name == "cosyvoice3":
            prompt_text = "You are a helpful assistant.<|endofprompt|>" + prompt_text
        chunks = list(
            backend.inference_zero_shot(
                sample.text,
                prompt_text,
                sample.ref_audio,
                stream=False,
            )
        )
        if not chunks:
            raise RuntimeError("CosyVoice returned no audio")
        wav = torch.cat([chunk["tts_speech"].detach().cpu() for chunk in chunks], dim=1)
        return wav.squeeze().float().numpy(), backend.sample_rate

    wav, sample_rate, _ = backend.infer(
        ref_file=sample.ref_audio,
        ref_text=sample.ref_text or "",
        gen_text=sample.text,
        nfe_step=32,
        cfg_strength=0.0,
        seed=seed,
        show_info=lambda *_: None,
        progress=None,
    )
    return np.asarray(wav, dtype=np.float32), int(sample_rate)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    samples = load_samples(args.input, args.max_samples)
    output_dir = Path(args.output_dir)
    wav_dir = output_dir / "wav_res"
    wav_dir.mkdir(parents=True, exist_ok=True)
    backend = load_backend(args)
    records = []
    waves = []
    sample_rate = None
    for index, sample in enumerate(samples):
        started = time.perf_counter()
        wav, this_sample_rate = generate(backend, args.model, sample, args.seed + index)
        if sample_rate is not None and sample_rate != this_sample_rate:
            raise RuntimeError("The backend returned inconsistent sample rates")
        sample_rate = this_sample_rate
        wav_path = wav_dir / f"{sample.sample_id}.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(wav_path, wav, this_sample_rate)
        waves.append(wav)
        records.append(
            {
                "id": sample.sample_id,
                "text": sample.text,
                "ref_text": sample.ref_text,
                "ref_audio": sample.ref_audio,
                "wav_path": str(wav_path),
                "duration": len(wav) / this_sample_rate,
                "latency": time.perf_counter() - started,
            }
        )

    with (output_dir / "generation_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    if args.generate_only:
        summary = {
            "model": args.model,
            "checkpoint": args.checkpoint or "base",
            "samples": len(records),
            "mean_duration": float(np.mean([record["duration"] for record in records])),
            "mean_latency": float(np.mean([record["latency"] for record in records])),
        }
        (output_dir / "generation_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(summary, flush=True)
        return

    reward_client = PinyinRewardClient(
        args.asr_python,
        args.asr_overlay,
        args.asr_model,
        args.asr_device_index,
    )
    try:
        for start in range(0, len(waves), 4):
            chunk = waves[start : start + 4]
            chunk_records = records[start : start + 4]
            texts = [record["text"] for record in chunk_records]
            result = reward_client.score_many(texts, chunk, int(sample_rate), "Chinese")
            for index, (text, hypothesis, pinyin_score) in enumerate(
                zip(texts, result.hypotheses, result.scores),
                start=start,
            ):
                counts = text_error_counts(text, hypothesis)
                records[index].update(
                    {
                        "hypothesis": hypothesis,
                        "pinyin_score": pinyin_score,
                        **counts,
                    }
                )
    finally:
        reward_client.close()

    with (output_dir / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    reference_tokens = sum(record["reference_tokens"] for record in records)
    summary = {
        "model": args.model,
        "checkpoint": args.checkpoint or "base",
        "samples": len(records),
        "pinyin_score_mean": float(np.mean([record["pinyin_score"] for record in records])),
        "character_error_rate": sum(record["distance"] for record in records) / max(reference_tokens, 1),
        "substitution_rate": sum(record["substitutions"] for record in records) / max(reference_tokens, 1),
        "deletion_rate": sum(record["deletions"] for record in records) / max(reference_tokens, 1),
        "insertion_rate": sum(record["insertions"] for record in records) / max(reference_tokens, 1),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
