#!/usr/bin/env python3
"""Generate one zero-shot sample with CosyVoice2, CosyVoice3, or F5-TTS."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch


DEFAULT_REF_AUDIO = Path(
    "/opt/data/private/jsj/qwen3tts_verl_v2/data/seed-tts-eval/zh/"
    "prompt-wavs/00005425-00000070.wav"
)
DEFAULT_REF_TEXT = "当时我想等筹齐两万元聘礼就送她妈回家。"
DEFAULT_TARGET_TEXT = "喜鹊喳喳进了宅，早报喜，晚报财，晌午饭，有人来。"
DEFAULT_OUTPUT_DIR = Path(
    "/opt/data/private/jsj/qwen3tts_verl_v2/results/tts_model_comparison_raokouling_0115/wav_res"
)

MODEL_PATHS = {
    "cosyvoice2": Path("/opt/data/private/jsj/CosyVoice/pretrained_models/CosyVoice2-0.5B"),
    "cosyvoice3": Path(
        "/opt/data/private/jsj/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B-2512"
    ),
    "f5tts": Path("/opt/data/private/jsj/F5-TTS/ckpts/F5TTS_v1_Base"),
}


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_cosyvoice(
    model_name: str,
    ref_audio: Path,
    ref_text: str,
    target_text: str,
    output_path: Path,
    checkpoint: Path | None,
) -> None:
    import torchaudio
    from cosyvoice.cli.cosyvoice import AutoModel

    kwargs = {
        "model_dir": str(MODEL_PATHS[model_name]),
        "load_trt": False,
        "load_vllm": False,
        # Keep the official FP32 default. This environment's mixed torch/CosyVoice
        # stack can produce finite but unintelligible waveforms with fp16=True.
        "fp16": False,
    }
    if model_name == "cosyvoice2":
        kwargs["load_jit"] = False
    model = AutoModel(**kwargs)
    if checkpoint is not None:
        model.model.llm.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    prompt_text = ref_text
    if model_name == "cosyvoice3":
        prompt_text = f"You are a helpful assistant.<|endofprompt|>{ref_text}"

    chunks = list(
        model.inference_zero_shot(
            target_text,
            prompt_text,
            str(ref_audio),
            stream=False,
        )
    )
    if not chunks:
        raise RuntimeError(f"{model_name} returned no audio")
    speech = torch.cat([chunk["tts_speech"].detach().cpu() for chunk in chunks], dim=1)
    torchaudio.save(str(output_path), speech, model.sample_rate)


def generate_f5tts(
    ref_audio: Path,
    ref_text: str,
    target_text: str,
    output_path: Path,
    seed: int,
    checkpoint: Path | None,
    cfg_strength: float,
) -> None:
    from f5_tts.api import F5TTS

    model_dir = MODEL_PATHS["f5tts"]
    model = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=str(checkpoint or model_dir / "model_1250000.safetensors"),
        vocab_file=str(model_dir / "vocab.txt"),
        vocoder_local_path="/opt/data/private/jsj/F5-TTS/ckpts/vocos-mel-24khz",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    model.infer(
        ref_file=str(ref_audio),
        ref_text=ref_text,
        gen_text=target_text,
        nfe_step=32,
        cfg_strength=cfg_strength,
        seed=seed,
        file_wave=str(output_path),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_PATHS), required=True)
    parser.add_argument("--ref-audio", type=Path, default=DEFAULT_REF_AUDIO)
    parser.add_argument("--ref-text", default=DEFAULT_REF_TEXT)
    parser.add_argument("--target-text", default=DEFAULT_TARGET_TEXT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="CosyVoice GRPO llm.pt or F5 Flow-GRPO model.safetensors",
    )
    parser.add_argument(
        "--f5-cfg-strength",
        type=float,
        default=0.0,
        help="Use the same CFG value for F5 base and Flow-GRPO checkpoints",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.ref_audio.is_file():
        raise FileNotFoundError(args.ref_audio)
    model_path = MODEL_PATHS[args.model]
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    if args.checkpoint is not None and not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.model}.wav"
    _seed_everything(args.seed)
    if args.model.startswith("cosyvoice"):
        generate_cosyvoice(
            args.model,
            args.ref_audio,
            args.ref_text,
            args.target_text,
            output_path,
            args.checkpoint,
        )
    else:
        generate_f5tts(
            args.ref_audio,
            args.ref_text,
            args.target_text,
            output_path,
            args.seed,
            args.checkpoint,
            args.f5_cfg_strength,
        )
    print(f"generated {args.model}: {output_path}", flush=True)


if __name__ == "__main__":
    main()
