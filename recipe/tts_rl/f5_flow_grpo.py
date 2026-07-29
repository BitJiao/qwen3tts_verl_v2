#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from recipe.tts_rl.common import (  # noqa: E402
    append_jsonl,
    clipped_grpo_loss,
    f5_sde_mean_std,
    gaussian_transition_log_prob,
    group_advantages,
    load_jsonl,
    PinyinRewardClient,
)


@dataclass
class FlowBatch:
    cond: torch.Tensor
    cond_mask: torch.Tensor
    generation_mask: torch.Tensor
    attention_mask: torch.Tensor
    text_tokens: torch.Tensor
    ref_frames: int
    duration: int
    original_rms: float


@dataclass
class Transition:
    state: torch.Tensor
    next_state: torch.Tensor
    time: torch.Tensor
    step_size: torch.Tensor
    old_log_prob: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TONE3 pinyin Flow-GRPO for F5-TTS")
    parser.add_argument("--model", default="F5TTS_v1_Base")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocab_file", required=True)
    parser.add_argument("--vocoder_dir", required=True)
    parser.add_argument("--train_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--f5_root", default="/opt/data/private/jsj/F5-TTS")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asr_model", default="/opt/data/private/jsj/Qwen3-ASR-1.7B")
    parser.add_argument("--asr_device_index", type=int, default=0)
    parser.add_argument("--asr_python", default="/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python")
    parser.add_argument("--asr_overlay", default="/opt/data/private/jsj/envs/qwen3asr_overlay")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--nfe_steps", type=int, default=16)
    parser.add_argument("--stochastic_window", type=int, default=3)
    parser.add_argument("--window_start_fraction", type=float, default=0.1)
    parser.add_argument("--window_end_fraction", type=float, default=0.5)
    parser.add_argument("--noise_level", type=float, default=0.8)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--clip_eps", type=float, default=1e-5)
    parser.add_argument("--kl_coef", type=float, default=0.0)
    parser.add_argument("--train_last_n_layers", type=int, default=4)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def configure_imports(f5_root: str) -> None:
    sys.path.insert(0, str(Path(f5_root).resolve() / "src"))


def prepare_flow_batch(model, sample: dict, group_size: int, speed: float, device: torch.device) -> FlowBatch:
    from f5_tts.model.utils import lens_to_mask, list_str_to_idx
    from f5_tts.infer.utils_infer import convert_char_to_pinyin, hop_length, target_sample_rate

    ref_text = str(sample.get("ref_text") or sample.get("prompt_text") or sample.get("source_text") or "")
    if not ref_text:
        raise ValueError("F5 Flow-GRPO samples require ref_text or prompt_text")
    if len(ref_text[-1].encode("utf-8")) == 1:
        ref_text += " "
    audio, sample_rate = torchaudio.load(str(sample["ref_audio"]))
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    original_rms = float(audio.square().mean().sqrt())
    if original_rms < 0.1:
        audio = audio * (0.1 / max(original_rms, 1e-8))
    if sample_rate != target_sample_rate:
        audio = torchaudio.functional.resample(audio, sample_rate, target_sample_rate)
    audio = audio.to(device=device, dtype=next(model.parameters()).dtype)
    cond = model.mel_spec(audio).permute(0, 2, 1)
    ref_frames = int(cond.shape[1])
    text = str(sample["text"])
    duration = ref_frames + int(ref_frames / max(len(ref_text.encode("utf-8")), 1) * len(text.encode("utf-8")) / speed)
    duration = max(duration, ref_frames + 1)
    cond = F.pad(cond, (0, 0, 0, duration - ref_frames)).expand(group_size, -1, -1).contiguous()
    cond_mask = torch.zeros((group_size, duration), device=device, dtype=torch.bool)
    cond_mask[:, :ref_frames] = True
    generation_mask = ~cond_mask
    attention_mask = lens_to_mask(torch.full((group_size,), duration, device=device, dtype=torch.long))
    text_list = convert_char_to_pinyin([ref_text + text] * group_size)
    text_tokens = list_str_to_idx(text_list, model.vocab_char_map).to(device)
    return FlowBatch(
        cond=cond,
        cond_mask=cond_mask,
        generation_mask=generation_mask,
        attention_mask=attention_mask,
        text_tokens=text_tokens,
        ref_frames=ref_frames,
        duration=duration,
        original_rms=original_rms,
    )


def velocity(
    model,
    batch: FlowBatch,
    state: torch.Tensor,
    time: torch.Tensor,
    transformer: torch.nn.Module | None = None,
) -> torch.Tensor:
    network = transformer if transformer is not None else model.transformer
    return network(
        x=state,
        cond=torch.where(batch.cond_mask.unsqueeze(-1), batch.cond, torch.zeros_like(batch.cond)),
        text=batch.text_tokens,
        time=time,
        mask=batch.attention_mask,
        drop_audio_cond=False,
        drop_text=False,
        cache=False,
    )


@torch.no_grad()
def rollout(
    model,
    batch: FlowBatch,
    *,
    nfe_steps: int,
    window_size: int,
    start_fraction: float,
    end_fraction: float,
    noise_level: float,
) -> tuple[torch.Tensor, list[Transition], tuple[int, int]]:
    if nfe_steps < 3:
        raise ValueError("nfe_steps must be at least 3")
    times = torch.linspace(0.0, 1.0, nfe_steps + 1, device=batch.cond.device, dtype=batch.cond.dtype)
    first = max(1, int(nfe_steps * start_fraction))
    last = min(nfe_steps - window_size - 1, int(nfe_steps * end_fraction))
    if last < first:
        raise ValueError("The stochastic window does not fit inside the configured timestep range")
    window_start = random.randint(first, last)
    window_end = window_start + window_size
    state = torch.randn(
        (batch.cond.shape[0], batch.duration, model.num_channels),
        device=batch.cond.device,
        dtype=batch.cond.dtype,
    )
    transitions = []
    for index in range(nfe_steps):
        time = times[index]
        step_size = times[index + 1] - time
        prediction = velocity(model, batch, state, time)
        if window_start <= index < window_end:
            mean, std = f5_sde_mean_std(state, prediction, time, step_size, noise_level)
            next_state = mean + std * torch.randn_like(mean)
            old_log_prob = gaussian_transition_log_prob(next_state, mean, std, batch.generation_mask)
            transitions.append(
                Transition(
                    state=state.detach(),
                    next_state=next_state.detach(),
                    time=time.detach(),
                    step_size=step_size.detach(),
                    old_log_prob=old_log_prob.detach(),
                )
            )
        else:
            next_state = state + prediction * step_size
        state = next_state
    state = torch.where(batch.cond_mask.unsqueeze(-1), batch.cond, state)
    return state, transitions, (window_start, window_end)


@torch.no_grad()
def decode_group(f5, mel: torch.Tensor, batch: FlowBatch) -> list[np.ndarray]:
    generated = mel[:, batch.ref_frames :, :].float().permute(0, 2, 1)
    if f5.mel_spec_type == "vocos":
        waves = f5.vocoder.decode(generated)
    else:
        waves = f5.vocoder(generated)
    if batch.original_rms < 0.1:
        waves = waves * (batch.original_rms / 0.1)
    return [wave.squeeze().float().cpu().numpy() for wave in waves]


def select_trainable_parameters(model, last_n: int) -> list[torch.nn.Parameter]:
    model.requires_grad_(False)
    backbone = model.transformer
    layers = backbone.transformer_blocks
    selected_layers = layers if last_n <= 0 or last_n > len(layers) else layers[-last_n:]
    modules = [*selected_layers, backbone.norm_out, backbone.proj_out]
    if getattr(backbone, "long_skip_connection", None) is not None:
        modules.append(backbone.long_skip_connection)
    for module in modules:
        module.requires_grad_(True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("No F5 transformer parameters selected for training")
    return parameters


def transition_log_prob(
    model,
    batch: FlowBatch,
    transition: Transition,
    noise_level: float,
    transformer: torch.nn.Module | None = None,
) -> torch.Tensor:
    prediction = velocity(model, batch, transition.state, transition.time, transformer)
    mean, std = f5_sde_mean_std(
        transition.state,
        prediction,
        transition.time,
        transition.step_size,
        noise_level,
    )
    return gaussian_transition_log_prob(transition.next_state, mean, std, batch.generation_mask)


def save_checkpoint(model, output_dir: Path, step: int, args: argparse.Namespace) -> None:
    from safetensors.torch import save_file

    checkpoint_dir = output_dir / f"step_{step}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state = {
        f"ema_model.{key}": value.detach().cpu().contiguous()
        for key, value in model.state_dict().items()
        if key not in {"mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"}
    }
    save_file(state, checkpoint_dir / "model.safetensors")
    (checkpoint_dir / "base_model.txt").write_text(str(Path(args.checkpoint).resolve()) + "\n", encoding="utf-8")
    (checkpoint_dir / "command.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    configure_imports(args.f5_root)
    from f5_tts.api import F5TTS

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    os.environ["REWARD_ASR_BACKEND"] = "qwen3_asr"
    os.environ["ASR_MODEL_PATH"] = args.asr_model
    os.environ["ASR_DEVICE_INDEX"] = str(args.asr_device_index)

    f5 = F5TTS(
        model=args.model,
        ckpt_file=args.checkpoint,
        vocab_file=args.vocab_file,
        vocoder_local_path=args.vocoder_dir,
        device=str(device),
        ode_method="euler",
    )
    model = f5.ema_model.to(device=device, dtype=torch.float32)
    f5.vocoder.eval().requires_grad_(False)
    reference = copy.deepcopy(model.transformer).eval().requires_grad_(False) if args.kl_coef > 0 else None
    trainable = select_trainable_parameters(model, args.train_last_n_layers)
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    rows = load_jsonl(args.train_jsonl)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.jsonl"
    reward_client = PinyinRewardClient(
        args.asr_python,
        args.asr_overlay,
        args.asr_model,
        args.asr_device_index,
    )

    for step in range(1, args.steps + 1):
        sample = rows[(step - 1) % len(rows)]
        batch = prepare_flow_batch(model, sample, args.group_size, args.speed, device)
        model.eval()
        final_mel, transitions, window = rollout(
            model,
            batch,
            nfe_steps=args.nfe_steps,
            window_size=args.stochastic_window,
            start_fraction=args.window_start_fraction,
            end_fraction=args.window_end_fraction,
            noise_level=args.noise_level,
        )
        wavs = decode_group(f5, final_mel, batch)
        reward = reward_client.score(str(sample["text"]), wavs, f5.target_sample_rate, sample.get("language", "Chinese"))
        advantages = group_advantages(reward.scores).to(device)

        optimizer.zero_grad(set_to_none=True)
        losses = []
        metrics = []
        for transition in transitions:
            current = transition_log_prob(model, batch, transition, args.noise_level)
            ref_log_prob = None
            if reference is not None:
                with torch.no_grad():
                    ref_log_prob = transition_log_prob(
                        model,
                        batch,
                        transition,
                        args.noise_level,
                        transformer=reference,
                    )
            loss, item_metrics = clipped_grpo_loss(
                current,
                transition.old_log_prob,
                advantages,
                args.clip_eps,
                ref_log_prob,
                args.kl_coef,
            )
            losses.append(loss)
            metrics.append(item_metrics)
        total_loss = torch.stack(losses).mean()
        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        optimizer.step()
        model.transformer.clear_cache()

        record = {
            "step": step,
            "text": sample["text"],
            "scores": reward.scores,
            "hypotheses": reward.hypotheses,
            "advantages": advantages.tolist(),
            "duration_frames": batch.duration,
            "stochastic_window": list(window),
            "loss": float(total_loss.detach()),
            "grad_norm": float(grad_norm),
            "ratio_mean": float(np.mean([item["ratio_mean"] for item in metrics])),
        }
        append_jsonl(log_path, record)
        print(record, flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(model, output_dir, step, args)
    reward_client.close()


if __name__ == "__main__":
    main()
