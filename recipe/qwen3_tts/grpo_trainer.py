import argparse
import importlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from safetensors.torch import save_file
from torch.optim import AdamW
from transformers import AutoConfig

import recipe.qwen3_tts.register  # noqa: F401
from phase0_attention.boundaries import non_streaming_icl_boundaries
from recipe.qwen3_tts.aeam_reward_capture import BatchedAEAMCapture, parse_selected_heads
from verl.utils.qwen3_tts import align_sub_talker_targets

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_qwen3_tts_repo_on_path() -> None:
    candidates: list[Path] = []
    env_repo = os.environ.get("QWEN3_TTS_REPO")
    if env_repo:
        candidates.append(Path(env_repo))

    qwen_spec = importlib.util.find_spec("qwen_tts")
    if qwen_spec is not None and qwen_spec.origin:
        candidates.append(Path(qwen_spec.origin).resolve().parents[1])

    for candidate in candidates:
        if (candidate / "finetuning" / "dataset.py").is_file():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return


_ensure_qwen3_tts_repo_on_path()
from finetuning.dataset import TTSDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Lightweight RL trainer for Qwen3-TTS Base voice-clone post-training.")
    parser.add_argument("--model_path", default=str(_REPO_ROOT / "models" / "Qwen3-TTS-12Hz-1.7B-Base"))
    parser.add_argument("--train_jsonl", required=True)
    parser.add_argument("--output_dir", default="checkpoints/qwen3_tts_grpo")
    parser.add_argument("--reward_fn", default=None, help="Python reward function as module:function or /path/file.py:function")
    parser.add_argument("--algorithm", default="grpo", choices=["grpo", "ppo", "gspo"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--rollout_devices",
        default=None,
        help="Comma-separated devices for parallel rollout generation, e.g. cuda:0,cuda:1 or auto.",
    )
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--prompt_batch_size", type=int, default=1)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--sub_talker_loss_coef", type=float, default=0.3)
    parser.add_argument("--advantage_eps", type=float, default=1e-6)
    parser.add_argument(
        "--component_advantages",
        action="store_true",
        help="Standardize Tone3 S/D/I components independently within each rollout group.",
    )
    parser.add_argument("--component_substitution_weight", type=float, default=1.0)
    parser.add_argument("--component_deletion_weight", type=float, default=1.0)
    parser.add_argument("--component_insertion_weight", type=float, default=1.0)
    parser.add_argument(
        "--component_residual_weight",
        type=float,
        default=0.0,
        help=(
            "When positive, use scalar group advantage plus this weight times the "
            "clipped component advantage. Zero preserves pure component advantages."
        ),
    )
    parser.add_argument(
        "--component_advantage_clip",
        type=float,
        default=2.0,
        help="Absolute clipping bound for the component residual in hybrid mode.",
    )
    parser.add_argument("--policy_epochs", type=int, default=1)
    parser.add_argument(
        "--policy_minibatches",
        type=int,
        default=1,
        help="Split each rollout batch into this many optimizer steps. GSPO uses 4 in the paper setting.",
    )
    parser.add_argument("--clip_ratio", type=float, default=0.2)
    parser.add_argument("--clip_ratio_low", type=float, default=None)
    parser.add_argument("--clip_ratio_high", type=float, default=None)
    parser.add_argument("--ratio_clip_min", type=float, default=-10.0)
    parser.add_argument("--ratio_clip_max", type=float, default=10.0)
    parser.add_argument("--kl_coef", type=float, default=0.01)
    parser.add_argument("--kl_sub_talker_coef", type=float, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--subtalker_temperature", type=float, default=0.9)
    parser.add_argument("--subtalker_top_k", type=int, default=50)
    parser.add_argument("--subtalker_top_p", type=float, default=1.0)
    parser.add_argument("--non_streaming_mode", action="store_true", default=True)
    parser.add_argument("--streaming_mode", dest="non_streaming_mode", action="store_false")
    parser.add_argument("--x_vector_only_mode", action="store_true", default=True)
    parser.add_argument("--icl_mode", dest="x_vector_only_mode", action="store_false")
    parser.add_argument("--save_freq", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--use_ray", action="store_true", help="Run the Qwen3-TTS RL loop with Ray GPU workers.")
    parser.add_argument("--ray_num_workers", type=int, default=None, help="Number of Ray GPU workers. Defaults to rollout device count.")
    parser.add_argument("--ray_address", default=None, help="Ray cluster address. Use 'auto' to connect to an existing cluster.")
    parser.add_argument("--ray_master_addr", default=None, help="Torch distributed master address for Ray workers.")
    parser.add_argument("--ray_master_port", type=int, default=0, help="Torch distributed master port. 0 chooses a free local port.")
    parser.add_argument("--ray_num_cpus_per_worker", type=int, default=4)
    parser.add_argument("--ray_pg_timeout_s", type=int, default=1800)
    parser.add_argument(
        "--ray_reward_on_worker",
        action="store_true",
        help="Compute rewards on rollout workers. Use only for reward functions that score candidates independently.",
    )
    parser.add_argument(
        "--temporal_token_rewards",
        action="store_true",
        help="Apply reward-provided frame credit as per-action GRPO advantages.",
    )
    parser.add_argument(
        "--temporal_reward_weight",
        type=float,
        default=0.25,
        help="Weight of local frame credit added to the sequence-level group advantage.",
    )
    return parser.parse_args()


def torch_dtype(name: str):
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return torch.float32


def resolve_local_model_dir(model_path: str) -> str:
    if os.path.isdir(model_path):
        return model_path
    return snapshot_download(model_path)


def canonical_device(device: torch.device | str) -> str:
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return f"cuda:{torch.cuda.current_device()}"
    return str(device)


def parse_rollout_devices(spec: str | None, default_device: torch.device) -> list[str]:
    if spec is None or spec.strip() == "":
        return [canonical_device(default_device)]

    spec = spec.strip()
    if spec.lower() == "auto":
        if torch.cuda.is_available():
            return [f"cuda:{idx}" for idx in range(torch.cuda.device_count())]
        return ["cpu"]

    devices = []
    seen = set()
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        key = canonical_device(item)
        if key not in seen:
            devices.append(key)
            seen.add(key)
    if not devices:
        raise ValueError("--rollout_devices did not contain any valid devices")
    return devices


def move_tts_to_device(tts: Qwen3TTSModel, device: torch.device | str) -> Qwen3TTSModel:
    device = torch.device(device)
    tts.model.to(device)
    tts.device = device

    speech_tokenizer = getattr(tts.model, "speech_tokenizer", None)
    if speech_tokenizer is not None and getattr(speech_tokenizer, "model", None) is not None:
        speech_tokenizer.model.to(device)
        speech_tokenizer.device = device

    return tts


def load_tts(
    local_model_dir: str,
    dtype: torch.dtype,
    attn_implementation: str,
    device: torch.device | str,
) -> Qwen3TTSModel:
    tts = Qwen3TTSModel.from_pretrained(
        local_model_dir,
        dtype=dtype,
        attn_implementation=attn_implementation,
    )
    return move_tts_to_device(tts, device)


def load_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def import_reward_fn(spec: str | None) -> Callable[..., float]:
    if spec is None:
        return default_reward_fn

    if ":" not in spec:
        raise ValueError("--reward_fn must be module:function or /path/file.py:function")

    module_name, fn_name = spec.split(":", 1)
    if module_name.endswith(".py") or os.path.exists(module_name):
        module_path = Path(module_name).resolve()
        loaded = importlib.util.spec_from_file_location(module_path.stem, module_path)
        if loaded is None or loaded.loader is None:
            raise ValueError(f"Cannot import reward module from {module_path}")
        module = importlib.util.module_from_spec(loaded)
        loaded.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)

    fn = getattr(module, fn_name)
    if not callable(fn):
        raise TypeError(f"Reward target is not callable: {spec}")
    return fn


def default_reward_fn(sample: dict[str, Any], wav: np.ndarray, sample_rate: int, **_: Any) -> float:
    if wav is None or len(wav) == 0 or not np.isfinite(wav).all():
        return -1.0
    duration = float(len(wav)) / float(sample_rate)
    max_duration = float(sample.get("max_duration", 30.0))
    if duration <= 0.2 or duration > max_duration:
        return -1.0
    return min(duration / max_duration, 1.0)


def call_reward(
    reward_fn: Callable[..., float],
    sample: dict[str, Any],
    wav: np.ndarray,
    sample_rate: int,
    codes: torch.Tensor,
) -> float:
    try:
        value = reward_fn(sample=sample, wav=wav, sample_rate=sample_rate, audio_codes=codes)
    except TypeError:
        value = reward_fn(sample, wav, sample_rate, codes)
    return float(value)


def call_rewards(
    reward_fn: Callable[..., float],
    sample: dict[str, Any],
    wavs: list[np.ndarray],
    sample_rate: int,
    codes_list: list[torch.Tensor],
    reward_metadata: list[dict[str, Any]] | None = None,
) -> list[float]:
    return [
        float(result["score"])
        for result in call_reward_results(
            reward_fn,
            sample,
            wavs,
            sample_rate,
            codes_list,
            reward_metadata=reward_metadata,
        )
    ]


def call_reward_results(
    reward_fn: Callable[..., float],
    sample: dict[str, Any],
    wavs: list[np.ndarray],
    sample_rate: int,
    codes_list: list[torch.Tensor],
    reward_metadata: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    module = importlib.import_module(reward_fn.__module__)
    result_fn = getattr(module, "compute_reward_results", None)
    if callable(result_fn):
        try:
            values = result_fn(
                sample=sample,
                wavs=wavs,
                sample_rate=sample_rate,
                audio_codes_list=codes_list,
                reward_metadata=reward_metadata,
            )
        except TypeError:
            values = result_fn(sample, wavs, sample_rate, codes_list)
        if len(values) != len(wavs):
            raise ValueError(f"Batch reward returned {len(values)} results for {len(wavs)} wavs")
        normalized = []
        for value in values:
            if not isinstance(value, dict) or "score" not in value:
                raise TypeError("compute_reward_results must return dicts containing a score")
            item = dict(value)
            item["score"] = float(item["score"])
            if "frame_rewards" in item:
                item["frame_rewards"] = [float(reward) for reward in item["frame_rewards"]]
            normalized.append(item)
        return normalized

    batch_fn = getattr(module, "compute_scores", None)
    if callable(batch_fn):
        try:
            values = batch_fn(
                sample=sample,
                wavs=wavs,
                sample_rate=sample_rate,
                audio_codes_list=codes_list,
                reward_metadata=reward_metadata,
            )
        except TypeError:
            values = batch_fn(sample, wavs, sample_rate, codes_list)
        values = [float(value) for value in values]
        if len(values) != len(wavs):
            raise ValueError(f"Batch reward returned {len(values)} values for {len(wavs)} wavs")
        return [{"score": value} for value in values]
    return [
        {"score": call_reward(reward_fn, sample=sample, wav=wav, sample_rate=sample_rate, codes=codes)}
        for codes, wav in zip(codes_list, wavs)
    ]


@torch.no_grad()
def generate_voice_clone_rollouts(
    tts: Qwen3TTSModel,
    sample: dict[str, Any],
    group_size: int,
    args,
) -> tuple[list[torch.Tensor], list[np.ndarray], int, list[dict[str, Any]] | None]:
    text = sample["text"]
    language = sample.get("language", "Auto")
    ref_audio = sample["ref_audio"]
    ref_text = sample.get("ref_text")

    texts = [text] * group_size
    languages = [language] * group_size
    ref_audios = [ref_audio] * group_size
    ref_texts = [ref_text] * group_size
    xvec_modes = [args.x_vector_only_mode] * group_size

    input_ids = tts._tokenize_texts([tts._build_assistant_text(t) for t in texts])
    prompt_items = tts.create_voice_clone_prompt(
        ref_audio=ref_audios,
        ref_text=ref_texts,
        x_vector_only_mode=xvec_modes,
    )
    voice_clone_prompt = tts._prompt_items_to_voice_clone_prompt(prompt_items)

    ref_ids = []
    for item in prompt_items:
        if item.ref_text is None or item.ref_text == "":
            ref_ids.append(None)
        else:
            ref_ids.append(tts._tokenize_texts([tts._build_ref_text(item.ref_text)])[0])

    generate_kwargs = dict(
        input_ids=input_ids,
        ref_ids=ref_ids,
        voice_clone_prompt=voice_clone_prompt,
        languages=languages,
        non_streaming_mode=args.non_streaming_mode,
        do_sample=True,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        subtalker_dosample=True,
        subtalker_top_k=args.subtalker_top_k,
        subtalker_top_p=args.subtalker_top_p,
        subtalker_temperature=args.subtalker_temperature,
        max_new_tokens=args.max_new_tokens,
    )
    aeam_weight = float(os.environ.get("TONE_AEAM_WEIGHT", "0"))
    capture = None
    if aeam_weight > 0.0:
        target_text_tokens = int(input_ids[0][:, 3:-5].shape[1])
        reference_text_tokens = 0
        reference_audio_tokens = 0
        if not args.x_vector_only_mode:
            reference_text_tokens = int(ref_ids[0][:, 3:-2].shape[1])
            reference_audio_tokens = int(voice_clone_prompt["ref_code"][0].shape[0])
        boundaries = non_streaming_icl_boundaries(
            reference_text_tokens=reference_text_tokens,
            target_text_tokens=target_text_tokens,
            reference_audio_tokens=reference_audio_tokens,
            explicit_language=str(language).lower() != "auto",
            has_speaker_embedding=True,
        )
        capture = BatchedAEAMCapture(
            tts.model.talker.model,
            selected_heads=parse_selected_heads(os.environ.get("TONE_AEAM_HEADS")),
            batch_size=group_size,
            target_text_span=boundaries.target_text,
        )
        with capture:
            codes, _ = tts.model.generate(**generate_kwargs)
    else:
        codes, _ = tts.model.generate(**generate_kwargs)
    reward_metadata = (
        capture.finalize([int(generated.shape[0]) for generated in codes]) if capture else None
    )

    decode_codes = []
    for i, generated in enumerate(codes):
        ref_code = voice_clone_prompt.get("ref_code", [None] * group_size)[i]
        if ref_code is None:
            decode_codes.append(generated)
        else:
            decode_codes.append(torch.cat([ref_code.to(generated.device), generated], dim=0))

    wavs_all, sample_rate = tts.model.speech_tokenizer.decode([{"audio_codes": c} for c in decode_codes])

    wavs = []
    for i, wav in enumerate(wavs_all):
        ref_code = voice_clone_prompt.get("ref_code", [None] * group_size)[i]
        if ref_code is None:
            wavs.append(wav)
            continue
        ref_len = int(ref_code.shape[0])
        total_len = int(decode_codes[i].shape[0])
        cut = int(ref_len / max(total_len, 1) * wav.shape[0])
        wavs.append(wav[cut:])

    return codes, wavs, sample_rate, reward_metadata


def split_count(total: int, parts: int) -> list[tuple[int, int]]:
    parts = max(parts, 1)
    base, remainder = divmod(total, parts)
    offsets = []
    start = 0
    for idx in range(parts):
        count = base + (1 if idx < remainder else 0)
        if count <= 0:
            continue
        offsets.append((start, count))
        start += count
    return offsets


@torch.no_grad()
def generate_voice_clone_rollouts_parallel(
    rollout_models: list[Qwen3TTSModel],
    sample: dict[str, Any],
    group_size: int,
    args,
) -> tuple[list[torch.Tensor], list[np.ndarray], int, list[dict[str, Any]] | None]:
    if len(rollout_models) == 1 or group_size == 1:
        return generate_voice_clone_rollouts(rollout_models[0], sample, group_size, args)

    chunks = split_count(group_size, len(rollout_models))
    results: list[
        tuple[int, list[torch.Tensor], list[np.ndarray], int, list[dict[str, Any]] | None]
    ] = []
    with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
        futures = {
            executor.submit(generate_voice_clone_rollouts, rollout_models[idx], sample, count, args): start
            for idx, (start, count) in enumerate(chunks)
        }
        for future in as_completed(futures):
            start = futures[future]
            codes, wavs, sample_rate, reward_metadata = future.result()
            results.append((start, codes, wavs, sample_rate, reward_metadata))

    results.sort(key=lambda item: item[0])
    sample_rates = {item[3] for item in results}
    if len(sample_rates) != 1:
        raise RuntimeError(f"Rollout workers returned different sample rates: {sorted(sample_rates)}")

    codes_all: list[torch.Tensor] = []
    wavs_all: list[np.ndarray] = []
    metadata_all: list[dict[str, Any]] = []
    for _, codes, wavs, _, reward_metadata in results:
        codes_all.extend(codes)
        wavs_all.extend(wavs)
        if reward_metadata is not None:
            metadata_all.extend(reward_metadata)
    return codes_all, wavs_all, results[0][3], metadata_all or None


@torch.no_grad()
def generate_prompt_batch_rollouts_parallel(
    rollout_models: list[Qwen3TTSModel],
    prompt_batch: list[dict[str, Any]],
    group_size: int,
    args,
) -> list[tuple[int, list[torch.Tensor], list[np.ndarray], int, list[dict[str, Any]] | None]]:
    if len(prompt_batch) == 1:
        codes, wavs, sample_rate, reward_metadata = generate_voice_clone_rollouts_parallel(
            rollout_models,
            prompt_batch[0],
            group_size,
            args,
        )
        return [(0, codes, wavs, sample_rate, reward_metadata)]

    results: list[
        tuple[int, list[torch.Tensor], list[np.ndarray], int, list[dict[str, Any]] | None]
    ] = []
    workers = max(1, min(len(rollout_models), len(prompt_batch)))
    for wave_start in range(0, len(prompt_batch), workers):
        wave = prompt_batch[wave_start : wave_start + workers]
        with ThreadPoolExecutor(max_workers=len(wave)) as executor:
            futures = {
                executor.submit(
                    generate_voice_clone_rollouts,
                    rollout_models[local_idx],
                    sample,
                    group_size,
                    args,
                ): wave_start + local_idx
                for local_idx, sample in enumerate(wave)
            }
            for future in as_completed(futures):
                sample_idx = futures[future]
                codes, wavs, sample_rate, reward_metadata = future.result()
                results.append((sample_idx, codes, wavs, sample_rate, reward_metadata))

    results.sort(key=lambda item: item[0])
    return results


def build_training_batch(sample: dict[str, Any], codes: torch.Tensor, processor, config, device: torch.device):
    item = dict(sample)
    item.setdefault("audio", item["ref_audio"])
    item["audio_codes"] = codes.detach().cpu().tolist()
    dataset = TTSDataset([item], processor, config)
    batch = dataset.collate_fn([dataset[0]])
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def qwen3_tts_nll(model, batch: dict[str, torch.Tensor], sub_talker_loss_coef: float):
    input_ids = batch["input_ids"]
    codec_ids = batch["codec_ids"]
    ref_mels = batch["ref_mels"]
    text_embedding_mask = batch["text_embedding_mask"]
    codec_embedding_mask = batch["codec_embedding_mask"]
    attention_mask = batch["attention_mask"]
    codec_0_labels = batch["codec_0_labels"]
    codec_mask = batch["codec_mask"]

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    speaker_embedding = model.speaker_encoder(ref_mels.to(device).to(dtype)).detach()
    input_text_ids = input_ids[:, :, 0]
    input_codec_ids = input_ids[:, :, 1]

    input_text_embedding = model.talker.text_projection(model.talker.model.text_embedding(input_text_ids))
    input_text_embedding = input_text_embedding * text_embedding_mask
    input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
    input_codec_embedding[:, 6, :] = speaker_embedding

    input_embeddings = input_text_embedding + input_codec_embedding
    for i in range(1, model.talker.config.num_code_groups):
        codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
        codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
        input_embeddings = input_embeddings + codec_i_embedding

    codec_loss_mask = codec_0_labels[:, 1:].ne(-100)
    outputs = model.talker(
        inputs_embeds=input_embeddings[:, :-1, :],
        attention_mask=attention_mask[:, :-1],
        output_hidden_states=True,
    )
    codec_0_loss = F.cross_entropy(
        outputs.logits[codec_loss_mask].float(),
        codec_0_labels[:, 1:][codec_loss_mask],
    )
    hidden_states = outputs.hidden_states[0][-1]
    talker_hidden_states, talker_codec_ids = align_sub_talker_targets(hidden_states, codec_ids, codec_mask)
    sub_talker_logits, _ = model.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)
    sub_talker_labels = talker_codec_ids[:, 1:]
    sub_talker_loss = F.cross_entropy(
        sub_talker_logits.reshape(-1, sub_talker_logits.size(-1)).float(),
        sub_talker_labels.reshape(-1),
        ignore_index=-100,
    )
    loss = codec_0_loss + sub_talker_loss_coef * sub_talker_loss
    return loss, codec_0_loss.detach(), sub_talker_loss.detach()


def qwen3_tts_token_log_probs(
    model,
    batch: dict[str, torch.Tensor],
    sub_talker_loss_coef: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return one policy log-prob per generated codec action for a batch of one.

    The action sequence contains codec-0 frame tokens plus its EOS token and all
    15 autoregressive sub-talker codebook tokens. Token weights are normalized
    within each branch, then the branches receive total weight 1:coef.
    """
    input_ids = batch["input_ids"]
    codec_ids = batch["codec_ids"]
    ref_mels = batch["ref_mels"]
    text_embedding_mask = batch["text_embedding_mask"]
    codec_embedding_mask = batch["codec_embedding_mask"]
    attention_mask = batch["attention_mask"]
    codec_0_labels = batch["codec_0_labels"]
    codec_mask = batch["codec_mask"]

    if input_ids.shape[0] != 1:
        raise ValueError(f"token-level Qwen3-TTS policy scoring expects batch size 1, got {input_ids.shape[0]}")

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    speaker_embedding = model.speaker_encoder(ref_mels.to(device).to(dtype)).detach()
    input_text_ids = input_ids[:, :, 0]
    input_codec_ids = input_ids[:, :, 1]

    input_text_embedding = model.talker.text_projection(model.talker.model.text_embedding(input_text_ids))
    input_text_embedding = input_text_embedding * text_embedding_mask
    input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
    input_codec_embedding[:, 6, :] = speaker_embedding

    input_embeddings = input_text_embedding + input_codec_embedding
    for i in range(1, model.talker.config.num_code_groups):
        codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
        codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
        input_embeddings = input_embeddings + codec_i_embedding

    codec_loss_mask = codec_0_labels[:, 1:].ne(-100)
    outputs = model.talker(
        inputs_embeds=input_embeddings[:, :-1, :],
        attention_mask=attention_mask[:, :-1],
        output_hidden_states=True,
    )
    codec_0_targets = codec_0_labels[:, 1:][codec_loss_mask]
    codec_0_log_probs = -F.cross_entropy(
        outputs.logits[codec_loss_mask].float(),
        codec_0_targets,
        reduction="none",
    )

    hidden_states = outputs.hidden_states[0][-1]
    talker_hidden_states, talker_codec_ids = align_sub_talker_targets(hidden_states, codec_ids, codec_mask)
    sub_talker_logits, _ = model.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)
    sub_talker_targets = talker_codec_ids[:, 1:]
    sub_valid_mask = sub_talker_targets.ne(-100)
    sub_talker_log_probs = -F.cross_entropy(
        sub_talker_logits[sub_valid_mask].float(),
        sub_talker_targets[sub_valid_mask],
        reduction="none",
    )

    token_log_probs = torch.cat((codec_0_log_probs, sub_talker_log_probs), dim=0)
    if token_log_probs.numel() == 0:
        raise ValueError("generated codec sequence contains no policy actions")
    token_weights = codec_branch_token_weights(
        codec_0_log_probs,
        sub_talker_log_probs,
        sub_talker_loss_coef,
    )
    return (
        token_log_probs,
        token_weights,
        -codec_0_log_probs.mean().detach(),
        -sub_talker_log_probs.mean().detach(),
    )


def codec_branch_token_weights(
    codec_0_log_probs: torch.Tensor,
    sub_talker_log_probs: torch.Tensor,
    sub_talker_loss_coef: float,
) -> torch.Tensor:
    """Build per-token weights with fixed codec-0:sub-talker branch totals."""
    if codec_0_log_probs.numel() == 0 or sub_talker_log_probs.numel() == 0:
        raise ValueError("codec-0 and sub-talker branches must both contain policy actions")
    if sub_talker_loss_coef < 0.0:
        raise ValueError(f"sub_talker_loss_coef must be non-negative, got {sub_talker_loss_coef}")

    branch_total = 1.0 + sub_talker_loss_coef
    codec_0_weights = torch.full_like(
        codec_0_log_probs,
        1.0 / (branch_total * codec_0_log_probs.numel()),
    )
    sub_talker_weights = torch.full_like(
        sub_talker_log_probs,
        sub_talker_loss_coef / (branch_total * sub_talker_log_probs.numel()),
    )
    return torch.cat((codec_0_weights, sub_talker_weights), dim=0)


def policy_loss_from_nll(
    nll: torch.Tensor,
    advantage: torch.Tensor,
    old_nll: torch.Tensor | None,
    ref_nll: torch.Tensor | None,
    args,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if old_nll is None:
        raise ValueError(f"{args.algorithm} requires old_nll")

    log_ratio = (old_nll.detach() - nll).clamp(args.ratio_clip_min, args.ratio_clip_max)
    ratio = torch.exp(log_ratio)
    low = args.clip_ratio_low if args.clip_ratio_low is not None else args.clip_ratio
    high = args.clip_ratio_high if args.clip_ratio_high is not None else args.clip_ratio
    clipped_ratio = ratio.clamp(1.0 - low, 1.0 + high)
    surrogate = torch.minimum(ratio * advantage, clipped_ratio * advantage)
    loss = -surrogate

    kl_approx = None
    if ref_nll is not None and args.kl_coef > 0.0:
        # x = log(pi_ref / pi); exp(x) - x - 1 is the differentiable k3 estimator.
        x = (nll - ref_nll.detach()).clamp(args.ratio_clip_min, args.ratio_clip_max)
        kl_approx = torch.exp(x) - x - 1.0
        loss = loss + args.kl_coef * kl_approx

    return loss, ratio.detach(), kl_approx.detach() if kl_approx is not None else None


def policy_loss_from_token_log_probs(
    log_probs: torch.Tensor,
    advantage: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor | None,
    args,
    token_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute the GSPO-token objective from per-action policy log-probs.

    This follows Eq. 17-18 of the GSPO paper: the detached, length-normalized
    sequence importance ratio supplies the forward value while the token-level
    log-probability term supplies each action's policy gradient.
    """
    if log_probs.ndim != 1 or old_log_probs.shape != log_probs.shape:
        raise ValueError(
            f"GSPO token log-probs must be matching vectors, got new={tuple(log_probs.shape)} "
            f"old={tuple(old_log_probs.shape)}"
        )

    if token_weights is None:
        normalized_weights = torch.full_like(log_probs, 1.0 / log_probs.numel())
    else:
        if token_weights.shape != log_probs.shape:
            raise ValueError(
                f"GSPO token weights must match log-probs, got {tuple(token_weights.shape)}"
            )
        if not torch.isfinite(token_weights).all() or torch.any(token_weights < 0.0):
            raise ValueError("GSPO token weights must be finite and non-negative")
        weight_sum = token_weights.sum()
        if weight_sum.item() <= 0.0:
            raise ValueError("GSPO token weights must have a positive sum")
        normalized_weights = token_weights.to(dtype=log_probs.dtype, device=log_probs.device) / weight_sum

    token_log_ratio = log_probs - old_log_probs.detach()
    sequence_log_ratio = (token_log_ratio * normalized_weights).sum()
    differentiable_log_ratio = sequence_log_ratio.detach() + log_probs - log_probs.detach()
    differentiable_log_ratio = differentiable_log_ratio.clamp(args.ratio_clip_min, args.ratio_clip_max)
    token_ratio = torch.exp(differentiable_log_ratio)

    low = args.clip_ratio_low if args.clip_ratio_low is not None else args.clip_ratio
    high = args.clip_ratio_high if args.clip_ratio_high is not None else args.clip_ratio
    clipped_ratio = token_ratio.clamp(1.0 - low, 1.0 + high)
    token_advantage = torch.as_tensor(advantage, dtype=log_probs.dtype, device=log_probs.device)
    if token_advantage.ndim == 0:
        token_advantage = token_advantage.expand_as(log_probs)
    elif token_advantage.shape != log_probs.shape:
        raise ValueError(
            f"token advantages must be scalar or match log-probs, got {tuple(token_advantage.shape)}"
        )
    surrogate = torch.minimum(token_ratio * token_advantage, clipped_ratio * token_advantage)
    loss = -(surrogate * normalized_weights).sum()

    kl_approx = None
    if ref_log_probs is not None and args.kl_coef > 0.0:
        if ref_log_probs.shape != log_probs.shape:
            raise ValueError(
                f"reference token log-probs must match current log-probs, got {tuple(ref_log_probs.shape)}"
            )
        log_ref_over_policy = (ref_log_probs.detach() - log_probs).clamp(
            args.ratio_clip_min, args.ratio_clip_max
        )
        token_kl = torch.exp(log_ref_over_policy) - log_ref_over_policy - 1.0
        kl_approx = (token_kl * normalized_weights).sum()
        loss = loss + args.kl_coef * kl_approx

    sequence_ratio = torch.exp(sequence_log_ratio.detach().clamp(args.ratio_clip_min, args.ratio_clip_max))
    return loss, sequence_ratio, kl_approx.detach() if kl_approx is not None else None


def grpo_loss_from_token_log_probs(
    log_probs: torch.Tensor,
    advantage: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor | None,
    args,
    token_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute clipped per-action GRPO/PPO loss with optional local advantages."""
    if log_probs.ndim != 1 or old_log_probs.shape != log_probs.shape:
        raise ValueError(
            f"token GRPO log-probs must be matching vectors, got new={tuple(log_probs.shape)} "
            f"old={tuple(old_log_probs.shape)}"
        )
    if token_weights is None:
        normalized_weights = torch.full_like(log_probs, 1.0 / log_probs.numel())
    else:
        if token_weights.shape != log_probs.shape:
            raise ValueError("token GRPO weights must match log-probs")
        normalized_weights = token_weights.to(dtype=log_probs.dtype, device=log_probs.device)
        normalized_weights = normalized_weights / normalized_weights.sum()

    token_advantage = torch.as_tensor(advantage, dtype=log_probs.dtype, device=log_probs.device)
    if token_advantage.ndim == 0:
        token_advantage = token_advantage.expand_as(log_probs)
    elif token_advantage.shape != log_probs.shape:
        raise ValueError(
            f"token advantages must be scalar or match log-probs, got {tuple(token_advantage.shape)}"
        )

    log_ratio = (log_probs - old_log_probs.detach()).clamp(
        args.ratio_clip_min, args.ratio_clip_max
    )
    ratio = torch.exp(log_ratio)
    low = args.clip_ratio_low if args.clip_ratio_low is not None else args.clip_ratio
    high = args.clip_ratio_high if args.clip_ratio_high is not None else args.clip_ratio
    clipped_ratio = ratio.clamp(1.0 - low, 1.0 + high)
    surrogate = torch.minimum(ratio * token_advantage, clipped_ratio * token_advantage)
    loss = -(surrogate * normalized_weights).sum()

    kl_approx = None
    if ref_log_probs is not None and args.kl_coef > 0.0:
        if ref_log_probs.shape != log_probs.shape:
            raise ValueError("reference token log-probs must match current log-probs")
        log_ref_over_policy = (ref_log_probs.detach() - log_probs).clamp(
            args.ratio_clip_min, args.ratio_clip_max
        )
        token_kl = torch.exp(log_ref_over_policy) - log_ref_over_policy - 1.0
        kl_approx = (token_kl * normalized_weights).sum()
        loss = loss + args.kl_coef * kl_approx

    mean_ratio = (ratio.detach() * normalized_weights).sum()
    return loss, mean_ratio, kl_approx.detach() if kl_approx is not None else None


def split_policy_minibatches(items: list[Any], count: int) -> list[list[Any]]:
    """Deterministically shard policy items into a fixed number of minibatches."""
    if count <= 0:
        raise ValueError(f"policy_minibatches must be positive, got {count}")
    return [items[index::count] for index in range(count)]


def group_advantages(rewards: list[float], eps: float) -> torch.Tensor:
    values = torch.tensor(rewards, dtype=torch.float32)
    if values.numel() <= 1:
        return torch.zeros_like(values)
    std = values.std(unbiased=False)
    if float(std) < eps:
        return torch.zeros_like(values)
    return (values - values.mean()) / (std + eps)


def component_group_advantages(
    reward_results: list[dict[str, Any]],
    eps: float,
    substitution_weight: float = 1.0,
    deletion_weight: float = 1.0,
    insertion_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, bool]]:
    """Combine independently normalized Tone3 S/D/I group advantages."""
    component_weights = {
        "substitutions": float(substitution_weight),
        "deletions": float(deletion_weight),
        "insertions": float(insertion_weight),
    }
    if any(weight < 0.0 for weight in component_weights.values()):
        raise ValueError("component advantage weights must be >= 0")
    if not any(component_weights.values()):
        raise ValueError("at least one component advantage weight must be positive")

    diagnostics = [result.get("diagnostics", {}) for result in reward_results]
    required = {"reference_length", *component_weights}
    if not diagnostics or any(
        item.get("valid") is not True or not required.issubset(item)
        for item in diagnostics
    ):
        fallback = group_advantages(
            [float(result.get("score", -1.0)) for result in reward_results], eps
        )
        return fallback, {"scalar_fallback": bool(torch.count_nonzero(fallback))}

    total = torch.zeros(len(diagnostics), dtype=torch.float32)
    active: dict[str, bool] = {}
    active_weight_square_sum = 0.0
    for name, weight in component_weights.items():
        if weight == 0.0:
            active[name] = False
            continue
        component_rewards = [
            -float(item[name]) / max(float(item["reference_length"]), 1.0)
            for item in diagnostics
        ]
        advantage = group_advantages(component_rewards, eps)
        is_active = bool(torch.count_nonzero(advantage))
        active[name] = is_active
        if is_active:
            total += weight * advantage
            active_weight_square_sum += weight * weight

    if active_weight_square_sum > 0.0:
        total /= math.sqrt(active_weight_square_sum)
    return total, active


def hybrid_component_group_advantages(
    rewards: list[float],
    reward_results: list[dict[str, Any]],
    eps: float,
    residual_weight: float,
    component_clip: float,
    substitution_weight: float = 1.0,
    deletion_weight: float = 1.0,
    insertion_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, bool]]:
    """Anchor GRPO ordering to scalar Tone3 reward and add clipped S/D/I credit."""
    if residual_weight <= 0.0:
        raise ValueError("component residual weight must be positive in hybrid mode")
    if component_clip <= 0.0:
        raise ValueError("component advantage clip must be positive in hybrid mode")

    scalar = group_advantages(rewards, eps)
    component, active = component_group_advantages(
        reward_results,
        eps,
        substitution_weight=substitution_weight,
        deletion_weight=deletion_weight,
        insertion_weight=insertion_weight,
    )
    if "scalar_fallback" in active:
        return scalar, active
    component = component.clamp(min=-component_clip, max=component_clip)
    return (scalar + residual_weight * component) / (1.0 + residual_weight), active


def reward_diagnostic_summary(reward_results: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate content diagnostics without coupling the trainer to a reward."""
    if not reward_results:
        return {}
    diagnostics = [result.get("diagnostics", {}) for result in reward_results]
    valid = [item for item in diagnostics if item.get("valid") is True]
    summary = {"reward_valid_fraction": len(valid) / len(diagnostics)}
    if not valid:
        return summary

    for key in (
        "substitutions",
        "deletions",
        "insertions",
        "precision",
        "recall",
        "duration",
        "aeam_penalty",
        "count_error",
        "eos_error",
        "trailing_deletions",
        "trailing_insertions",
        "tone3_edit_count",
        "speechjudge_score",
    ):
        values = [float(item[key]) for item in valid if key in item]
        if values:
            summary[f"reward_{key}_mean"] = float(np.mean(values))

    edit_items = [
        item for item in valid if all(key in item for key in ("substitutions", "deletions", "insertions"))
    ]
    if edit_items:
        summary["reward_exact_match_fraction"] = float(
            np.mean(
                [
                    int(item["substitutions"]) + int(item["deletions"]) + int(item["insertions"]) == 0
                    for item in edit_items
                ]
            )
        )

    judge_items = [item for item in valid if "speechjudge_valid" in item]
    if judge_items:
        judge_valid = [item for item in judge_items if item["speechjudge_valid"] is True]
        summary["reward_speechjudge_valid_fraction"] = len(judge_valid) / len(judge_items)
        judge_scores = [float(item["speechjudge_score"]) for item in judge_valid]
        if judge_scores:
            summary["reward_speechjudge_std"] = float(np.std(judge_scores))
            summary["reward_speechjudge_unique_count"] = float(len(set(judge_scores)))

    frame_results = [result for result in reward_results if result.get("frame_rewards")]
    if frame_results:
        frame_values = [
            float(value)
            for result in frame_results
            for value in result["frame_rewards"][:-1]
        ]
        eos_values = [float(result["frame_rewards"][-1]) for result in frame_results]
        if frame_values:
            summary["reward_negative_frame_fraction"] = float(
                np.mean([value < 0.0 for value in frame_values])
            )
        summary["reward_negative_eos_fraction"] = float(
            np.mean([value < 0.0 for value in eos_values])
        )
    return summary


def temporal_action_advantages(
    reward_results: list[dict[str, Any]],
    sequence_advantages: torch.Tensor,
    codes_list: list[torch.Tensor],
    local_weight: float,
) -> list[float | list[float]]:
    """Expand frame credit to codec-0/EOS and autoregressive sub-talker actions."""
    if len(reward_results) != len(codes_list) or len(reward_results) != sequence_advantages.numel():
        raise ValueError("temporal advantage inputs must contain one item per rollout")
    outputs: list[float | list[float]] = []
    for result, sequence_advantage, codes in zip(reward_results, sequence_advantages, codes_list):
        frame_rewards = result.get("frame_rewards")
        scalar = float(sequence_advantage)
        if frame_rewards is None:
            outputs.append(scalar)
            continue
        if codes.ndim != 2 or codes.shape[1] < 2:
            raise ValueError(f"expected [frames, codebooks] codec tensor, got {tuple(codes.shape)}")
        frame_count = int(codes.shape[0])
        if len(frame_rewards) != frame_count + 1:
            raise ValueError(
                f"frame reward count must be frames+EOS ({frame_count + 1}), got {len(frame_rewards)}"
            )
        # Local credit redistributes a group-relative advantage without creating
        # an absolute policy gradient when every rollout in the group ties.
        codec_advantages = [
            scalar + local_weight * abs(scalar) * float(value) for value in frame_rewards
        ]
        sub_talker_advantages = [
            value
            for value in codec_advantages[:-1]
            for _ in range(int(codes.shape[1]) - 1)
        ]
        outputs.append(codec_advantages + sub_talker_advantages)
    return outputs


def remove_model_files(output_dir: str):
    output = Path(output_dir)
    patterns = ["model*.safetensors", "model.safetensors.index.json", "pytorch_model*.bin", "pytorch_model.bin.index.json"]
    for pattern in patterns:
        for path in output.glob(pattern):
            path.unlink()


def save_checkpoint(tts: Qwen3TTSModel, base_model_dir: str, output_dir: str, overwrite: bool = True):
    output = Path(output_dir)
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"{output_dir} already exists")
        shutil.rmtree(output)
    shutil.copytree(base_model_dir, output_dir)
    remove_model_files(output_dir)
    state_dict = {
        key: value.detach().cpu().contiguous()
        for key, value in tts.model.state_dict().items()
    }
    save_file(state_dict, os.path.join(output_dir, "model.safetensors"))
    tts.processor.save_pretrained(output_dir)


def sync_rollout_models(source: Qwen3TTSModel, rollout_models: list[Qwen3TTSModel]):
    if len(rollout_models) <= 1:
        return
    source_state = source.model.state_dict()
    for rollout_model in rollout_models[1:]:
        rollout_model.model.load_state_dict(source_state, strict=True)


def format_eta(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "unknown"
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def main():
    args = parse_args()
    if args.use_ray:
        from recipe.qwen3_tts.ray_grpo_trainer import ray_main

        ray_main(args)
        return

    torch.set_num_threads(max(1, int(os.environ.get("TORCH_NUM_THREADS", "1"))))
    torch.set_num_interop_threads(max(1, int(os.environ.get("TORCH_NUM_INTEROP_THREADS", "1"))))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.group_size < 2:
        raise ValueError("--group_size must be >= 2 for grouped RL post-training")
    if args.policy_epochs < 1:
        raise ValueError("--policy_epochs must be >= 1")
    if args.kl_coef < 0.0:
        raise ValueError("--kl_coef must be >= 0")
    if args.sub_talker_loss_coef < 0.0:
        raise ValueError("--sub_talker_loss_coef must be >= 0")
    if args.temporal_token_rewards and args.algorithm != "grpo":
        raise ValueError("--temporal_token_rewards currently requires --algorithm grpo")
    if args.temporal_reward_weight < 0.0:
        raise ValueError("--temporal_reward_weight must be >= 0")
    if args.component_residual_weight < 0.0:
        raise ValueError("--component_residual_weight must be >= 0")
    if args.component_advantage_clip <= 0.0:
        raise ValueError("--component_advantage_clip must be > 0")
    component_weights = (
        args.component_substitution_weight,
        args.component_deletion_weight,
        args.component_insertion_weight,
    )
    if any(weight < 0.0 for weight in component_weights):
        raise ValueError("component advantage weights must be >= 0")
    if args.component_advantages and not any(component_weights):
        raise ValueError("component advantages require at least one positive weight")

    local_model_dir = resolve_local_model_dir(args.model_path)
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    dtype = torch_dtype(args.dtype if device.type != "cpu" else "fp32")
    rollout_devices = parse_rollout_devices(args.rollout_devices, device)
    main_device = canonical_device(device)
    print(
        json.dumps(
            {
                "requested_rollout_devices": rollout_devices,
                "train_device": main_device,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    tts = load_tts(local_model_dir, dtype, args.attn_implementation, device)
    if getattr(tts.model, "speaker_encoder", None) is None:
        raise ValueError("Qwen3-TTS GRPO training requires a Base checkpoint with speaker_encoder.")

    ref_model = None
    if args.kl_coef > 0.0:
        ref_model = load_tts(local_model_dir, dtype, args.attn_implementation, device)
        ref_model.model.eval()
        for parameter in ref_model.model.parameters():
            parameter.requires_grad_(False)

    rollout_models = [tts]
    extra_rollout_devices = [rollout_device for rollout_device in rollout_devices if rollout_device != main_device]
    for rollout_device in extra_rollout_devices:
        print(json.dumps({"loading_rollout_device": rollout_device}, ensure_ascii=False), flush=True)
        rollout_model = load_tts(local_model_dir, dtype, args.attn_implementation, rollout_device)
        rollout_model.model.eval()
        rollout_models.append(rollout_model)
    print(
        json.dumps(
            {
                "rollout_devices": [canonical_device(next(model.model.parameters()).device) for model in rollout_models],
                "train_device": main_device,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    config = AutoConfig.from_pretrained(local_model_dir)
    data = load_jsonl(args.train_jsonl)
    steps_per_epoch = math.ceil(len(data) / args.prompt_batch_size) if data else 0
    planned_steps = steps_per_epoch * args.num_epochs
    if args.max_steps > 0:
        planned_steps = min(planned_steps, args.max_steps)
    print(
        json.dumps(
            {
                "train_samples": len(data),
                "prompt_batch_size": args.prompt_batch_size,
                "group_size": args.group_size,
                "algorithm": args.algorithm,
                "policy_epochs": args.policy_epochs,
                "policy_minibatches": args.policy_minibatches,
                "sub_talker_loss_coef": args.sub_talker_loss_coef,
                "component_advantages": args.component_advantages,
                "component_weights": {
                    "substitutions": args.component_substitution_weight,
                    "deletions": args.component_deletion_weight,
                    "insertions": args.component_insertion_weight,
                },
                "component_residual_weight": args.component_residual_weight,
                "component_advantage_clip": args.component_advantage_clip,
                "num_epochs": args.num_epochs,
                "max_steps": args.max_steps,
                "steps_per_epoch": steps_per_epoch,
                "planned_steps": planned_steps,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    reward_fn = import_reward_fn(args.reward_fn)
    optimizer = AdamW(tts.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    output_root = Path(args.output_dir)
    if output_root.exists() and args.overwrite:
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    global_step = 0
    train_begin_time = time.perf_counter()
    for epoch in range(args.num_epochs):
        if args.shuffle:
            random.shuffle(data)

        for start in range(0, len(data), args.prompt_batch_size):
            step_start_time = time.perf_counter()
            prompt_batch = data[start : start + args.prompt_batch_size]
            step_rewards = []
            step_losses = []
            step_codec_losses = []
            step_sub_losses = []
            step_advantages = []
            step_ratios = []
            step_kls = []
            step_grad_norms = []
            step_reward_results = []
            zero_advantage_groups = 0
            component_active_groups = {
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
                "scalar_fallback": 0,
            }

            for rollout_model in rollout_models:
                rollout_model.model.eval()
            rollout_start_time = time.perf_counter()
            rollout_results = generate_prompt_batch_rollouts_parallel(
                rollout_models,
                prompt_batch,
                args.group_size,
                args,
            )
            rollout_seconds = time.perf_counter() - rollout_start_time

            train_start_time = time.perf_counter()
            policy_items = []
            for sample_idx, codes_list, wavs, sample_rate, reward_metadata in rollout_results:
                sample = prompt_batch[sample_idx]
                reward_results = call_reward_results(
                    reward_fn,
                    sample=sample,
                    wavs=wavs,
                    sample_rate=sample_rate,
                    codes_list=codes_list,
                    reward_metadata=reward_metadata,
                )
                rewards = [float(result["score"]) for result in reward_results]
                step_reward_results.extend(reward_results)
                if args.component_advantages:
                    if args.component_residual_weight > 0.0:
                        advantages, active_components = hybrid_component_group_advantages(
                            rewards,
                            reward_results,
                            args.advantage_eps,
                            residual_weight=args.component_residual_weight,
                            component_clip=args.component_advantage_clip,
                            substitution_weight=args.component_substitution_weight,
                            deletion_weight=args.component_deletion_weight,
                            insertion_weight=args.component_insertion_weight,
                        )
                    else:
                        advantages, active_components = component_group_advantages(
                            reward_results,
                            args.advantage_eps,
                            substitution_weight=args.component_substitution_weight,
                            deletion_weight=args.component_deletion_weight,
                            insertion_weight=args.component_insertion_weight,
                        )
                    for name, active in active_components.items():
                        component_active_groups[name] += int(active)
                    advantages = advantages.to(device)
                else:
                    advantages = group_advantages(rewards, args.advantage_eps).to(device)
                if torch.count_nonzero(advantages).item() == 0:
                    zero_advantage_groups += 1
                step_rewards.extend(rewards)
                step_advantages.extend(float(value) for value in advantages.detach().cpu())

                rollout_advantages = (
                    temporal_action_advantages(
                        reward_results,
                        advantages.detach().cpu(),
                        codes_list,
                        args.temporal_reward_weight,
                    )
                    if args.temporal_token_rewards
                    else [float(value) for value in advantages.detach().cpu()]
                )
                for rollout_idx, codes in enumerate(codes_list):
                    train_batch = build_training_batch(sample, codes, tts.processor, config, device)
                    tts.model.eval()
                    with torch.no_grad():
                        if args.algorithm == "gspo" or args.temporal_token_rewards:
                            old_policy_values, _, _, _ = qwen3_tts_token_log_probs(
                                tts.model,
                                train_batch,
                                sub_talker_loss_coef=args.sub_talker_loss_coef,
                            )
                            ref_policy_values = None
                            if ref_model is not None:
                                ref_policy_values, _, _, _ = qwen3_tts_token_log_probs(
                                    ref_model.model,
                                    train_batch,
                                    sub_talker_loss_coef=args.sub_talker_loss_coef,
                                )
                        else:
                            old_policy_values, _, _ = qwen3_tts_nll(
                                tts.model,
                                train_batch,
                                sub_talker_loss_coef=args.sub_talker_loss_coef,
                            )
                            ref_policy_values = None
                            if ref_model is not None:
                                ref_policy_values, _, _ = qwen3_tts_nll(
                                    ref_model.model,
                                    train_batch,
                                    sub_talker_loss_coef=args.sub_talker_loss_coef,
                                )
                    policy_items.append(
                        (
                            train_batch,
                            torch.as_tensor(rollout_advantages[rollout_idx], device=device),
                            old_policy_values,
                            ref_policy_values,
                        )
                    )

            policy_minibatches = split_policy_minibatches(policy_items, args.policy_minibatches)
            for _ in range(args.policy_epochs):
                for policy_minibatch in policy_minibatches:
                    if not policy_minibatch:
                        continue
                    optimizer.zero_grad(set_to_none=True)
                    tts.model.train()
                    loss_scale = float(len(policy_minibatch))
                    for train_batch, advantage, old_policy_values, ref_policy_values in policy_minibatch:
                        if args.algorithm == "gspo" or args.temporal_token_rewards:
                            policy_values, token_weights, codec_loss, sub_loss = qwen3_tts_token_log_probs(
                                tts.model,
                                train_batch,
                                sub_talker_loss_coef=args.sub_talker_loss_coef,
                            )
                            loss_fn = (
                                policy_loss_from_token_log_probs
                                if args.algorithm == "gspo"
                                else grpo_loss_from_token_log_probs
                            )
                            raw_policy_loss, ratio, kl_val = loss_fn(
                                policy_values, advantage, old_policy_values, ref_policy_values, args,
                                token_weights=token_weights,
                            )
                        else:
                            policy_values, codec_loss, sub_loss = qwen3_tts_nll(
                                tts.model,
                                train_batch,
                                sub_talker_loss_coef=args.sub_talker_loss_coef,
                            )
                            raw_policy_loss, ratio, kl_val = policy_loss_from_nll(
                                policy_values,
                                advantage,
                                old_policy_values,
                                ref_policy_values,
                                args,
                            )
                        loss = raw_policy_loss / loss_scale
                        loss.backward()
                        step_losses.append(float(loss.detach().cpu()))
                        step_codec_losses.append(float(codec_loss.cpu()))
                        step_sub_losses.append(float(sub_loss.cpu()))
                        step_ratios.append(float(ratio.cpu()))
                        if kl_val is not None:
                            step_kls.append(float(kl_val.cpu()))

                    grad_norm = torch.nn.utils.clip_grad_norm_(tts.model.parameters(), args.max_grad_norm)
                    optimizer.step()
                    step_grad_norms.append(
                        float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm)
                    )
            sync_rollout_models(tts, rollout_models)
            train_seconds = time.perf_counter() - train_start_time

            global_step += 1
            step_seconds = time.perf_counter() - step_start_time
            elapsed_seconds = time.perf_counter() - train_begin_time
            avg_step_seconds = elapsed_seconds / max(global_step, 1)
            remaining_steps = max(planned_steps - global_step, 0)
            eta_seconds = remaining_steps * avg_step_seconds
            finish_at = datetime.now() + timedelta(seconds=eta_seconds)
            generated_rollouts = len(rollout_results) * args.group_size
            reward_mean = float(np.mean(step_rewards)) if step_rewards else math.nan
            reward_std = float(np.std(step_rewards)) if step_rewards else math.nan
            loss_mean = float(np.mean(step_losses)) if step_losses else math.nan
            advantage_abs_mean = float(np.mean(np.abs(step_advantages))) if step_advantages else math.nan
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "step": global_step,
                        "total_steps": planned_steps,
                        "remaining_steps": remaining_steps,
                        "progress_percent": 100.0 * global_step / max(planned_steps, 1),
                        "elapsed": format_eta(elapsed_seconds),
                        "eta": format_eta(eta_seconds),
                        "eta_seconds": eta_seconds,
                        "finish_at": finish_at.strftime("%Y-%m-%d %H:%M:%S"),
                        "avg_step_seconds": avg_step_seconds,
                        "algorithm": args.algorithm,
                        "reward_mean": reward_mean,
                        "reward_std": reward_std,
                        "loss": loss_mean,
                        "codec_0_loss": float(np.mean(step_codec_losses)) if step_codec_losses else math.nan,
                        "sub_talker_loss": float(np.mean(step_sub_losses)) if step_sub_losses else math.nan,
                        "advantage_abs_mean": advantage_abs_mean,
                        "ratio_mean": float(np.mean(step_ratios)) if step_ratios else math.nan,
                        "ratio_std": float(np.std(step_ratios)) if step_ratios else math.nan,
                        "kl_approx_mean": float(np.mean(step_kls)) if step_kls else math.nan,
                        "kl_coef": args.kl_coef,
                        "zero_advantage_groups": zero_advantage_groups,
                        "component_active_substitution_groups": component_active_groups["substitutions"],
                        "component_active_deletion_groups": component_active_groups["deletions"],
                        "component_active_insertion_groups": component_active_groups["insertions"],
                        "component_scalar_fallback_groups": component_active_groups["scalar_fallback"],
                        "grad_norm": float(np.mean(step_grad_norms)) if step_grad_norms else math.nan,
                        "generated_rollouts": generated_rollouts,
                        "rollout_seconds": rollout_seconds,
                        "train_seconds": train_seconds,
                        "step_seconds": step_seconds,
                        "rollouts_per_second": generated_rollouts / max(step_seconds, 1e-6),
                        **reward_diagnostic_summary(step_reward_results),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

            if args.save_freq > 0 and global_step % args.save_freq == 0:
                save_checkpoint(tts, local_model_dir, str(output_root / f"global_step_{global_step}"), overwrite=True)

            if args.max_steps > 0 and global_step >= args.max_steps:
                save_checkpoint(tts, local_model_dir, str(output_root / "final"), overwrite=True)
                return

        save_checkpoint(tts, local_model_dir, str(output_root / f"epoch_{epoch}"), overwrite=True)

    save_checkpoint(tts, local_model_dir, str(output_root / "final"), overwrite=True)


if __name__ == "__main__":
    main()
