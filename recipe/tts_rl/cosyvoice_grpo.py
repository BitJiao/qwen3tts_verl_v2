#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import os
import random
import sys
import uuid
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from recipe.tts_rl.common import (  # noqa: E402
    append_jsonl,
    categorical_action_log_probs,
    clipped_grpo_loss,
    filtered_logits,
    group_advantages,
    load_jsonl,
    PinyinRewardClient,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TONE3 pinyin GRPO for CosyVoice2 and CosyVoice3")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--train_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--cosyvoice_root", default="/opt/data/private/jsj/CosyVoice")
    parser.add_argument("--resume_llm", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asr_model", default="/opt/data/private/jsj/Qwen3-ASR-1.7B")
    parser.add_argument("--asr_device_index", type=int, default=0)
    parser.add_argument("--asr_python", default="/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python")
    parser.add_argument("--asr_overlay", default="/opt/data/private/jsj/envs/qwen3asr_overlay")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--kl_coef", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=25)
    parser.add_argument("--min_token_text_ratio", type=float, default=2.0)
    parser.add_argument("--max_token_text_ratio", type=float, default=20.0)
    parser.add_argument("--train_last_n_layers", type=int, default=4)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def configure_imports(cosyvoice_root: str) -> None:
    root = Path(cosyvoice_root).resolve()
    sys.path.insert(0, str(root / "third_party" / "Matcha-TTS"))
    sys.path.insert(0, str(root))


def move_inputs(inputs: dict, device: torch.device) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}


def prepare_frontend(cosy, sample: dict, device: torch.device) -> dict:
    text = cosy.frontend.text_normalize(str(sample["text"]), split=False, text_frontend=True)
    prompt_text = str(sample.get("ref_text") or sample.get("prompt_text") or sample.get("source_text") or "")
    if not prompt_text:
        raise ValueError("CosyVoice GRPO samples require ref_text, prompt_text, or source_text")
    prompt_text = cosy.frontend.text_normalize(prompt_text, split=False, text_frontend=True)
    if cosy.__class__.__name__ == "CosyVoice3":
        prompt_text = "You are a helpful assistant.<|endofprompt|>" + prompt_text
    inputs = cosy.frontend.frontend_zero_shot(
        text,
        prompt_text,
        str(sample["ref_audio"]),
        cosy.sample_rate,
        "",
    )
    return move_inputs(inputs, device)


def prompt_embeddings(policy: torch.nn.Module, inputs: dict) -> tuple[torch.Tensor, int, int]:
    text = torch.cat([inputs["prompt_text"], inputs["text"]], dim=1)
    text_emb = policy.llm.model.model.embed_tokens(text)
    class_name = policy.__class__.__name__
    if class_name == "CosyVoice3LM":
        sos_emb = policy.speech_embedding.weight[policy.sos].reshape(1, 1, -1)
        task_emb = policy.speech_embedding.weight[policy.task_id].reshape(1, 1, -1)
    elif class_name == "Qwen2LM":
        sos_emb = policy.llm_embedding.weight[policy.sos].reshape(1, 1, -1)
        task_emb = policy.llm_embedding.weight[policy.task_id].reshape(1, 1, -1)
    else:
        raise TypeError(f"Unsupported CosyVoice language model: {class_name}")
    prompt_speech = inputs["llm_prompt_speech_token"]
    if prompt_speech.shape[1]:
        prompt_speech_emb = policy.speech_embedding(prompt_speech)
    else:
        prompt_speech_emb = text_emb.new_zeros((1, 0, policy.llm_input_size))
    prefix = torch.cat([sos_emb, text_emb, task_emb, prompt_speech_emb], dim=1)
    target_text_len = int(inputs["text_len"].item())
    return prefix, int(target_text_len), int(prefix.shape[1])


@torch.no_grad()
def sample_actions(
    policy: torch.nn.Module,
    inputs: dict,
    *,
    temperature: float,
    top_k: int,
    min_ratio: float,
    max_ratio: float,
) -> torch.Tensor:
    prefix, text_len, _ = prompt_embeddings(policy, inputs)
    min_len = max(1, int(text_len * min_ratio))
    max_len = max(min_len + 1, int(text_len * max_ratio))
    stop_ids = list(policy.stop_token_ids)
    actions: list[int] = []
    lm_input = prefix
    cache = None
    for index in range(max_len):
        mask = torch.tril(torch.ones((1, lm_input.shape[1], lm_input.shape[1]), device=lm_input.device, dtype=torch.bool))
        hidden, cache = policy.llm.forward_one_step(lm_input, masks=mask, cache=cache)
        logits = policy.llm_decoder(hidden[:, -1]).squeeze(0)
        distribution_logits = filtered_logits(
            logits,
            temperature=temperature,
            top_k=top_k,
            forbidden_ids=stop_ids if index < min_len else (),
        )
        action = int(torch.multinomial(distribution_logits.softmax(dim=-1), 1).item())
        actions.append(action)
        if action in stop_ids:
            break
        lm_input = policy.speech_embedding.weight[action].reshape(1, 1, -1)
    return torch.tensor(actions, device=prefix.device, dtype=torch.long)


def teacher_forced_log_probs(
    policy: torch.nn.Module,
    inputs: dict,
    actions: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    min_ratio: float,
) -> torch.Tensor:
    prefix, text_len, prefix_len = prompt_embeddings(policy, inputs)
    speech_actions = actions[:-1]
    if speech_actions.numel():
        suffix = policy.speech_embedding(speech_actions).unsqueeze(0)
        lm_input = torch.cat([prefix, suffix], dim=1)
    else:
        lm_input = prefix
    lengths = torch.tensor([lm_input.shape[1]], device=lm_input.device, dtype=torch.long)
    hidden, _ = policy.llm(lm_input, lengths)
    logits = policy.llm_decoder(hidden[:, prefix_len - 1 : prefix_len - 1 + actions.numel()]).squeeze(0)
    min_len = max(1, int(text_len * min_ratio))
    values = []
    for index, (step_logits, action) in enumerate(zip(logits, actions)):
        values.append(
            categorical_action_log_probs(
                step_logits.unsqueeze(0),
                action.unsqueeze(0),
                temperature=temperature,
                top_k=top_k,
                forbidden_ids=policy.stop_token_ids if index < min_len else (),
            ).squeeze(0)
        )
    return torch.stack(values)


@torch.no_grad()
def decode_actions(cosy, inputs: dict, actions: torch.Tensor) -> np.ndarray:
    speech_actions = actions[actions < cosy.model.llm.speech_token_size]
    if speech_actions.numel() == 0:
        return np.zeros(1, dtype=np.float32)
    request_id = str(uuid.uuid4())
    cosy.model.hift_cache_dict[request_id] = None
    try:
        wav = cosy.model.token2wav(
            token=speech_actions.unsqueeze(0),
            prompt_token=inputs["flow_prompt_speech_token"],
            prompt_feat=inputs["prompt_speech_feat"],
            embedding=inputs["flow_embedding"],
            token_offset=0,
            uuid=request_id,
            stream=False,
            finalize=True,
        )
        return wav.squeeze().float().cpu().numpy()
    finally:
        cosy.model.hift_cache_dict.pop(request_id, None)


def select_trainable_parameters(policy: torch.nn.Module, last_n: int) -> list[torch.nn.Parameter]:
    policy.requires_grad_(False)
    layers = policy.llm.model.model.layers
    if last_n <= 0 or last_n > len(layers):
        selected_layers = layers
    else:
        selected_layers = layers[-last_n:]
    modules = [*selected_layers, policy.llm.model.model.norm, policy.llm_decoder, policy.speech_embedding]
    if hasattr(policy, "llm_embedding"):
        modules.append(policy.llm_embedding)
    for module in modules:
        module.requires_grad_(True)
    parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("No CosyVoice LLM parameters selected for training")
    return parameters


def save_llm(policy: torch.nn.Module, output_dir: Path, step: int, model_dir: str, args: argparse.Namespace) -> None:
    checkpoint_dir = output_dir / f"step_{step}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), checkpoint_dir / "llm.pt")
    (checkpoint_dir / "base_model.txt").write_text(str(Path(model_dir).resolve()) + "\n", encoding="utf-8")
    (checkpoint_dir / "command.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    configure_imports(args.cosyvoice_root)
    from cosyvoice.cli.cosyvoice import AutoModel

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    os.environ["REWARD_ASR_BACKEND"] = "qwen3_asr"
    os.environ["ASR_MODEL_PATH"] = args.asr_model
    os.environ["ASR_DEVICE_INDEX"] = str(args.asr_device_index)

    load_kwargs = dict(model_dir=args.model_dir, load_trt=False, load_vllm=False, fp16=False)
    if not (Path(args.model_dir) / "cosyvoice3.yaml").is_file():
        load_kwargs["load_jit"] = False
    cosy = AutoModel(**load_kwargs)
    cosy.model.device = device
    policy = cosy.model.llm.to(device)
    cosy.model.flow.to(device).eval().requires_grad_(False)
    cosy.model.hift.to(device).eval().requires_grad_(False)
    if args.resume_llm:
        policy.load_state_dict(torch.load(args.resume_llm, map_location="cpu"), strict=True)

    reference = copy.deepcopy(policy).eval().requires_grad_(False) if args.kl_coef > 0 else None
    trainable = select_trainable_parameters(policy, args.train_last_n_layers)
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    rows = load_jsonl(args.train_jsonl)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.jsonl"
    frontend_cache: dict[int, dict] = {}
    reward_client = PinyinRewardClient(
        args.asr_python,
        args.asr_overlay,
        args.asr_model,
        args.asr_device_index,
    )

    for step in range(1, args.steps + 1):
        row_index = (step - 1) % len(rows)
        sample = rows[row_index]
        if row_index not in frontend_cache:
            frontend_cache[row_index] = prepare_frontend(cosy, sample, device)
        inputs = frontend_cache[row_index]

        policy.eval()
        actions = [
            sample_actions(
                policy,
                inputs,
                temperature=args.temperature,
                top_k=args.top_k,
                min_ratio=args.min_token_text_ratio,
                max_ratio=args.max_token_text_ratio,
            )
            for _ in range(args.group_size)
        ]
        with torch.no_grad():
            old_log_probs = [
                teacher_forced_log_probs(
                    policy,
                    inputs,
                    action,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    min_ratio=args.min_token_text_ratio,
                )
                for action in actions
            ]
            wavs = [decode_actions(cosy, inputs, action) for action in actions]
        reward = reward_client.score(str(sample["text"]), wavs, cosy.sample_rate, sample.get("language", "Chinese"))
        advantages = group_advantages(reward.scores).to(device)

        optimizer.zero_grad(set_to_none=True)
        # Evaluation mode keeps dropout disabled while still allowing gradients,
        # so the recomputed on-policy probability matches the rollout exactly.
        policy.eval()
        losses = []
        metrics = []
        for group_index, action in enumerate(actions):
            current = teacher_forced_log_probs(
                policy,
                inputs,
                action,
                temperature=args.temperature,
                top_k=args.top_k,
                min_ratio=args.min_token_text_ratio,
            )
            ref = None
            if reference is not None:
                with torch.no_grad():
                    ref = teacher_forced_log_probs(
                        reference,
                        inputs,
                        action,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        min_ratio=args.min_token_text_ratio,
                    )
            token_advantage = advantages[group_index].expand_as(current)
            loss, item_metrics = clipped_grpo_loss(
                current,
                old_log_probs[group_index],
                token_advantage,
                args.clip_eps,
                ref,
                args.kl_coef,
            )
            losses.append(loss)
            metrics.append(item_metrics)
        total_loss = torch.stack(losses).mean()
        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        optimizer.step()

        record = {
            "step": step,
            "text": sample["text"],
            "scores": reward.scores,
            "hypotheses": reward.hypotheses,
            "advantages": advantages.tolist(),
            "token_lengths": [int(action.numel()) for action in actions],
            "loss": float(total_loss.detach()),
            "grad_norm": float(grad_norm),
            "ratio_mean": float(np.mean([item["ratio_mean"] for item in metrics])),
        }
        append_jsonl(log_path, record)
        print(record, flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_llm(policy, output_dir, step, args.model_dir, args)
    reward_client.close()


if __name__ == "__main__":
    main()
