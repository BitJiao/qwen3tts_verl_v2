from __future__ import annotations

import importlib.util
import atexit
import json
import math
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
from multiprocessing.connection import Client

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RewardResult:
    scores: list[float]
    hypotheses: list[str]


def text_error_counts(reference: str, hypothesis: str) -> dict[str, int]:
    """Character/word Levenshtein counts using the same normalization as the reward."""
    global _REWARD_MODULE
    if _REWARD_MODULE is None:
        _REWARD_MODULE = _load_local_reward_module()
    ref = _REWARD_MODULE._tokenize_for_error_rate(reference)
    hyp = _REWARD_MODULE._tokenize_for_error_rate(hypothesis)
    # Each cell stores (distance, substitutions, deletions, insertions).
    dp = [[(0, 0, 0, 0) for _ in range(len(hyp) + 1)] for _ in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, len(hyp) + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            diag = dp[i - 1][j - 1]
            delete = dp[i - 1][j]
            insert = dp[i][j - 1]
            candidates = [
                (diag[0] + 1, diag[1] + 1, diag[2], diag[3]),
                (delete[0] + 1, delete[1], delete[2] + 1, delete[3]),
                (insert[0] + 1, insert[1], insert[2], insert[3] + 1),
            ]
            dp[i][j] = min(candidates, key=lambda value: value[0])
    distance, substitutions, deletions, insertions = dp[-1][-1]
    return {
        "reference_tokens": len(ref),
        "distance": distance,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
    }


class PinyinRewardClient:
    """Persistent out-of-process reward client for incompatible model environments."""

    def __init__(
        self,
        python: str,
        overlay: str,
        model_path: str,
        device_index: int,
        startup_timeout: float = 180.0,
    ):
        self._tmp = tempfile.TemporaryDirectory(prefix="tts_pinyin_reward_")
        self._socket = str(Path(self._tmp.name) / "reward.sock")
        worker = REPO_ROOT / "recipe" / "tts_rl" / "pinyin_reward_worker.py"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            item for item in [overlay, str(REPO_ROOT), env.get("PYTHONPATH", "")] if item
        )
        self._process = subprocess.Popen(
            [
                python,
                str(worker),
                "--socket",
                self._socket,
                "--model_path",
                model_path,
                "--device_index",
                str(device_index),
            ],
            env=env,
        )
        deadline = time.monotonic() + startup_timeout
        while not Path(self._socket).exists():
            if self._process.poll() is not None:
                raise RuntimeError(f"Pinyin reward worker exited with code {self._process.returncode}")
            if time.monotonic() >= deadline:
                self.close()
                raise TimeoutError("Timed out waiting for the pinyin reward worker")
            time.sleep(0.1)
        self._connection = Client(self._socket, family="AF_UNIX")
        atexit.register(self.close)

    def score(
        self,
        text: str,
        wavs: Sequence[np.ndarray],
        sample_rate: int,
        language: str | None = "Chinese",
    ) -> RewardResult:
        self._connection.send(
            {
                "command": "score",
                "text": text,
                "wavs": [np.asarray(wav, dtype=np.float32) for wav in wavs],
                "sample_rate": sample_rate,
                "language": language,
            }
        )
        response = self._connection.recv()
        if "error" in response:
            raise RuntimeError(f"Pinyin reward worker failed: {response['error']}")
        return RewardResult(scores=response["scores"], hypotheses=response["hypotheses"])

    def score_many(
        self,
        texts: Sequence[str],
        wavs: Sequence[np.ndarray],
        sample_rate: int,
        language: str | None = "Chinese",
    ) -> RewardResult:
        if len(texts) != len(wavs):
            raise ValueError("texts and wavs must have equal lengths")
        self._connection.send(
            {
                "command": "score_many",
                "texts": list(texts),
                "wavs": [np.asarray(wav, dtype=np.float32) for wav in wavs],
                "sample_rate": sample_rate,
                "language": language,
            }
        )
        response = self._connection.recv()
        if "error" in response:
            raise RuntimeError(f"Pinyin reward worker failed: {response['error']}")
        return RewardResult(scores=response["scores"], hypotheses=response["hypotheses"])

    def close(self) -> None:
        connection = getattr(self, "_connection", None)
        if connection is not None:
            try:
                connection.send({"command": "close"})
            except (BrokenPipeError, EOFError, OSError):
                pass
            connection.close()
            self._connection = None
        process = getattr(self, "_process", None)
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=10)
        tmp = getattr(self, "_tmp", None)
        if tmp is not None:
            tmp.cleanup()
            self._tmp = None


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "text" not in row or "ref_audio" not in row:
                raise ValueError(f"{path}:{line_number} must contain text and ref_audio")
            rows.append(row)
    if not rows:
        raise ValueError(f"No training samples found in {path}")
    return rows


def append_jsonl(path: str | Path, row: dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def group_advantages(rewards: Sequence[float], eps: float = 1e-4) -> torch.Tensor:
    values = torch.as_tensor(rewards, dtype=torch.float32)
    if values.numel() < 2:
        return torch.zeros_like(values)
    return (values - values.mean()) / values.std(unbiased=False).clamp_min(eps)


def clipped_grpo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float,
    ref_log_probs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Token/transition-level GRPO objective using exact sampling log probabilities."""
    if log_probs.shape != old_log_probs.shape or log_probs.shape != advantages.shape:
        raise ValueError(
            f"log_probs, old_log_probs and advantages must match: "
            f"{log_probs.shape}, {old_log_probs.shape}, {advantages.shape}"
        )
    log_ratio = (log_probs - old_log_probs.detach()).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    policy_loss = -torch.minimum(ratio * advantages, clipped_ratio * advantages).mean()

    kl = log_probs.new_zeros(())
    if ref_log_probs is not None and kl_coef > 0:
        # Schulman k3 estimator for KL(policy || reference).
        log_ref_over_policy = (ref_log_probs.detach() - log_probs).clamp(-20.0, 20.0)
        kl = (log_ref_over_policy.exp() - log_ref_over_policy - 1.0).mean()
    loss = policy_loss + kl_coef * kl
    clipped_fraction = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float().mean()
    return loss, {
        "policy_loss": float(policy_loss.detach()),
        "kl": float(kl.detach()),
        "ratio_mean": float(ratio.detach().mean()),
        "clip_fraction": float(clipped_fraction.detach()),
    }


def filtered_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    forbidden_ids: Iterable[int] = (),
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    result = logits.float() / temperature
    if forbidden_ids:
        result = result.clone()
        valid_ids = [index for index in forbidden_ids if 0 <= index < result.shape[-1]]
        if valid_ids:
            result[..., valid_ids] = -torch.inf
    if 0 < top_k < result.shape[-1]:
        threshold = torch.topk(result, top_k, dim=-1).values[..., -1, None]
        result = result.masked_fill(result < threshold, -torch.inf)
    return result


def categorical_action_log_probs(
    logits: torch.Tensor,
    actions: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    forbidden_ids: Iterable[int] = (),
) -> torch.Tensor:
    distribution_logits = filtered_logits(
        logits,
        temperature=temperature,
        top_k=top_k,
        forbidden_ids=forbidden_ids,
    )
    return distribution_logits.log_softmax(dim=-1).gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)


def _load_local_reward_module():
    module_path = REPO_ROOT / "recipe" / "qwen3_tts" / "wer_sim_reward.py"
    spec = importlib.util.spec_from_file_location("qwen3tts_local_tone3_reward", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import pinyin reward from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_REWARD_MODULE = None


def score_pinyin_wavs(
    text: str,
    wavs: Sequence[np.ndarray],
    sample_rate: int,
    language: str | None = "Chinese",
) -> RewardResult:
    global _REWARD_MODULE
    if _REWARD_MODULE is None:
        _REWARD_MODULE = _load_local_reward_module()
    hypotheses = _REWARD_MODULE._transcribe_many(list(wavs), sample_rate, language=language)
    scores = [float(_REWARD_MODULE._pinyin_score(text, hypothesis)) for hypothesis in hypotheses]
    return RewardResult(scores=scores, hypotheses=hypotheses)


def score_pinyin_pairs(
    texts: Sequence[str],
    wavs: Sequence[np.ndarray],
    sample_rate: int,
    language: str | None = "Chinese",
) -> RewardResult:
    global _REWARD_MODULE
    if len(texts) != len(wavs):
        raise ValueError("texts and wavs must have equal lengths")
    if _REWARD_MODULE is None:
        _REWARD_MODULE = _load_local_reward_module()
    hypotheses = _REWARD_MODULE._transcribe_many(list(wavs), sample_rate, language=language)
    scores = [
        float(_REWARD_MODULE._pinyin_score(text, hypothesis))
        for text, hypothesis in zip(texts, hypotheses)
    ]
    return RewardResult(scores=scores, hypotheses=hypotheses)


def gaussian_transition_log_prob(
    next_state: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor | float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean Gaussian log probability per batch item over the optimized region."""
    std_tensor = torch.as_tensor(std, device=mean.device, dtype=mean.dtype).clamp_min(1e-8)
    log_prob = -0.5 * ((next_state.detach() - mean) / std_tensor).square()
    log_prob = log_prob - torch.log(std_tensor) - 0.5 * math.log(2.0 * math.pi)
    if mask is None:
        return log_prob.flatten(1).mean(dim=1)
    expanded_mask = mask.to(dtype=log_prob.dtype, device=log_prob.device)
    while expanded_mask.ndim < log_prob.ndim:
        expanded_mask = expanded_mask.unsqueeze(-1)
    expanded_mask = expanded_mask.expand_as(log_prob)
    return (log_prob * expanded_mask).flatten(1).sum(dim=1) / expanded_mask.flatten(1).sum(dim=1).clamp_min(1.0)


def f5_sde_mean_std(
    state: torch.Tensor,
    velocity: torch.Tensor,
    time: torch.Tensor | float,
    step_size: torch.Tensor | float,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flow-GRPO SDE transition adapted to F5's t=0 -> 1 flow direction."""
    t = torch.as_tensor(time, device=state.device, dtype=state.dtype)
    h = torch.as_tensor(step_size, device=state.device, dtype=state.dtype)
    sigma = (1.0 - t).clamp_min(1e-5)
    one_minus_sigma = (1.0 - sigma).clamp_min(1e-5)
    diffusion = (sigma / one_minus_sigma).sqrt() * float(noise_level)
    while sigma.ndim < state.ndim:
        sigma = sigma.unsqueeze(-1)
        one_minus_sigma = one_minus_sigma.unsqueeze(-1)
        diffusion = diffusion.unsqueeze(-1)
        h = h.unsqueeze(-1)
    mean = state * (1.0 - diffusion.square() * h / (2.0 * sigma))
    mean = mean + velocity * (1.0 + diffusion.square() * one_minus_sigma / (2.0 * sigma)) * h
    std = diffusion * h.sqrt()
    return mean, std
