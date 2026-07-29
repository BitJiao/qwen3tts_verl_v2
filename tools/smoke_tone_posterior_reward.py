#!/usr/bin/env python3
"""Run all Tone3 reward modes with real Qwen3-ASR before long ablations."""

from __future__ import annotations

import json
import os
from pathlib import Path

import soundfile as sf

from recipe.qwen3_tts import tone_per_reward


def main() -> None:
    print(f"tone reward module={tone_per_reward.__file__}", flush=True)
    data_path = Path(os.environ.get("TRAIN_JSONL", "/opt/data/private/jsj/zh_hardcase_augmented_x10.grpo.jsonl"))
    with data_path.open(encoding="utf-8") as handle:
        sample = json.loads(next(handle))

    wav, sample_rate = sf.read(sample["ref_audio"], dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    smoke_sample = dict(sample)
    smoke_sample["text"] = sample["source_text"]
    for mode in ("exp", "posterior", "structured"):
        os.environ["TONE_REWARD_MODE"] = mode
        score = tone_per_reward.compute_scores(smoke_sample, [wav], sample_rate, [None])[0]
        if not (-1.0 < score <= 1.5):
            raise RuntimeError(f"unexpected {mode} tone reward: {score}")
        print(f"tone {mode} smoke reward={score:.6f}", flush=True)


if __name__ == "__main__":
    main()
