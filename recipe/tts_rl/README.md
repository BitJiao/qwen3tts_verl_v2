# Cross-model TONE3 pinyin GRPO

This directory applies one ASR-based TONE3 pinyin reward to three TTS model
families. The comparison is a within-model delta (base versus trained), not an
absolute score comparison between architectures.

## Implemented policies

- CosyVoice2 and CosyVoice3 optimize their discrete speech-token LLM with
  token-level clipped GRPO. Flow and HiFT stay frozen. Sampling uses exact
  top-k categorical probabilities instead of repetition-aware rejection
  sampling, whose action probability cannot be reconstructed exactly.
- F5-TTS uses Flow-GRPO-Fast. Its deterministic ODE is converted to the
corresponding SDE only inside a short random window. Gaussian
  transition log probabilities provide the PPO ratio; all other steps retain
  the original Euler flow. The loss is masked to generated frames.
- Qwen3-ASR runs in a persistent process because its Transformers requirement
  differs from the CosyVoice/F5 runtime. All backends reuse
  `recipe/qwen3_tts/wer_sim_reward.py`: `Style.TONE3`, neutral tone 5,
  insertions/deletions penalized, and same-pinyin/same-tone substitutions
  treated as matches.

## Training

Run one architecture per GPU:

```bash
PHYSICAL_GPU=3 STEPS=1000 GROUP_SIZE=4 \
  bash recipe/tts_rl/run_pinyin_grpo.sh cosyvoice2

PHYSICAL_GPU=3 STEPS=1000 GROUP_SIZE=4 \
  bash recipe/tts_rl/run_pinyin_grpo.sh cosyvoice3

PHYSICAL_GPU=3 STEPS=1000 GROUP_SIZE=4 \
  bash recipe/tts_rl/run_pinyin_grpo.sh f5tts
```

Each checkpoint includes the base model path and the exact command. CosyVoice
saves `llm.pt`; F5 saves an inference-compatible `model.safetensors`.

## Evaluation

`tools/generate_external_tts_comparison.py --checkpoint ...` loads either a
trained CosyVoice `llm.pt` or a trained F5 safetensors checkpoint. Evaluate a
fixed held-out set with identical prompts, seeds, sampling parameters, ASR,
and TONE3 scorer. Report base-to-trained pinyin error-rate change separately
for every model, plus raw character insertion/deletion/substitution rates and
speaker/prosody metrics to detect reward hacking.

`run_cross_model_pilot_after_qwen.sh` waits for the currently active Qwen run,
trains 200-step pilots on three separate GPUs, then evaluates base and trained
checkpoints on the first 20 Seed-TTS hard cases. Its summaries include TONE3
score and raw character substitution/deletion/insertion rates.

The default fast-flow parameters follow the official conservative regime:
no CFG, noise level 0.8, a three-step window in the first half of the flow,
and PPO clip `1e-5`. The first singular endpoint is excluded for F5's linear
time grid.

Before a long F5 run, retain the two invariant checks in
`tests/test_tts_rl_common.py`: noise level zero must exactly equal the original
Euler ODE, and recomputing an on-policy transition must produce ratio 1.
