# Qwen3-TTS Recipe

This recipe is the only project-specific part of this verl fork.

## Files

- `dataset.py`: Qwen3-TTS SFT dataset and collate function.
- `sft_trainer.py`: FSDP SFT entry point.
- `grpo_trainer.py`: GRPO/PPO/GSPO-style Qwen3-TTS RL trainer.
- `ray_grpo_trainer.py`: Ray multi-GPU rollout/loss worker runner.
- `combined_reward.py`: WER + MFCC sim + SpeechJudge reward.
- `speechjudge_server.py`: local HTTP server for SpeechJudge-GRM.
- `export_custom_voice.py`: FSDP checkpoint export.
- `seedtts_eval.py`: SeedTTS-format Qwen3-TTS generation and manifest export.
- `seedtts_metrics.py`: official ASR WER/CER plus pinyin and ASR-floor diagnostics.
- `seedtts_sim.py`: official fine-tuned WavLM-large speaker similarity.
- `run_qwen3_tts_seedtts_eval_g8.sh`: shell wrapper for multi-GPU SeedTTS eval.
- `run_seedtts_benchmark.sh`: end-to-end generation and objective scoring.

## Environment

Use the repo-level setup script from a clean clone:

```bash
apt-get update
apt-get install -y ffmpeg

VENV_DIR=.venv \
PYTHON_BIN=3.11 \
TORCH_PROFILE=cu121-verified \
bash scripts/setup_qwen3tts_env.sh
source .venv/bin/activate
export QWEN3_TTS_REPO=third_party/Qwen3-TTS
export VERL_REPO="$(pwd)"
export MODEL_PATH=models/Qwen3-TTS-12Hz-1.7B-Base

python scripts/check_qwen3_tts_env.py
```

Set `DOWNLOAD_MODEL=1` when running the setup script if the Base checkpoint is
not already available locally.

Repo-local smoke data and environment checks:

```bash
bash scripts/run_qwen3tts_smoke.sh
```

Set `RUN_TRAINING=1` to also run 1-GPU SFT and GRPO smoke when model weights
and free GPU memory are available.

The setup script creates one shared `.venv` for Qwen3-TTS and verl. It pins the
verified `torch==2.3.1`/`torchaudio==2.3.1` stack by default and installs the
fully pinned runtime in `requirements-qwen3tts-verl.txt`, including
`librosa==0.11.0` and `numpy==1.26.4`. For a server with NVIDIA driver 593 and
CUDA 13 support, run with `TORCH_PROFILE=cu130`. For PyTorch nightly CUDA 13.2
wheels, run with `TORCH_PROFILE=cu132-nightly`. It also supports offline
Qwen3-TTS source installation from `models/sources/Qwen3-TTS-source.tar.gz`.
Use `TORCH_SPEC` and `TORCH_INDEX_URL` to override the Torch wheel selection.
Set `TORCH_PROFILE=skip` only when the selected `.venv` already has compatible
`torch` and `torchaudio`. It also patches the cloned Qwen3-TTS source so the
upstream 12 Hz SFT script and code-predictor fine-tune loss match this recipe's
loss implementation.

SpeechJudge is not part of this environment. Keep it separate and use the HTTP
server flow in `SPEECHJUDGE_SETUP.md`.

## SFT Data

Each JSONL row:

```json
{"audio":"./data/utt0001.wav","text":"...","ref_audio":"./data/ref.wav","audio_codes":[[...]]}
```

Generate `audio_codes` with Qwen3-TTS:

```bash
python "${QWEN3_TTS_REPO}/finetuning/prepare_data.py" \
  --tokenizer_model_path "${MODEL_PATH}/speech_tokenizer" \
  --input_jsonl train_raw.jsonl \
  --output_jsonl train_with_codes.jsonl
```

## SFT Train

```bash
cd "${VERL_REPO}"

MODEL_PATH="${MODEL_PATH}" \
QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
TRAIN_JSONL=data/smoke/train_with_codes.jsonl \
N_GPUS_PER_NODE=8 \
TRAIN_BATCH_SIZE=8 \
MICRO_BATCH_SIZE_PER_GPU=1 \
bash recipe/qwen3_tts/run_qwen3_tts_sft_fsdp.sh
```

## Export SFT Checkpoint

```bash
cd "${VERL_REPO}"

python -m recipe.qwen3_tts.export_custom_voice \
  --checkpoint_dir checkpoints/qwen3-tts-sft/qwen3_tts_12hz_base/global_step_100 \
  --base_model_dir "${MODEL_PATH}" \
  --output_dir exports/qwen3_tts_custom_voice \
  --speaker_name speaker_test \
  --train_jsonl data/smoke/train_with_codes.jsonl \
  --overwrite
```

Use `--ref_audio data/ref.wav` instead of `--train_jsonl` to choose the
reference audio explicitly. Reference audio must be 24 kHz.

## RL Data

Each JSONL row:

```json
{"text":"She said she would be here by noon.","ref_audio":"./data/ref.wav","language":"Auto","target_duration":4.0}
```

If `--icl_mode` is used, include `ref_text`.

## RL Train

Single-GPU smoke test without ASR:

```bash
cd "${VERL_REPO}"

MODEL_PATH="${MODEL_PATH}" \
QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
TRAIN_JSONL=data/smoke/train_grpo.jsonl \
OUTPUT_DIR=checkpoints/qwen3_tts_grpo_smoke \
USE_RAY=0 \
DEVICE=cuda:0 \
ROLLOUT_DEVICES=cuda:0 \
GROUP_SIZE=2 \
PROMPT_BATCH_SIZE=1 \
MAX_STEPS=1 \
REWARD_FN=recipe.qwen3_tts.wer_sim_reward:compute_score \
REWARD_ASR_BACKEND=none \
bash recipe/qwen3_tts/run_qwen3_tts_grpo.sh
```

8-rollout GRPO:

```bash
QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
TRAIN_JSONL=data/smoke/train_grpo.jsonl \
ROLLOUT_DEVICES=auto \
REWARD_ASR_BACKEND=none \
REWARD_FN=recipe.qwen3_tts.wer_sim_reward:compute_score \
MAX_STEPS=10 \
bash recipe/qwen3_tts/run_qwen3_tts_grpo_all_g8_eager.sh
```

PPO/GSPO wrappers:

```bash
bash recipe/qwen3_tts/run_qwen3_tts_ppo_all_g8_eager.sh
bash recipe/qwen3_tts/run_qwen3_tts_gspo_all_g8_eager.sh
```

The GSPO wrapper uses the paper's GSPO-token objective. It scores every
generated codec action (codec-0, codec EOS, and all 15 autoregressive
sub-talker codes), computes a length-normalized sequence importance ratio,
and supplies token-level policy gradients. Its defaults are four policy
minibatches, `CLIP_RATIO_LOW=0.0003`, `CLIP_RATIO_HIGH=0.0004`, and
`KL_COEF=0.0`. With the current sequence-level speech reward, GSPO-token and
sequence GSPO have equivalent gradients; the token form also accepts future
per-token advantages.

## SeedTTS Eval

Download all five evaluation splits, the official evaluation source, and the
official WavLM checkpoints:

```bash
BASE_PYTHON=/path/to/qwen3tts/python bash scripts/setup_seedtts_eval.sh
```

Run Mandarin generation and the official objective metrics:

```bash
MODEL_PATH="${MODEL_PATH}" \
QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
PYTHON=/path/to/qwen3tts/python \
EVAL_PYTHON=.seedtts-eval-venv/bin/python \
SUBSET=zh/meta.lst \
OUTPUT_DIR=results/seedtts_zh \
DEVICES=auto \
OVERWRITE=1 \
bash recipe/qwen3_tts/run_seedtts_benchmark.sh
```

Use `SUBSET=zh/hardcase.lst` for the 400 Mandarin hard cases. Set
`STAGE=generate` or `STAGE=score` to run only one phase, `MAX_SAMPLES=10` for a
smoke test, and `RUN_SIM=0` to skip the slower WavLM metric.

The generation script accepts official SeedTTS `meta.lst` rows
`filename|prompt_text|prompt_wav|target_text|ground_truth_wav` and JSONL rows
with `sample_id`, `ref_text`, `ref_audio`/`ref_audio_path`, and
`text`/`target_text`. It writes generated wavs to `OUTPUT_DIR/wav_res` and
produces `manifest.jsonl`, `summary.json`, `meta.lst`, `wav_res_ref_text`, and
`wav_res_ref_text.txt`. Full ICL voice cloning is the default; pass
`--x_vector_only_mode` only for an intentional x-vector ablation.

Objective results are written under `OUTPUT_DIR/metrics`. For Mandarin, the
ASR output includes official-style mean utterance CER, corpus CER, pinyin CER,
homophone substitutions, and Paraformer CER on the ground-truth recordings.
The latter measures the ASR floor instead of attributing every recognition
error to TTS.

## Rewards

The ready-to-run script defaults to:

```text
recipe.qwen3_tts.combined_reward:compute_score
```

Weights:

```text
REWARD_WER_WEIGHT=0.3
REWARD_PINYIN_WEIGHT=0.0
REWARD_SIM_WEIGHT=0.2
REWARD_JUDGE_WEIGHT=0.5
REWARD_DURATION_WEIGHT=0.0
```

Set `COMBINED_REWARD_LOG_COMPONENTS=1` to print reward component means.
For Mandarin training, `REWARD_PINYIN_WEIGHT` scores pronunciation using full
pinyin candidates, while still penalizing deletions and insertions. The
hardcase Qwen3-ASR launcher uses pinyin accuracy instead of character accuracy
by default (`REWARD_WER_WEIGHT=0.0`, `REWARD_PINYIN_WEIGHT=1.0`). Set both to
`1.0` for an equal character/pronunciation mixture.

SpeechJudge runs in a separate environment; see `SPEECHJUDGE_SETUP.md`.

### Tone3 structured and alignment reward

`recipe.qwen3_tts.tone_per_reward:compute_score` supports the training-safe
structured baseline below. It reuses one Qwen3-ASR transcript for Tone3 S/D/I
and the optional reset detector.

```bash
REWARD_FN=recipe.qwen3_tts.tone_per_reward:compute_score \
REWARD_ASR_BACKEND=qwen3_asr \
TONE_REWARD_MODE=structured \
TONE_DELETION_WEIGHT=1.5 \
TONE_INSERTION_WEIGHT=1.5 \
TONE_DURATION_WEIGHT=0.1 \
TONE_DURATION_TOLERANCE=0.2 \
TONE_REPEAT_WEIGHT=0.0 \
bash scripts/run_zh_hardcase_qwen3asr_grpo.sh --seed 1
```

Keep `TONE_REPEAT_WEIGHT=0.0` for the S/D/I baseline. After validating the
segmental reset detector on manually labelled repetition and ordinary
insertion samples, set a dev-selected positive weight to enable the repetition
term. Detector controls are `TONE_RESET_PENALTY` (default `1.25`),
`TONE_RESET_MIN_GAIN` (default `0.5`), `TONE_RESET_MIN_MATCHES` (default `2`),
and `TONE_MAX_RESETS` (default `2`). The reset gain is normalized by reference
length. These values must be selected on dev and frozen before test evaluation.

Do not compute repetition as backward motion in a standard Levenshtein/DTW
path. That path is monotonic by construction, making such a term identically
zero. `alignment_reward.py` therefore combines ordinary S/D/I with the
explicit paid backward-reset hypothesis from `segmental_alignment.py`.

#### Linear Tone3 and component advantages

Set `TONE_REWARD_MODE=linear` to use the clipped linear score
`max(0, 1 - (S + D + I) / N)`. The reward also returns S/D/I diagnostics.
`COMPONENT_ADVANTAGES=1` independently normalizes the three error components
within each rollout group so that one error type cannot hide the training
signal from another. A positive `COMPONENT_RESIDUAL_WEIGHT` keeps the scalar
group advantage as the anchor and adds a clipped component residual.

```bash
REWARD_FN=recipe.qwen3_tts.tone_per_reward:compute_score \
TONE_REWARD_MODE=linear \
COMPONENT_ADVANTAGES=1 \
COMPONENT_RESIDUAL_WEIGHT=0.25 \
COMPONENT_ADVANTAGE_CLIP=2.0 \
bash recipe/qwen3_tts/run_qwen3_tts_grpo.sh
```

The local and Ray trainers use the same component calculation. Set
`COMPONENT_SUBSTITUTION_WEIGHT`, `COMPONENT_DELETION_WEIGHT`, and
`COMPONENT_INSERTION_WEIGHT` to control their relative contribution.

#### Sequence-structure reward

`min_pr_structure` starts from minimum Tone3 precision/recall and adds
deterministic penalties for adjacent-repeat count errors and trailing EOS
alignment errors. Annotate a JSONL dataset once before training:

```bash
python scripts/annotate_sequence_structure.py \
  --input data/train.jsonl \
  --output data/train.structure.jsonl \
  --manifest data/train.structure.manifest.json

TONE_REWARD_MODE=min_pr_structure \
TONE_COUNT_WEIGHT=0.25 \
TONE_EOS_WEIGHT=0.25 \
bash recipe/qwen3_tts/run_qwen3_tts_grpo.sh
```

The annotation command records input and output SHA-256 hashes and refuses to
overwrite existing outputs.

### Temporal coverage GRPO

`temporal_coverage_reward.py` keeps the Structured sequence score, but adds
time-local credit assignment. Qwen3-ASR first transcribes each on-policy
waveform without target-text conditioning. Qwen3-ForcedAligner then aligns
that ASR hypothesis to the same waveform. Tone3 M/S/D/I events are mapped to
the generated 12 Hz codec frames; deletions are charged at the neighboring
frame boundary and completion or missing coverage is charged to codec-0 EOS.

The actor advantage for action `t` is
`A_t = A_group + temporal_weight * abs(A_group) * local_reward_t`. Therefore a
group tie still produces zero gradient. Codec-0 receives one value per frame
plus EOS, while each frame value is copied to its 15 sub-talker actions.

```bash
PYTHONPATH=/opt/data/private/jsj/envs/qwen3asr_overlay:. \
CUDA_VISIBLE_DEVICES=2 \
REWARD_ASR_BACKEND=qwen3_asr \
ASR_MODEL_PATH=/opt/data/private/jsj/Qwen3-ASR-1.7B \
ASR_FORCED_ALIGNER_PATH=/opt/data/private/jsj/Qwen3-ForcedAligner-0.6B \
ASR_FORCED_ALIGNER_DEVICE=cpu \
TONE_POSTERIOR_TIE_WEIGHT=0 \
python scripts/validate_temporal_coverage_real_audio.py

bash recipe/qwen3_tts/run_temporal_coverage_grpo.sh
```

The launcher derives the output and log names from temporal weight, learning
rate, group size, prompt batch size, step count, and seed. It initializes the
run independently from Linear Tone3 so its result remains comparable to
Structured GRPO. Override any hyperparameter through its uppercase environment
variable; use `OUTPUT_NAME` only when an explicit name is required.

### Reward ablation v2

The locked seed-1 queue compares branches initialized independently from the
same Linear Tone3 checkpoint:

```bash
tmux new-session -d -s reward_ablation_v2_seed1 \
  "cd /opt/data/private/jsj/qwen3tts_verl_v2 && \
   bash scripts/run_reward_ablation_v2_queue.sh"
```

The conditions are pure weighted S/D/I
`max(0, 1 - (S + 1.5 D + 1.5 I) / N)`, minimum Tone3 precision/recall, and
minimum Tone3 precision/recall minus `0.25` times the AEAM soft penalty. The
AEAM penalty passively captures post-softmax `L3H0`, `L3H1`, and `L3H13`
target-audio-to-target-text attention. Its backward jump, forward jump,
coverage, and endpoint hinge thresholds are frozen in
`configs/aeam_soft_reward_l3_top3_dev20260727.json`; they were fitted only on
successful calibration samples. The queue runs a two-step AEAM GPU smoke test
before the full branch.

The final ACI comparison regenerates both no-mask and top-3 median DP `rho=3`
outputs from the same manifest and per-sample seeds. This is a paired inference
ablation rather than a comparison against an unrelated stochastic generation.

## Notes

- `ATTN_IMPLEMENTATION=eager` is the default for the ready-to-run scripts
  because `sdpa` can fail during speech-tokenizer decode on this stack.
- `MAX_STEPS=10` is a smoke-test setting. Use `MAX_STEPS=-1` for a full epoch.
- These PPO/GSPO scripts are Qwen3-TTS-specific wrappers and do not use verl's
  generic LLM `main_ppo` path.
