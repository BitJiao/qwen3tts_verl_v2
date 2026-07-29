#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

export QWEN3_TTS_REPO="${QWEN3_TTS_REPO:-/opt/data/private/jsj/Qwen3-TTS-main}"
export MODEL_PATH="${MODEL_PATH:-/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base}"
export TRAIN_JSONL="${TRAIN_JSONL:-/opt/data/private/jsj/zh_hardcase_augmented_x10.grpo.jsonl}"
export QWEN3_ASR_OVERLAY="${QWEN3_ASR_OVERLAY:-/opt/data/private/jsj/envs/qwen3asr_overlay}"
export PYTHONPATH="${QWEN3_ASR_OVERLAY}:${PYTHONPATH:-}"
export PYTHON="${PYTHON:-/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python}"

TRAIN_DEVICE_INDEX="${TRAIN_DEVICE_INDEX:-0}"
export DEVICE="${DEVICE:-cuda:${TRAIN_DEVICE_INDEX}}"
export ROLLOUT_DEVICES="${ROLLOUT_DEVICES:-0,1,2,3}"
export USE_RAY="${USE_RAY:-1}"
export RAY_NUM_WORKERS="${RAY_NUM_WORKERS:-4}"
export RAY_REWARD_ON_WORKER="${RAY_REWARD_ON_WORKER:-1}"

export OUTPUT_DIR="${OUTPUT_DIR:-${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_full}"
export LOG="${LOG:-${VERL_ROOT}/logs/grpo_hardcase_qwen3asr_full.log}"
export ALGORITHM="${ALGORITHM:-grpo}"
export GROUP_SIZE="${GROUP_SIZE:-8}"
export PROMPT_BATCH_SIZE="${PROMPT_BATCH_SIZE:-4}"
export NUM_EPOCHS="${NUM_EPOCHS:-1}"
export MAX_STEPS="${MAX_STEPS:--1}"
export SAVE_FREQ="${SAVE_FREQ:-200}"
if [[ "${ALGORITHM}" == "gspo" ]]; then
  export LR="${LR:-5e-8}"
  export POLICY_EPOCHS="${POLICY_EPOCHS:-1}"
  export POLICY_MINIBATCHES="${POLICY_MINIBATCHES:-4}"
  export CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-0.0003}"
  export CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-0.0004}"
  export KL_COEF="${KL_COEF:-0.0}"
else
  export LR="${LR:-1e-7}"
fi
export ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"

export REWARD_FN="${REWARD_FN:-recipe.qwen3_tts.combined_reward:compute_score}"
export REWARD_ASR_BACKEND="${REWARD_ASR_BACKEND:-qwen3_asr}"
export ASR_MODEL_PATH="${ASR_MODEL_PATH:-/opt/data/private/jsj/Qwen3-ASR-1.7B}"
export ASR_LANGUAGE="${ASR_LANGUAGE:-Chinese}"
export ASR_DEVICE_INDEX="${ASR_DEVICE_INDEX:-0}"
export ASR_BATCH_SIZE="${ASR_BATCH_SIZE:-8}"
export ASR_ATTN_IMPLEMENTATION="${ASR_ATTN_IMPLEMENTATION:-eager}"
export ASR_MAX_NEW_TOKENS="${ASR_MAX_NEW_TOKENS:-512}"
export REWARD_WER_WEIGHT="${REWARD_WER_WEIGHT:-0.0}"
export REWARD_PINYIN_WEIGHT="${REWARD_PINYIN_WEIGHT:-1.0}"
export REWARD_SIM_WEIGHT="${REWARD_SIM_WEIGHT:-0.0}"
export REWARD_JUDGE_WEIGHT="${REWARD_JUDGE_WEIGHT:-0.0}"
export REWARD_DURATION_WEIGHT="${REWARD_DURATION_WEIGHT:-0.0}"
export REWARD_MAX_DURATION="${REWARD_MAX_DURATION:-120}"
export COMBINED_REWARD_LOG_COMPONENTS="${COMBINED_REWARD_LOG_COMPONENTS:-1}"

exec bash recipe/qwen3_tts/run_qwen3_tts_grpo_all_g8_eager.sh --shuffle "$@"
