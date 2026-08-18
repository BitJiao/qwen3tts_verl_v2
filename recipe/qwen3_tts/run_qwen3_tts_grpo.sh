#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${VERL_ROOT}/scripts/qwen3tts_common.sh"

QWEN3_TTS_REPO=${QWEN3_TTS_REPO:-${VERL_ROOT}/third_party/Qwen3-TTS}
MODEL_PATH=${MODEL_PATH:-${VERL_ROOT}/models/Qwen3-TTS-12Hz-1.7B-Base}
TRAIN_JSONL=${TRAIN_JSONL:-${QWEN3_TTS_REPO}/data/minds14_qwen3tts/zh-CN_grpo.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-checkpoints/qwen3_tts_grpo}
REWARD_FN=${REWARD_FN:-recipe.qwen3_tts.combined_reward:compute_score}
VENV_DIR=${VENV_DIR:-${VERL_ROOT}/.venv}
QWEN3_TTS_REPO="$(qwen3tts_abs_path "${QWEN3_TTS_REPO}" "${VERL_ROOT}")"
MODEL_PATH="$(qwen3tts_abs_path "${MODEL_PATH}" "${VERL_ROOT}")"
TRAIN_JSONL="$(qwen3tts_abs_path "${TRAIN_JSONL}" "${VERL_ROOT}")"
OUTPUT_DIR="$(qwen3tts_abs_path "${OUTPUT_DIR}" "${VERL_ROOT}")"
VENV_DIR="$(qwen3tts_abs_path "${VENV_DIR}" "${VERL_ROOT}")"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "${VENV_DIR}/bin/python" ]]; then
    PYTHON="${VENV_DIR}/bin/python"
  else
    PYTHON=python
  fi
fi
ALGORITHM=${ALGORITHM:-grpo}
DEVICE=${DEVICE:-cuda:0}
ROLLOUT_DEVICES=${ROLLOUT_DEVICES:-}
DTYPE=${DTYPE:-bf16}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}
GROUP_SIZE=${GROUP_SIZE:-4}
PROMPT_BATCH_SIZE=${PROMPT_BATCH_SIZE:-1}
NUM_EPOCHS=${NUM_EPOCHS:-1}
MAX_STEPS=${MAX_STEPS:--1}
LR=${LR:-1e-6}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
MAX_GRAD_NORM=${MAX_GRAD_NORM:-1.0}
SUB_TALKER_LOSS_COEF=${SUB_TALKER_LOSS_COEF:-0.3}
SAVE_FREQ=${SAVE_FREQ:-20}
POLICY_EPOCHS=${POLICY_EPOCHS:-1}
POLICY_MINIBATCHES=${POLICY_MINIBATCHES:-1}
CLIP_RATIO=${CLIP_RATIO:-0.2}
CLIP_RATIO_LOW=${CLIP_RATIO_LOW:-}
CLIP_RATIO_HIGH=${CLIP_RATIO_HIGH:-}
KL_COEF=${KL_COEF:-0.01}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-2048}
TEMPERATURE=${TEMPERATURE:-0.9}
TOP_K=${TOP_K:-50}
TOP_P=${TOP_P:-1.0}
USE_RAY=${USE_RAY:-1}
RAY_NUM_WORKERS=${RAY_NUM_WORKERS:-}
RAY_ADDRESS=${RAY_ADDRESS:-}
RAY_MASTER_ADDR=${RAY_MASTER_ADDR:-}
RAY_MASTER_PORT=${RAY_MASTER_PORT:-0}
RAY_NUM_CPUS_PER_WORKER=${RAY_NUM_CPUS_PER_WORKER:-4}
RAY_PG_TIMEOUT_S=${RAY_PG_TIMEOUT_S:-1800}
RAY_REWARD_ON_WORKER=${RAY_REWARD_ON_WORKER:-0}
TEMPORAL_TOKEN_REWARDS=${TEMPORAL_TOKEN_REWARDS:-0}
TEMPORAL_REWARD_WEIGHT=${TEMPORAL_REWARD_WEIGHT:-0.25}
COMPONENT_ADVANTAGES=${COMPONENT_ADVANTAGES:-0}
COMPONENT_SUBSTITUTION_WEIGHT=${COMPONENT_SUBSTITUTION_WEIGHT:-1.0}
COMPONENT_DELETION_WEIGHT=${COMPONENT_DELETION_WEIGHT:-1.0}
COMPONENT_INSERTION_WEIGHT=${COMPONENT_INSERTION_WEIGHT:-1.0}
COMPONENT_RESIDUAL_WEIGHT=${COMPONENT_RESIDUAL_WEIGHT:-0.0}
COMPONENT_ADVANTAGE_CLIP=${COMPONENT_ADVANTAGE_CLIP:-2.0}
REWARD_ASR_BACKEND=${REWARD_ASR_BACKEND:-transformers}
ASR_MODEL_PATH=${ASR_MODEL_PATH:-${VERL_ROOT}/models/openai-whisper-small}
ASR_MODEL_PATH="$(qwen3tts_abs_path "${ASR_MODEL_PATH}" "${VERL_ROOT}")"
ASR_DEVICE_INDEX=${ASR_DEVICE_INDEX:-0}
ASR_BATCH_SIZE=${ASR_BATCH_SIZE:-8}
REWARD_WER_WEIGHT=${REWARD_WER_WEIGHT:-0.3}
REWARD_PINYIN_WEIGHT=${REWARD_PINYIN_WEIGHT:-0.0}
REWARD_SIM_WEIGHT=${REWARD_SIM_WEIGHT:-0.2}
REWARD_JUDGE_WEIGHT=${REWARD_JUDGE_WEIGHT:-0.5}
REWARD_DURATION_WEIGHT=${REWARD_DURATION_WEIGHT:-0.0}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
cd "${VERL_ROOT}"
export PYTHONPATH="${VERL_ROOT}:${QWEN3_TTS_REPO}:${PYTHONPATH:-}"
export REWARD_ASR_BACKEND
export ASR_MODEL_PATH
export ASR_DEVICE_INDEX
export ASR_BATCH_SIZE
export REWARD_WER_WEIGHT
export REWARD_PINYIN_WEIGHT
export REWARD_SIM_WEIGHT
export REWARD_JUDGE_WEIGHT
export REWARD_DURATION_WEIGHT

RAY_ENABLED=1
case "${USE_RAY}" in
  0|false|False|FALSE|no|No|NO)
    RAY_ENABLED=0
    ;;
esac

if [[ "${RAY_ENABLED}" == "1" && -n "${ROLLOUT_DEVICES}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  RAY_VISIBLE_DEVICES=""
  IFS=',' read -r -a RAY_DEVICE_ITEMS <<< "${ROLLOUT_DEVICES}"
  for item in "${RAY_DEVICE_ITEMS[@]}"; do
    item="${item//[[:space:]]/}"
    if [[ "${item}" =~ ^cuda:([0-9]+)$ ]]; then
      gpu_idx="${BASH_REMATCH[1]}"
    elif [[ "${item}" =~ ^[0-9]+$ ]]; then
      gpu_idx="${item}"
    else
      RAY_VISIBLE_DEVICES=""
      break
    fi

    if [[ -z "${RAY_VISIBLE_DEVICES}" ]]; then
      RAY_VISIBLE_DEVICES="${gpu_idx}"
    else
      RAY_VISIBLE_DEVICES="${RAY_VISIBLE_DEVICES},${gpu_idx}"
    fi
  done

  if [[ -n "${RAY_VISIBLE_DEVICES}" ]]; then
    export CUDA_VISIBLE_DEVICES="${RAY_VISIBLE_DEVICES}"
  fi
fi

ARGS=(
  --model_path "${MODEL_PATH}"
  --train_jsonl "${TRAIN_JSONL}"
  --output_dir "${OUTPUT_DIR}"
  --device "${DEVICE}"
  --algorithm "${ALGORITHM}"
  --dtype "${DTYPE}"
  --attn_implementation "${ATTN_IMPLEMENTATION}"
  --group_size "${GROUP_SIZE}"
  --prompt_batch_size "${PROMPT_BATCH_SIZE}"
  --num_epochs "${NUM_EPOCHS}"
  --max_steps "${MAX_STEPS}"
  --lr "${LR}"
  --weight_decay "${WEIGHT_DECAY}"
  --max_grad_norm "${MAX_GRAD_NORM}"
  --sub_talker_loss_coef "${SUB_TALKER_LOSS_COEF}"
  --component_substitution_weight "${COMPONENT_SUBSTITUTION_WEIGHT}"
  --component_deletion_weight "${COMPONENT_DELETION_WEIGHT}"
  --component_insertion_weight "${COMPONENT_INSERTION_WEIGHT}"
  --component_residual_weight "${COMPONENT_RESIDUAL_WEIGHT}"
  --component_advantage_clip "${COMPONENT_ADVANTAGE_CLIP}"
  --temporal_reward_weight "${TEMPORAL_REWARD_WEIGHT}"
  --save_freq "${SAVE_FREQ}"
  --policy_epochs "${POLICY_EPOCHS}"
  --policy_minibatches "${POLICY_MINIBATCHES}"
  --clip_ratio "${CLIP_RATIO}"
  --kl_coef "${KL_COEF}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
  --temperature "${TEMPERATURE}"
  --top_k "${TOP_K}"
  --top_p "${TOP_P}"
)

if [[ -n "${CLIP_RATIO_LOW}" ]]; then
  ARGS+=(--clip_ratio_low "${CLIP_RATIO_LOW}")
fi

if [[ -n "${CLIP_RATIO_HIGH}" ]]; then
  ARGS+=(--clip_ratio_high "${CLIP_RATIO_HIGH}")
fi

if [[ -n "${ROLLOUT_DEVICES}" ]]; then
  ARGS+=(--rollout_devices "${ROLLOUT_DEVICES}")
fi

if [[ "${RAY_ENABLED}" == "1" ]]; then
  ARGS+=(--use_ray)
fi

if [[ -n "${RAY_NUM_WORKERS}" ]]; then
  ARGS+=(--ray_num_workers "${RAY_NUM_WORKERS}")
fi

if [[ -n "${RAY_ADDRESS}" ]]; then
  ARGS+=(--ray_address "${RAY_ADDRESS}")
fi

if [[ -n "${RAY_MASTER_ADDR}" ]]; then
  ARGS+=(--ray_master_addr "${RAY_MASTER_ADDR}")
fi

ARGS+=(--ray_master_port "${RAY_MASTER_PORT}")
ARGS+=(--ray_num_cpus_per_worker "${RAY_NUM_CPUS_PER_WORKER}")
ARGS+=(--ray_pg_timeout_s "${RAY_PG_TIMEOUT_S}")

case "${RAY_REWARD_ON_WORKER}" in
  1|true|True|TRUE|yes|Yes|YES)
    ARGS+=(--ray_reward_on_worker)
    ;;
esac

case "${TEMPORAL_TOKEN_REWARDS}" in
  1|true|True|TRUE|yes|Yes|YES)
    ARGS+=(--temporal_token_rewards)
    ;;
esac

case "${COMPONENT_ADVANTAGES}" in
  1|true|True|TRUE|yes|Yes|YES)
    ARGS+=(--component_advantages)
    ;;
esac

if [[ -n "${REWARD_FN}" ]]; then
  ARGS+=(--reward_fn "${REWARD_FN}")
fi

"${PYTHON}" -m recipe.qwen3_tts.grpo_trainer "${ARGS[@]}" "$@"
