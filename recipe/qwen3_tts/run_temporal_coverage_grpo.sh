#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${VERL_ROOT}"

MODEL_PATH="${MODEL_PATH:-${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_pinyin_tone3_from_base_4gpu_full/global_step_1000}"
TRAIN_JSONL="${TRAIN_JSONL:-${VERL_ROOT}/data/alignment_train_hard4000_curated2000_seed20260729.jsonl}"
TEMPORAL_REWARD_WEIGHT="${TEMPORAL_REWARD_WEIGHT:-0.25}"
LR="${LR:-1e-7}"
GROUP_SIZE="${GROUP_SIZE:-8}"
PROMPT_BATCH_SIZE="${PROMPT_BATCH_SIZE:-4}"
MAX_STEPS="${MAX_STEPS:-1500}"
SEED="${SEED:-1}"
EXPERIMENT_TAG="${EXPERIMENT_TAG:-pbc2000_from_linear_tone3}"

tag_value() {
  local value="$1"
  value="${value//-/m}"
  value="${value//./p}"
  echo "${value}"
}

OUTPUT_NAME="${OUTPUT_NAME:-temporal_coverage_tw$(tag_value "${TEMPORAL_REWARD_WEIGHT}")_lr$(tag_value "${LR}")_g${GROUP_SIZE}_pb${PROMPT_BATCH_SIZE}_s${MAX_STEPS}_seed${SEED}_${EXPERIMENT_TAG}}"
OUTPUT_DIR="${OUTPUT_DIR:-${VERL_ROOT}/checkpoints/qwen3_tts_grpo_${OUTPUT_NAME}}"
LOG="${LOG:-${VERL_ROOT}/logs/grpo_${OUTPUT_NAME}.log}"

if [[ -e "${OUTPUT_DIR}" ]]; then
  echo "Refusing to overwrite existing output: ${OUTPUT_DIR}" >&2
  exit 1
fi

export MODEL_PATH TRAIN_JSONL OUTPUT_DIR LOG LR GROUP_SIZE PROMPT_BATCH_SIZE MAX_STEPS
export ALGORITHM=grpo
export REWARD_FN=recipe.qwen3_tts.temporal_coverage_reward:compute_score
export REWARD_ASR_BACKEND=qwen3_asr
export ASR_MODEL_PATH="${ASR_MODEL_PATH:-/opt/data/private/jsj/Qwen3-ASR-1.7B}"
export ASR_LANGUAGE="${ASR_LANGUAGE:-Chinese}"
export ASR_BATCH_SIZE="${ASR_BATCH_SIZE:-8}"
export ASR_ATTN_IMPLEMENTATION="${ASR_ATTN_IMPLEMENTATION:-eager}"
export ASR_MAX_NEW_TOKENS="${ASR_MAX_NEW_TOKENS:-512}"
export ASR_FORCED_ALIGNER_PATH="${ASR_FORCED_ALIGNER_PATH:-/opt/data/private/jsj/Qwen3-ForcedAligner-0.6B}"
export ASR_FORCED_ALIGNER_DEVICE="${ASR_FORCED_ALIGNER_DEVICE:-cpu}"
export ASR_FORCED_ALIGNER_DTYPE="${ASR_FORCED_ALIGNER_DTYPE:-fp32}"
export ASR_FORCED_ALIGNER_ATTN_IMPLEMENTATION="${ASR_FORCED_ALIGNER_ATTN_IMPLEMENTATION:-eager}"
export TEMPORAL_TOKEN_REWARDS=1
export TEMPORAL_REWARD_WEIGHT
export TONE_DELETION_WEIGHT="${TONE_DELETION_WEIGHT:-1.5}"
export TONE_INSERTION_WEIGHT="${TONE_INSERTION_WEIGHT:-1.5}"
export TONE_DURATION_WEIGHT="${TONE_DURATION_WEIGHT:-0.1}"
export TONE_DURATION_TOLERANCE="${TONE_DURATION_TOLERANCE:-0.2}"
export TONE_POSTERIOR_TIE_WEIGHT="${TONE_POSTERIOR_TIE_WEIGHT:-0.25}"
export SAVE_FREQ="${SAVE_FREQ:-200}"
export POLICY_EPOCHS="${POLICY_EPOCHS:-1}"
export POLICY_MINIBATCHES="${POLICY_MINIBATCHES:-1}"
export CLIP_RATIO="${CLIP_RATIO:-0.2}"
export CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-0.2}"
export CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-0.2}"
export KL_COEF="${KL_COEF:-0.01}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
export TEMPERATURE="${TEMPERATURE:-0.9}"
export TOP_K="${TOP_K:-50}"
export TOP_P="${TOP_P:-1.0}"
export ROLLOUT_DEVICES="${ROLLOUT_DEVICES:-0,1,2,3}"
export RAY_NUM_WORKERS="${RAY_NUM_WORKERS:-4}"

echo "OUTPUT_NAME=${OUTPUT_NAME}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "LOG=${LOG}"
echo "MODEL_PATH=${MODEL_PATH}"
echo "TRAIN_JSONL=${TRAIN_JSONL}"

exec bash scripts/run_zh_hardcase_qwen3asr_grpo.sh --seed "${SEED}" "$@"
