#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

CURVE_SESSION="${CURVE_SESSION:-tone3_checkpoint_curve}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MIN_FREE_MIB="${MIN_FREE_MIB:-40000}"
MAX_UTIL_PERCENT="${MAX_UTIL_PERCENT:-20}"
STABLE_POLLS="${STABLE_POLLS:-3}"

TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${VERL_ROOT}/checkpoints/qwen3_tts_gspo_hardcase_qwen3asr_pinyin_tone3_from_base_4gpu_full}"
TRAIN_LOG="${TRAIN_LOG:-${VERL_ROOT}/logs/gspo_hardcase_qwen3asr_pinyin_tone3_from_base_full.log}"
GSPO_ZH_DIR="${GSPO_ZH_DIR:-${VERL_ROOT}/results/seedtts_gspo_pinyin_tone3_from_base_zh_meta}"
GSPO_EN_DIR="${GSPO_EN_DIR:-${VERL_ROOT}/results/seedtts_gspo_pinyin_tone3_from_base_en_meta}"
GSPO_HARD_DIR="${GSPO_HARD_DIR:-${VERL_ROOT}/results/seedtts_gspo_pinyin_tone3_from_base_zh_hardcase}"
WER_TABLE_MD="${WER_TABLE_MD:-${VERL_ROOT}/results/seedtts_base_vs_grpo_vs_gspo_pinyin_tone3.md}"
WER_TABLE_CSV="${WER_TABLE_CSV:-${VERL_ROOT}/results/seedtts_base_vs_grpo_vs_gspo_pinyin_tone3.csv}"
TONE_TABLE_MD="${TONE_TABLE_MD:-${VERL_ROOT}/results/seedtts_pinyin_tone3_grpo_vs_gspo.md}"
TONE_TABLE_CSV="${TONE_TABLE_CSV:-${VERL_ROOT}/results/seedtts_pinyin_tone3_grpo_vs_gspo.csv}"
EVAL_LOG_PREFIX="${EVAL_LOG_PREFIX:-seedtts_gspo_pinyin_tone3_from_base}"

mkdir -p logs results checkpoints

while tmux has-session -t "${CURVE_SESSION}" 2>/dev/null; do
  echo "$(date --iso-8601=seconds) waiting for checkpoint curve: ${CURVE_SESSION}"
  sleep "${POLL_SECONDS}"
done

gpus_ready() {
  nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits \
    | awk -F',' -v min_free="${MIN_FREE_MIB}" -v max_util="${MAX_UTIL_PERCENT}" '
        BEGIN { count=0; ready=1 }
        {
          free=$1+0; util=$2+0; count++
          if (free < min_free || util > max_util) ready=0
        }
        END { exit !(count == 4 && ready == 1) }
      '
}

stable=0
while [[ "${stable}" -lt "${STABLE_POLLS}" ]]; do
  if gpus_ready; then
    stable=$((stable + 1))
    echo "$(date --iso-8601=seconds) GPUs ready (${stable}/${STABLE_POLLS})"
  else
    stable=0
    echo "$(date --iso-8601=seconds) waiting for four GPUs with >=${MIN_FREE_MIB} MiB free and <=${MAX_UTIL_PERCENT}% utilization"
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits
  fi
  [[ "${stable}" -ge "${STABLE_POLLS}" ]] || sleep "${POLL_SECONDS}"
done

echo "$(date --iso-8601=seconds) starting four-GPU GSPO TONE3 training"
MODEL_PATH=/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base \
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR}" \
TRAIN_LOG="${TRAIN_LOG}" \
MAX_STEPS=-1 \
NUM_EPOCHS=1 \
ROLLOUT_DEVICES=0,1,2,3 \
RAY_NUM_WORKERS=4 \
RAY_NUM_CPUS_PER_WORKER=4 \
ASR_BATCH_SIZE=8 \
REWARD_ASR_BACKEND=qwen3_asr \
ASR_MODEL_PATH=/opt/data/private/jsj/Qwen3-ASR-1.7B \
REWARD_WER_WEIGHT=0.0 \
REWARD_PINYIN_WEIGHT=1.0 \
ALGORITHM=gspo \
POLICY_EPOCHS=1 \
POLICY_MINIBATCHES=4 \
SUB_TALKER_LOSS_COEF=0.3 \
CLIP_RATIO_LOW=0.0003 \
CLIP_RATIO_HIGH=0.0004 \
KL_COEF=0.0 \
LR=5e-8 \
PINYIN_ZH_DIR="${GSPO_ZH_DIR}" \
PINYIN_EN_DIR="${GSPO_EN_DIR}" \
PINYIN_HARD_DIR="${GSPO_HARD_DIR}" \
TABLE_MD="${WER_TABLE_MD}" \
TABLE_CSV="${WER_TABLE_CSV}" \
EVAL_LOG_PREFIX="${EVAL_LOG_PREFIX}" \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
HF_DATASETS_OFFLINE=1 \
bash scripts/run_pinyin_grpo_then_seedtts_official.sh

python scripts/evaluate_seedtts_pinyin_tone_er.py \
  --result Base zh/meta results/seedtts_base_zh_meta/official_wer.txt \
  --result Base zh/hard results/seedtts_base_zh_hardcase/official_wer.txt \
  --result GRPO-TONE3 zh/meta results/seedtts_pinyin_tone3_from_base_zh_meta/official_wer.txt \
  --result GRPO-TONE3 zh/hard results/seedtts_pinyin_tone3_from_base_zh_hardcase/official_wer.txt \
  --result GSPO-TONE3 zh/meta "${GSPO_ZH_DIR}/official_wer.txt" \
  --result GSPO-TONE3 zh/hard "${GSPO_HARD_DIR}/official_wer.txt" \
  --output-md "${TONE_TABLE_MD}" \
  --output-csv "${TONE_TABLE_CSV}"

echo "$(date --iso-8601=seconds) GSPO training and evaluation complete"
cat "${TONE_TABLE_MD}"
