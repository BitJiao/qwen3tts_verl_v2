#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-/tmp/f5tts-env/bin/python}"
INPUT="${INPUT:-${ROOT_DIR}/data/seed-tts-eval/zh/hardcase.lst}"
MAX_SAMPLES="${MAX_SAMPLES:-400}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/results/cross_model_pinyin_grpo_full_zhhard_eval}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs/cross_model_pinyin_full_zhhard_eval}"
CHECKPOINT_ROOT="${ROOT_DIR}/checkpoints/cross_model_pinyin_grpo_pilot"
EXTERNAL_PYTHONPATH="/opt/data/private/jsj/F5-TTS/src:/opt/data/private/jsj/CosyVoice:/opt/data/private/jsj/CosyVoice/third_party/Matcha-TTS:${PYTHONPATH:-}"
mkdir -p "${OUTPUT_ROOT}" "${LOG_DIR}"

run_pair() {
  local model="$1"
  local gpu="$2"
  local checkpoint="$3"
  CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH="${EXTERNAL_PYTHONPATH}" "${PYTHON}" \
    recipe/tts_rl/external_seedtts_eval.py \
    --model "${model}" --input "${INPUT}" --max_samples "${MAX_SAMPLES}" \
    --device cuda:0 --asr_device_index 0 --output_dir "${OUTPUT_ROOT}/${model}/base"
  CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH="${EXTERNAL_PYTHONPATH}" "${PYTHON}" \
    recipe/tts_rl/external_seedtts_eval.py \
    --model "${model}" --input "${INPUT}" --max_samples "${MAX_SAMPLES}" \
    --device cuda:0 --asr_device_index 0 --checkpoint "${checkpoint}" \
    --output_dir "${OUTPUT_ROOT}/${model}/pinyin_grpo"
}

printf '%s starting %s-sample evaluation from %s\n' "$(date --iso-8601=seconds)" "${MAX_SAMPLES}" "${INPUT}"
run_pair cosyvoice2 0 "${CHECKPOINT_ROOT}/cosyvoice2/step_200/llm.pt" \
  >"${LOG_DIR}/cosyvoice2.log" 2>&1 &
cosy2_pid=$!
run_pair cosyvoice3 1 "${CHECKPOINT_ROOT}/cosyvoice3/step_200/llm.pt" \
  >"${LOG_DIR}/cosyvoice3.log" 2>&1 &
cosy3_pid=$!
run_pair f5tts 2 "${CHECKPOINT_ROOT}/f5tts/step_200/model.safetensors" \
  >"${LOG_DIR}/f5tts.log" 2>&1 &
f5_pid=$!

status=0
wait "${cosy2_pid}" || status=1
wait "${cosy3_pid}" || status=1
wait "${f5_pid}" || status=1
printf '%s full zh hardcase evaluation finished with status %s\n' "$(date --iso-8601=seconds)" "${status}"
exit "${status}"
