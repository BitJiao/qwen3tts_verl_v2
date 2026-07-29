#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-/tmp/f5tts-env/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${ROOT_DIR}/.seedtts-eval-venv/bin/python}"
META="${ROOT_DIR}/data/seed-tts-eval/en/meta.lst"
OUTPUT_ROOT="${ROOT_DIR}/results/cross_model_pinyin_grpo_full_seedtts_en_eval"
LOG_DIR="${ROOT_DIR}/logs/cross_model_pinyin_full_seedtts_en_eval"
CHECKPOINT_ROOT="${ROOT_DIR}/checkpoints/cross_model_pinyin_grpo_pilot"
EXTERNAL_PYTHONPATH="/opt/data/private/jsj/F5-TTS/src:/opt/data/private/jsj/CosyVoice:/opt/data/private/jsj/CosyVoice/third_party/Matcha-TTS:${PYTHONPATH:-}"
mkdir -p "${OUTPUT_ROOT}" "${LOG_DIR}"
cd "${ROOT_DIR}"

run_pair() {
  local model="$1"
  local gpu="$2"
  local checkpoint="$3"
  local extension="$4"
  CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH="${EXTERNAL_PYTHONPATH}" "${PYTHON}" \
    recipe/tts_rl/external_seedtts_eval.py \
    --model "${model}" --input "${META}" --max_samples 1088 --generate_only \
    --device cuda:0 --output_dir "${OUTPUT_ROOT}/${model}/base"
  CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH="${EXTERNAL_PYTHONPATH}" "${PYTHON}" \
    recipe/tts_rl/external_seedtts_eval.py \
    --model "${model}" --input "${META}" --max_samples 1088 --generate_only \
    --device cuda:0 --checkpoint "${checkpoint}" \
    --output_dir "${OUTPUT_ROOT}/${model}/pinyin_grpo"
  printf '%s generated %s (%s)\n' "$(date --iso-8601=seconds)" "${model}" "${extension}"
}

run_pair cosyvoice2 0 "${CHECKPOINT_ROOT}/cosyvoice2/step_200/llm.pt" llm \
  >"${LOG_DIR}/cosyvoice2.log" 2>&1 &
p0=$!
run_pair cosyvoice3 1 "${CHECKPOINT_ROOT}/cosyvoice3/step_200/llm.pt" llm \
  >"${LOG_DIR}/cosyvoice3.log" 2>&1 &
p1=$!
run_pair f5tts 2 "${CHECKPOINT_ROOT}/f5tts/step_200/model.safetensors" safetensors \
  >"${LOG_DIR}/f5tts.log" 2>&1 &
p2=$!

status=0
wait "${p0}" || status=1
wait "${p1}" || status=1
wait "${p2}" || status=1
if [[ "${status}" -ne 0 ]]; then
  exit "${status}"
fi

CUDA_VISIBLE_DEVICES=0 BACKEND=whisper LANGUAGE=en \
  META="${META}" RESULT_ROOT="${OUTPUT_ROOT}" METRIC_NAME=whisper_large_v3 \
  EVAL_PYTHON="${EVAL_PYTHON}" DEVICE=cuda:0 \
  bash recipe/tts_rl/run_official_seedtts_metrics.sh \
  >"${LOG_DIR}/whisper_large_v3.log" 2>&1
