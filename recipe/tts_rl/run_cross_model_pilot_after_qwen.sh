#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/cross_model_pinyin_pilot"
OUTPUT_ROOT="${ROOT_DIR}/checkpoints/cross_model_pinyin_grpo_pilot"
PILOT_STEPS="${PILOT_STEPS:-200}"
EVAL_SAMPLES="${EVAL_SAMPLES:-20}"
EVAL_INPUT="${EVAL_INPUT:-${ROOT_DIR}/data/seed-tts-eval/zh/hardcase.lst}"
PYTHON="${PYTHON:-/tmp/f5tts-env/bin/python}"
EXTERNAL_PYTHONPATH="/opt/data/private/jsj/F5-TTS/src:/opt/data/private/jsj/CosyVoice:/opt/data/private/jsj/CosyVoice/third_party/Matcha-TTS:${PYTHONPATH:-}"
mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}"

qwen_pattern="recipe.qwen3_tts.grpo_trainer.*qwen3_tts_grpo_hardcase_qwen3asr_pinyin_tone3_from_base_4gpu_full"
while pgrep -f "${qwen_pattern}" >/dev/null; do
  printf '%s waiting for the active Qwen3-TTS pinyin GRPO run\n' "$(date --iso-8601=seconds)"
  sleep 60
done

printf '%s starting cross-model pinyin GRPO pilots\n' "$(date --iso-8601=seconds)"
PHYSICAL_GPU=0 STEPS="${PILOT_STEPS}" GROUP_SIZE=4 OUTPUT_ROOT="${OUTPUT_ROOT}" \
  bash recipe/tts_rl/run_pinyin_grpo.sh cosyvoice2 >"${LOG_DIR}/cosyvoice2.log" 2>&1 &
cosy2_pid=$!

PHYSICAL_GPU=1 STEPS="${PILOT_STEPS}" GROUP_SIZE=4 OUTPUT_ROOT="${OUTPUT_ROOT}" \
  bash recipe/tts_rl/run_pinyin_grpo.sh cosyvoice3 >"${LOG_DIR}/cosyvoice3.log" 2>&1 &
cosy3_pid=$!

PHYSICAL_GPU=2 STEPS="${PILOT_STEPS}" GROUP_SIZE=4 OUTPUT_ROOT="${OUTPUT_ROOT}" \
  bash recipe/tts_rl/run_pinyin_grpo.sh f5tts >"${LOG_DIR}/f5tts.log" 2>&1 &
f5_pid=$!

status=0
wait "${cosy2_pid}" || status=1
wait "${cosy3_pid}" || status=1
wait "${f5_pid}" || status=1
printf '%s pilots finished with status %s\n' "$(date --iso-8601=seconds)" "${status}"

if [[ "${status}" -eq 0 ]]; then
  eval_root="${ROOT_DIR}/results/cross_model_pinyin_grpo_pilot_eval"
  run_eval_pair() {
    local model="$1"
    local gpu="$2"
    local checkpoint="$3"
    CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH="${EXTERNAL_PYTHONPATH}" "${PYTHON}" \
      recipe/tts_rl/external_seedtts_eval.py \
      --model "${model}" --input "${EVAL_INPUT}" --max_samples "${EVAL_SAMPLES}" \
      --device cuda:0 --asr_device_index 0 --output_dir "${eval_root}/${model}/base"
    CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH="${EXTERNAL_PYTHONPATH}" "${PYTHON}" \
      recipe/tts_rl/external_seedtts_eval.py \
      --model "${model}" --input "${EVAL_INPUT}" --max_samples "${EVAL_SAMPLES}" \
      --device cuda:0 --asr_device_index 0 --checkpoint "${checkpoint}" \
      --output_dir "${eval_root}/${model}/pinyin_grpo"
  }

  run_eval_pair cosyvoice2 0 "${OUTPUT_ROOT}/cosyvoice2/step_${PILOT_STEPS}/llm.pt" \
    >"${LOG_DIR}/cosyvoice2_eval.log" 2>&1 &
  cosy2_eval_pid=$!
  run_eval_pair cosyvoice3 1 "${OUTPUT_ROOT}/cosyvoice3/step_${PILOT_STEPS}/llm.pt" \
    >"${LOG_DIR}/cosyvoice3_eval.log" 2>&1 &
  cosy3_eval_pid=$!
  run_eval_pair f5tts 2 "${OUTPUT_ROOT}/f5tts/step_${PILOT_STEPS}/model.safetensors" \
    >"${LOG_DIR}/f5tts_eval.log" 2>&1 &
  f5_eval_pid=$!

  wait "${cosy2_eval_pid}" || status=1
  wait "${cosy3_eval_pid}" || status=1
  wait "${f5_eval_pid}" || status=1
  printf '%s held-out evaluation finished with status %s\n' "$(date --iso-8601=seconds)" "${status}"
fi
exit "${status}"
