#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${VERL_ROOT}/scripts/qwen3tts_common.sh"

DATA_ROOT=${DATA_ROOT:-${VERL_ROOT}/data/seed-tts-eval}
SUBSET=${SUBSET:-zh/meta.lst}
META=${META:-${DATA_ROOT}/${SUBSET}}
OUTPUT_DIR=${OUTPUT_DIR:-${VERL_ROOT}/results/seedtts_zh}
STAGE=${STAGE:-all}
LANGUAGE=${LANGUAGE:-${SUBSET%%/*}}
PYTHON=${PYTHON:-python3}
EVAL_PYTHON=${EVAL_PYTHON:-${PYTHON}}
DEVICES=${DEVICES:-auto}
ASR_DEVICE=${ASR_DEVICE:-cuda:0}
ASR_MODEL=${ASR_MODEL:-}
MODELSCOPE_CACHE=${MODELSCOPE_CACHE:-${VERL_ROOT}/models/seedtts/modelscope}
RUN_SIM=${RUN_SIM:-1}
SIM_DEVICE=${SIM_DEVICE:-cuda:0}
MAX_SAMPLES=${MAX_SAMPLES:-}
OVERWRITE=${OVERWRITE:-0}
export MODELSCOPE_CACHE

META="$(qwen3tts_abs_path "${META}" "${VERL_ROOT}")"
OUTPUT_DIR="$(qwen3tts_abs_path "${OUTPUT_DIR}" "${VERL_ROOT}")"

if [[ ! -f "${META}" ]]; then
  echo "Seed-TTS metadata not found: ${META}. Run scripts/download_seedtts_eval.sh first." >&2
  exit 1
fi
if [[ "${LANGUAGE}" != "zh" && "${LANGUAGE}" != "en" ]]; then
  echo "LANGUAGE must be zh or en, got: ${LANGUAGE}" >&2
  exit 1
fi
if [[ "${STAGE}" != "all" && "${STAGE}" != "generate" && "${STAGE}" != "score" ]]; then
  echo "STAGE must be all, generate, or score, got: ${STAGE}" >&2
  exit 1
fi

EXTRA_SAMPLE_ARGS=()
if [[ -n "${MAX_SAMPLES}" ]]; then
  EXTRA_SAMPLE_ARGS+=(--max_samples "${MAX_SAMPLES}")
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "generate" ]]; then
  INPUT_JSONL="${META}" \
  OUTPUT_DIR="${OUTPUT_DIR}" \
  DEVICES="${DEVICES}" \
  OVERWRITE="${OVERWRITE}" \
  PYTHON="${PYTHON}" \
  bash "${SCRIPT_DIR}/run_qwen3_tts_seedtts_eval_g8.sh" \
    --language "${LANGUAGE}" \
    --no-x_vector_only_mode \
    "${EXTRA_SAMPLE_ARGS[@]}" \
    "$@"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "score" ]]; then
  ASR_ARGS=()
  if [[ -n "${ASR_MODEL}" ]]; then
    ASR_ARGS+=(--asr_model "${ASR_MODEL}")
  fi
  "${EVAL_PYTHON}" -m recipe.qwen3_tts.seedtts_metrics \
    --meta "${META}" \
    --wav_dir "${OUTPUT_DIR}/wav_res" \
    --output_dir "${OUTPUT_DIR}/metrics" \
    --language "${LANGUAGE}" \
    --device "${ASR_DEVICE}" \
    "${ASR_ARGS[@]}" \
    "${EXTRA_SAMPLE_ARGS[@]}"

  case "${RUN_SIM}" in
    1|true|True|TRUE|yes|Yes|YES)
      "${EVAL_PYTHON}" -m recipe.qwen3_tts.seedtts_sim \
        --meta "${META}" \
        --wav_dir "${OUTPUT_DIR}/wav_res" \
        --output_dir "${OUTPUT_DIR}/metrics" \
        --device "${SIM_DEVICE}" \
        "${EXTRA_SAMPLE_ARGS[@]}"
      ;;
  esac
fi
