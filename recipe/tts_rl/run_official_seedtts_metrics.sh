#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
EVAL_PYTHON="${EVAL_PYTHON:-${ROOT_DIR}/.seedtts-eval-venv/bin/python}"
DEVICE="${DEVICE:-cuda:0}"
BACKEND="${BACKEND:?set BACKEND=paraformer or whisper}"
LANGUAGE="${LANGUAGE:?set LANGUAGE=zh or en}"
META="${META:?set META to a Seed-TTS meta file}"
RESULT_ROOT="${RESULT_ROOT:?set RESULT_ROOT to the cross-model result directory}"
METRIC_NAME="${METRIC_NAME:-${BACKEND}_${LANGUAGE}}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${ROOT_DIR}/models/seedtts/modelscope}"
cd "${ROOT_DIR}"

first=1
for model in cosyvoice2 cosyvoice3 f5tts; do
  for variant in base pinyin_grpo; do
    wav_dir="${RESULT_ROOT}/${model}/${variant}/wav_res"
    if [[ ! -d "${wav_dir}" ]]; then
      echo "missing wav directory: ${wav_dir}" >&2
      exit 1
    fi
    output_dir="${RESULT_ROOT}/${model}/${variant}/official_metrics/${METRIC_NAME}"
    floor_arg=(--no-score_ground_truth)
    if [[ "${first}" -eq 1 ]]; then
      floor_arg=(--score_ground_truth)
      first=0
    fi
    "${EVAL_PYTHON}" -m recipe.qwen3_tts.seedtts_metrics \
      --meta "${META}" \
      --wav_dir "${wav_dir}" \
      --output_dir "${output_dir}" \
      --language "${LANGUAGE}" \
      --asr_backend "${BACKEND}" \
      --device "${DEVICE}" \
      "${floor_arg[@]}"
  done
done
