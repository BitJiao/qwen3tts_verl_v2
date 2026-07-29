#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_4gpu_full}"
SEEDTTS_STANDARD_OUTPUT_DIR="${SEEDTTS_STANDARD_OUTPUT_DIR:-${VERL_ROOT}/results/seedtts_zh_qwen3asr_grpo_4gpu}"
SEEDTTS_HARDCASE_OUTPUT_DIR="${SEEDTTS_HARDCASE_OUTPUT_DIR:-${VERL_ROOT}/results/seedtts_zh_hardcase_qwen3asr_grpo_4gpu}"
QWEN3_TTS_REPO="${QWEN3_TTS_REPO:-/opt/data/private/jsj/Qwen3-TTS-main}"
QWEN3_TTS_PYTHON="${QWEN3_TTS_PYTHON:-/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"

OUTPUT_DIR="${TRAIN_OUTPUT_DIR}" \
QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
bash "${SCRIPT_DIR}/run_zh_hardcase_qwen3asr_grpo.sh" "$@"

FINAL_MODEL="${TRAIN_OUTPUT_DIR}/final"
if [[ ! -f "${FINAL_MODEL}/model.safetensors" ]]; then
  echo "Training completed without a final model: ${FINAL_MODEL}" >&2
  exit 1
fi

run_seedtts_subset() {
  local subset="$1"
  local output_dir="$2"
  QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
  MODEL_PATH="${FINAL_MODEL}" \
  PYTHON="${QWEN3_TTS_PYTHON}" \
  EVAL_PYTHON="${EVAL_PYTHON}" \
  SUBSET="${subset}" \
  OUTPUT_DIR="${output_dir}" \
  DEVICES="${SEEDTTS_DEVICES:-auto}" \
  ASR_DEVICE="${SEEDTTS_ASR_DEVICE:-cuda:2}" \
  SIM_DEVICE="${SEEDTTS_SIM_DEVICE:-cuda:2}" \
  RUN_SIM="${SEEDTTS_RUN_SIM:-1}" \
  OVERWRITE=1 \
  bash recipe/qwen3_tts/run_seedtts_benchmark.sh
}

run_seedtts_subset zh/meta.lst "${SEEDTTS_STANDARD_OUTPUT_DIR}"
run_seedtts_subset zh/hardcase.lst "${SEEDTTS_HARDCASE_OUTPUT_DIR}"
