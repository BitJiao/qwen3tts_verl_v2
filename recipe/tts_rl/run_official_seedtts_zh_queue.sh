#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
EVAL_PYTHON="${EVAL_PYTHON:-${ROOT_DIR}/.seedtts-eval-venv/bin/python}"
GPU="${GPU:-3}"
cd "${ROOT_DIR}"

run_paraformer() {
  local meta="$1"
  local result_root="$2"
  local label="$3"
  echo "$(date --iso-8601=seconds) starting official Paraformer evaluation: ${label}"
  CUDA_VISIBLE_DEVICES="${GPU}" \
    BACKEND=paraformer LANGUAGE=zh META="${meta}" RESULT_ROOT="${result_root}" \
    METRIC_NAME=paraformer_zh DEVICE=cuda:0 EVAL_PYTHON="${EVAL_PYTHON}" \
    bash recipe/tts_rl/run_official_seedtts_metrics.sh
  echo "$(date --iso-8601=seconds) finished official Paraformer evaluation: ${label}"
}

run_paraformer \
  "${ROOT_DIR}/data/seed-tts-eval/zh/hardcase.lst" \
  "${ROOT_DIR}/results/cross_model_pinyin_grpo_full_zhhard_eval" \
  zhhard

while tmux has-session -t seedtts_zh_full_eval 2>/dev/null; do
  echo "$(date --iso-8601=seconds) waiting for standard Chinese generation"
  sleep 60
done

run_paraformer \
  "${ROOT_DIR}/data/seed-tts-eval/zh/meta.lst" \
  "${ROOT_DIR}/results/cross_model_pinyin_grpo_full_seedtts_zh_eval" \
  zh-standard
