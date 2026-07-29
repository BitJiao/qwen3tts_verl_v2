#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

BASE_MODEL="${BASE_MODEL:-/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base}"
QWEN3_TTS_REPO="${QWEN3_TTS_REPO:-/opt/data/private/jsj/Qwen3-TTS-main}"
TTS_PYTHON="${TTS_PYTHON:-${QWEN3_TTS_REPO}/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"

BASE_ZH_DIR="${BASE_ZH_DIR:-${VERL_ROOT}/results/seedtts_base_zh_meta}"
BASE_EN_DIR="${BASE_EN_DIR:-${VERL_ROOT}/results/seedtts_base_en_meta}"
BASE_HARD_DIR="${BASE_HARD_DIR:-${VERL_ROOT}/results/seedtts_base_zh_hardcase}"
GRPO_ZH_WER="${GRPO_ZH_WER:-${VERL_ROOT}/results/seedtts_zh_qwen3asr_grpo_4gpu/official_wer.txt}"
GRPO_EN_WER="${GRPO_EN_WER:-${VERL_ROOT}/results/seedtts_official_en_meta/official_wer.txt}"
GRPO_HARD_WER="${GRPO_HARD_WER:-${VERL_ROOT}/results/seedtts_zh_hardcase_qwen3asr_grpo_4gpu/official_wer.txt}"
TABLE_MD="${TABLE_MD:-${VERL_ROOT}/results/seedtts_base_vs_grpo.md}"
TABLE_CSV="${TABLE_CSV:-${VERL_ROOT}/results/seedtts_base_vs_grpo.csv}"

mkdir -p "${VERL_ROOT}/logs" "${VERL_ROOT}/results"

generate_subset() {
  local subset="$1"
  local output_dir="$2"
  local log_file="$3"
  QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
  MODEL_PATH="${BASE_MODEL}" \
  PYTHON="${TTS_PYTHON}" \
  EVAL_PYTHON="${EVAL_PYTHON}" \
  SUBSET="${subset}" \
  OUTPUT_DIR="${output_dir}" \
  DEVICES=auto \
  OVERWRITE=1 \
  STAGE=generate \
  bash recipe/qwen3_tts/run_seedtts_benchmark.sh \
    >"${log_file}" 2>&1
}

generate_subset zh/meta.lst "${BASE_ZH_DIR}" "${VERL_ROOT}/logs/seedtts_base_zh_generate.log" &
zh_pid=$!
generate_subset en/meta.lst "${BASE_EN_DIR}" "${VERL_ROOT}/logs/seedtts_base_en_generate.log" &
en_pid=$!
generate_subset zh/hardcase.lst "${BASE_HARD_DIR}" "${VERL_ROOT}/logs/seedtts_base_hard_generate.log" &
hard_pid=$!

generation_failed=0
for pid in "${zh_pid}" "${en_pid}" "${hard_pid}"; do
  wait "${pid}" || generation_failed=1
done
[[ "${generation_failed}" -eq 0 ]] || {
  echo "One or more base generation jobs failed; inspect logs/seedtts_base_*_generate.log" >&2
  exit 1
}

EVAL_PYTHON="${EVAL_PYTHON}" NUM_JOBS=4 GPU_COUNT=4 \
  bash scripts/run_seedtts_official_wer.sh \
    zh/meta.lst "${BASE_ZH_DIR}/wav_res" "${BASE_ZH_DIR}/official_wer.txt" \
    >"${VERL_ROOT}/logs/seedtts_base_zh_wer.log" 2>&1
EVAL_PYTHON="${EVAL_PYTHON}" NUM_JOBS=8 GPU_COUNT=4 \
  bash scripts/run_seedtts_official_wer.sh \
    en/meta.lst "${BASE_EN_DIR}/wav_res" "${BASE_EN_DIR}/official_wer.txt" \
    >"${VERL_ROOT}/logs/seedtts_base_en_wer.log" 2>&1
EVAL_PYTHON="${EVAL_PYTHON}" NUM_JOBS=4 GPU_COUNT=4 \
  bash scripts/run_seedtts_official_wer.sh \
    zh/hardcase.lst "${BASE_HARD_DIR}/wav_res" "${BASE_HARD_DIR}/official_wer.txt" \
    >"${VERL_ROOT}/logs/seedtts_base_hard_wer.log" 2>&1

read_wer() {
  awk '/^WER:/ {gsub(/%/, "", $2); value=$2} END {print value}' "$1"
}

base_zh="$(read_wer "${BASE_ZH_DIR}/official_wer.txt")"
base_en="$(read_wer "${BASE_EN_DIR}/official_wer.txt")"
base_hard="$(read_wer "${BASE_HARD_DIR}/official_wer.txt")"
grpo_zh="$(read_wer "${GRPO_ZH_WER}")"
grpo_en="$(read_wer "${GRPO_EN_WER}")"
grpo_hard="$(read_wer "${GRPO_HARD_WER}")"

write_markdown_row() {
  local dataset="$1" base="$2" grpo="$3"
  awk -v dataset="${dataset}" -v base="${base}" -v grpo="${grpo}" 'BEGIN {
    delta = grpo - base
    relative = base == 0 ? 0 : (base - grpo) / base * 100
    printf "| %s | %.3f%% | %.3f%% | %+.3f pp | %+.2f%% |\n", dataset, base, grpo, delta, relative
  }'
}

{
  printf '# Seed-TTS Official WER: Base vs GRPO\n\n'
  printf '| Dataset | Base WER | GRPO WER | GRPO - Base | Relative improvement |\n'
  printf '|---|---:|---:|---:|---:|\n'
  write_markdown_row 'zh/meta.lst' "${base_zh}" "${grpo_zh}"
  write_markdown_row 'en/meta.lst' "${base_en}" "${grpo_en}"
  write_markdown_row 'zh/hardcase.lst' "${base_hard}" "${grpo_hard}"
} >"${TABLE_MD}"

{
  printf 'dataset,base_wer_percent,grpo_wer_percent,grpo_minus_base_pp,relative_improvement_percent\n'
  for row in \
    "zh/meta.lst|${base_zh}|${grpo_zh}" \
    "en/meta.lst|${base_en}|${grpo_en}" \
    "zh/hardcase.lst|${base_hard}|${grpo_hard}"; do
    IFS='|' read -r dataset base grpo <<<"${row}"
    awk -v dataset="${dataset}" -v base="${base}" -v grpo="${grpo}" 'BEGIN {
      delta = grpo - base
      relative = base == 0 ? 0 : (base - grpo) / base * 100
      printf "%s,%.3f,%.3f,%+.3f,%+.2f\n", dataset, base, grpo, delta, relative
    }'
  done
} >"${TABLE_CSV}"

cat "${TABLE_MD}"
