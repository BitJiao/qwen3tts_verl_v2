#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_pinyin_4gpu_full}"
TRAIN_LOG="${TRAIN_LOG:-${VERL_ROOT}/logs/grpo_hardcase_qwen3asr_pinyin_full.log}"
QWEN3_TTS_REPO="${QWEN3_TTS_REPO:-/opt/data/private/jsj/Qwen3-TTS-main}"
TTS_PYTHON="${TTS_PYTHON:-${QWEN3_TTS_REPO}/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"

PINYIN_ZH_DIR="${PINYIN_ZH_DIR:-${VERL_ROOT}/results/seedtts_pinyin_grpo_zh_meta}"
PINYIN_EN_DIR="${PINYIN_EN_DIR:-${VERL_ROOT}/results/seedtts_pinyin_grpo_en_meta}"
PINYIN_HARD_DIR="${PINYIN_HARD_DIR:-${VERL_ROOT}/results/seedtts_pinyin_grpo_zh_hardcase}"
TABLE_MD="${TABLE_MD:-${VERL_ROOT}/results/seedtts_base_vs_grpo_vs_pinyin_grpo.md}"
TABLE_CSV="${TABLE_CSV:-${VERL_ROOT}/results/seedtts_base_vs_grpo_vs_pinyin_grpo.csv}"
EVAL_LOG_PREFIX="${EVAL_LOG_PREFIX:-seedtts_pinyin_grpo}"

mkdir -p "${VERL_ROOT}/logs" "${VERL_ROOT}/results"

OUTPUT_DIR="${TRAIN_OUTPUT_DIR}" \
LOG="${TRAIN_LOG}" \
QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
bash scripts/run_zh_hardcase_qwen3asr_grpo.sh

final_model="${TRAIN_OUTPUT_DIR}/final"
[[ -f "${final_model}/model.safetensors" ]] || {
  echo "Training completed without a final model: ${final_model}" >&2
  exit 1
}

generate_subset() {
  local subset="$1"
  local output_dir="$2"
  local log_file="$3"
  QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
  MODEL_PATH="${final_model}" \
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

generate_subset zh/meta.lst "${PINYIN_ZH_DIR}" "${VERL_ROOT}/logs/${EVAL_LOG_PREFIX}_zh_generate.log" &
zh_pid=$!
generate_subset en/meta.lst "${PINYIN_EN_DIR}" "${VERL_ROOT}/logs/${EVAL_LOG_PREFIX}_en_generate.log" &
en_pid=$!
generate_subset zh/hardcase.lst "${PINYIN_HARD_DIR}" "${VERL_ROOT}/logs/${EVAL_LOG_PREFIX}_hard_generate.log" &
hard_pid=$!

generation_failed=0
for pid in "${zh_pid}" "${en_pid}" "${hard_pid}"; do
  wait "${pid}" || generation_failed=1
done
[[ "${generation_failed}" -eq 0 ]] || {
  echo "One or more Seed-TTS generation jobs failed; inspect logs/${EVAL_LOG_PREFIX}_*_generate.log" >&2
  exit 1
}

EVAL_PYTHON="${EVAL_PYTHON}" NUM_JOBS=4 GPU_COUNT=4 \
  bash scripts/run_seedtts_official_wer.sh \
    zh/meta.lst "${PINYIN_ZH_DIR}/wav_res" "${PINYIN_ZH_DIR}/official_wer.txt" \
    >"${VERL_ROOT}/logs/${EVAL_LOG_PREFIX}_zh_wer.log" 2>&1
EVAL_PYTHON="${EVAL_PYTHON}" NUM_JOBS=8 GPU_COUNT=4 \
  bash scripts/run_seedtts_official_wer.sh \
    en/meta.lst "${PINYIN_EN_DIR}/wav_res" "${PINYIN_EN_DIR}/official_wer.txt" \
    >"${VERL_ROOT}/logs/${EVAL_LOG_PREFIX}_en_wer.log" 2>&1
EVAL_PYTHON="${EVAL_PYTHON}" NUM_JOBS=4 GPU_COUNT=4 \
  bash scripts/run_seedtts_official_wer.sh \
    zh/hardcase.lst "${PINYIN_HARD_DIR}/wav_res" "${PINYIN_HARD_DIR}/official_wer.txt" \
    >"${VERL_ROOT}/logs/${EVAL_LOG_PREFIX}_hard_wer.log" 2>&1

read_wer() {
  awk '/^WER:/ {gsub(/%/, "", $2); value=$2} END {print value}' "$1"
}

base_zh="$(read_wer results/seedtts_base_zh_meta/official_wer.txt)"
base_en="$(read_wer results/seedtts_base_en_meta/official_wer.txt)"
base_hard="$(read_wer results/seedtts_base_zh_hardcase/official_wer.txt)"
grpo_zh="$(read_wer results/seedtts_zh_qwen3asr_grpo_4gpu/official_wer.txt)"
grpo_en="$(read_wer results/seedtts_official_en_meta/official_wer.txt)"
grpo_hard="$(read_wer results/seedtts_zh_hardcase_qwen3asr_grpo_4gpu/official_wer.txt)"
pinyin_zh="$(read_wer "${PINYIN_ZH_DIR}/official_wer.txt")"
pinyin_en="$(read_wer "${PINYIN_EN_DIR}/official_wer.txt")"
pinyin_hard="$(read_wer "${PINYIN_HARD_DIR}/official_wer.txt")"

write_markdown_row() {
  local dataset="$1" base="$2" grpo="$3" pinyin="$4"
  awk -v dataset="${dataset}" -v base="${base}" -v grpo="${grpo}" -v pinyin="${pinyin}" 'BEGIN {
    vs_base = pinyin - base
    vs_grpo = pinyin - grpo
    printf "| %s | %.3f%% | %.3f%% | %.3f%% | %+.3f pp | %+.3f pp |\n", dataset, base, grpo, pinyin, vs_base, vs_grpo
  }'
}

{
  printf '# Seed-TTS Official WER: Base vs Character GRPO vs Pinyin GRPO\n\n'
  printf '| Dataset | Base WER | Character GRPO WER | Pinyin GRPO WER | Pinyin - Base | Pinyin - Character GRPO |\n'
  printf '|---|---:|---:|---:|---:|---:|\n'
  write_markdown_row 'zh/meta.lst' "${base_zh}" "${grpo_zh}" "${pinyin_zh}"
  write_markdown_row 'en/meta.lst' "${base_en}" "${grpo_en}" "${pinyin_en}"
  write_markdown_row 'zh/hardcase.lst' "${base_hard}" "${grpo_hard}" "${pinyin_hard}"
} >"${TABLE_MD}"

{
  printf 'dataset,base_wer_percent,character_grpo_wer_percent,pinyin_grpo_wer_percent,pinyin_minus_base_pp,pinyin_minus_character_grpo_pp\n'
  for row in \
    "zh/meta.lst|${base_zh}|${grpo_zh}|${pinyin_zh}" \
    "en/meta.lst|${base_en}|${grpo_en}|${pinyin_en}" \
    "zh/hardcase.lst|${base_hard}|${grpo_hard}|${pinyin_hard}"; do
    IFS='|' read -r dataset base grpo pinyin <<<"${row}"
    awk -v dataset="${dataset}" -v base="${base}" -v grpo="${grpo}" -v pinyin="${pinyin}" 'BEGIN {
      printf "%s,%.3f,%.3f,%.3f,%+.3f,%+.3f\n", dataset, base, grpo, pinyin, pinyin - base, pinyin - grpo
    }'
  done
} >"${TABLE_CSV}"

cat "${TABLE_MD}"
