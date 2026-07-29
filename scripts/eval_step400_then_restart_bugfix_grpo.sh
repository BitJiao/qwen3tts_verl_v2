#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

QWEN3_TTS_REPO="${QWEN3_TTS_REPO:-/opt/data/private/jsj/Qwen3-TTS-main}"
TTS_PYTHON="${TTS_PYTHON:-${QWEN3_TTS_REPO}/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"
STEP_MODEL="${STEP_MODEL:-${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_pinyin_4gpu_full/global_step_400}"
EVAL_DEVICES="${EVAL_DEVICES:-1,1,2,2}"
SCORE_GPU_DEVICES="${SCORE_GPU_DEVICES:-1,2}"

STEP_ZH_DIR="${STEP_ZH_DIR:-${VERL_ROOT}/results/seedtts_pinyin_grpo_step400_zh_meta}"
STEP_EN_DIR="${STEP_EN_DIR:-${VERL_ROOT}/results/seedtts_pinyin_grpo_step400_en_meta}"
STEP_HARD_DIR="${STEP_HARD_DIR:-${VERL_ROOT}/results/seedtts_pinyin_grpo_step400_zh_hardcase}"
STEP_TABLE_MD="${STEP_TABLE_MD:-${VERL_ROOT}/results/seedtts_base_vs_grpo_vs_pinyin_step400.md}"
STEP_TABLE_CSV="${STEP_TABLE_CSV:-${VERL_ROOT}/results/seedtts_base_vs_grpo_vs_pinyin_step400.csv}"

[[ -f "${STEP_MODEL}/model.safetensors" ]] || {
  echo "Checkpoint not found: ${STEP_MODEL}" >&2
  exit 1
}

generate_subset() {
  local subset="$1"
  local output_dir="$2"
  local log_file="$3"
  QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
  MODEL_PATH="${STEP_MODEL}" \
  PYTHON="${TTS_PYTHON}" \
  EVAL_PYTHON="${EVAL_PYTHON}" \
  SUBSET="${subset}" \
  OUTPUT_DIR="${output_dir}" \
  DEVICES="${EVAL_DEVICES}" \
  OVERWRITE=1 \
  STAGE=generate \
  bash recipe/qwen3_tts/run_seedtts_benchmark.sh \
    >"${log_file}" 2>&1
}

mkdir -p logs results
generate_subset zh/meta.lst "${STEP_ZH_DIR}" logs/seedtts_pinyin_step400_zh_generate.log &
zh_pid=$!
generate_subset en/meta.lst "${STEP_EN_DIR}" logs/seedtts_pinyin_step400_en_generate.log &
en_pid=$!
generate_subset zh/hardcase.lst "${STEP_HARD_DIR}" logs/seedtts_pinyin_step400_hard_generate.log &
hard_pid=$!

failed=0
for pid in "${zh_pid}" "${en_pid}" "${hard_pid}"; do
  wait "${pid}" || failed=1
done
[[ "${failed}" -eq 0 ]] || {
  echo "Step-400 generation failed; inspect logs/seedtts_pinyin_step400_*_generate.log" >&2
  exit 1
}

EVAL_PYTHON="${EVAL_PYTHON}" NUM_JOBS=4 GPU_DEVICES="${SCORE_GPU_DEVICES}" \
  bash scripts/run_seedtts_official_wer.sh \
    zh/meta.lst "${STEP_ZH_DIR}/wav_res" "${STEP_ZH_DIR}/official_wer.txt" \
    >logs/seedtts_pinyin_step400_zh_wer.log 2>&1
EVAL_PYTHON="${EVAL_PYTHON}" NUM_JOBS=8 GPU_DEVICES="${SCORE_GPU_DEVICES}" \
  bash scripts/run_seedtts_official_wer.sh \
    en/meta.lst "${STEP_EN_DIR}/wav_res" "${STEP_EN_DIR}/official_wer.txt" \
    >logs/seedtts_pinyin_step400_en_wer.log 2>&1
EVAL_PYTHON="${EVAL_PYTHON}" NUM_JOBS=4 GPU_DEVICES="${SCORE_GPU_DEVICES}" \
  bash scripts/run_seedtts_official_wer.sh \
    zh/hardcase.lst "${STEP_HARD_DIR}/wav_res" "${STEP_HARD_DIR}/official_wer.txt" \
    >logs/seedtts_pinyin_step400_hard_wer.log 2>&1

read_wer() {
  awk '/^WER:/ {gsub(/%/, "", $2); value=$2} END {print value}' "$1"
}

base_zh="$(read_wer results/seedtts_base_zh_meta/official_wer.txt)"
base_en="$(read_wer results/seedtts_base_en_meta/official_wer.txt)"
base_hard="$(read_wer results/seedtts_base_zh_hardcase/official_wer.txt)"
grpo_zh="$(read_wer results/seedtts_zh_qwen3asr_grpo_4gpu/official_wer.txt)"
grpo_en="$(read_wer results/seedtts_official_en_meta/official_wer.txt)"
grpo_hard="$(read_wer results/seedtts_zh_hardcase_qwen3asr_grpo_4gpu/official_wer.txt)"
step_zh="$(read_wer "${STEP_ZH_DIR}/official_wer.txt")"
step_en="$(read_wer "${STEP_EN_DIR}/official_wer.txt")"
step_hard="$(read_wer "${STEP_HARD_DIR}/official_wer.txt")"

write_md_row() {
  local dataset="$1" base="$2" grpo="$3" step="$4"
  awk -v dataset="${dataset}" -v base="${base}" -v grpo="${grpo}" -v step="${step}" 'BEGIN {
    printf "| %s | %.3f%% | %.3f%% | %.3f%% | %+.3f pp | %+.3f pp |\n", dataset, base, grpo, step, step-base, step-grpo
  }'
}

{
  printf '# Seed-TTS Official WER: Base vs Character GRPO vs Pinyin GRPO Step 400\n\n'
  printf '| Dataset | Base WER | Character GRPO WER | Pinyin Step-400 WER | Step-400 - Base | Step-400 - Character GRPO |\n'
  printf '|---|---:|---:|---:|---:|---:|\n'
  write_md_row 'zh/meta.lst' "${base_zh}" "${grpo_zh}" "${step_zh}"
  write_md_row 'en/meta.lst' "${base_en}" "${grpo_en}" "${step_en}"
  write_md_row 'zh/hardcase.lst' "${base_hard}" "${grpo_hard}" "${step_hard}"
} >"${STEP_TABLE_MD}"

{
  printf 'dataset,base_wer_percent,character_grpo_wer_percent,pinyin_step400_wer_percent,step400_minus_base_pp,step400_minus_character_grpo_pp\n'
  for row in \
    "zh/meta.lst|${base_zh}|${grpo_zh}|${step_zh}" \
    "en/meta.lst|${base_en}|${grpo_en}|${step_en}" \
    "zh/hardcase.lst|${base_hard}|${grpo_hard}|${step_hard}"; do
    IFS='|' read -r dataset base grpo step <<<"${row}"
    awk -v dataset="${dataset}" -v base="${base}" -v grpo="${grpo}" -v step="${step}" 'BEGIN {
      printf "%s,%.3f,%.3f,%.3f,%+.3f,%+.3f\n", dataset, base, grpo, step, step-base, step-grpo
    }'
  done
} >"${STEP_TABLE_CSV}"

cat "${STEP_TABLE_MD}"

if [[ "${START_BUGFIX_TRAINING_AFTER_EVAL:-0}" != "1" ]]; then
  echo "Step-400 evaluation complete. Bugfix GRPO is waiting for an explicit restart."
  exit 0
fi

TRAIN_OUTPUT_DIR="${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_pinyin_bugfix_4gpu_full" \
TRAIN_LOG="${VERL_ROOT}/logs/grpo_hardcase_qwen3asr_pinyin_bugfix_full.log" \
PINYIN_ZH_DIR="${VERL_ROOT}/results/seedtts_pinyin_bugfix_grpo_zh_meta" \
PINYIN_EN_DIR="${VERL_ROOT}/results/seedtts_pinyin_bugfix_grpo_en_meta" \
PINYIN_HARD_DIR="${VERL_ROOT}/results/seedtts_pinyin_bugfix_grpo_zh_hardcase" \
TABLE_MD="${VERL_ROOT}/results/seedtts_base_vs_grpo_vs_pinyin_bugfix_grpo.md" \
TABLE_CSV="${VERL_ROOT}/results/seedtts_base_vs_grpo_vs_pinyin_bugfix_grpo.csv" \
bash scripts/run_pinyin_grpo_then_seedtts_official.sh
