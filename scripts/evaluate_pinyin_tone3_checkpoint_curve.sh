#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_pinyin_tone3_from_base_4gpu_full}"
STEPS="${STEPS:-200 400 600 800}"
QWEN3_TTS_REPO="${QWEN3_TTS_REPO:-/opt/data/private/jsj/Qwen3-TTS-main}"
TTS_PYTHON="${TTS_PYTHON:-${QWEN3_TTS_REPO}/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"

# Duplicate device ids intentionally create several decoding workers on one 80GB GPU.
# Keep four ranks for both subsets so sample-to-rank assignment and RNG seeds match
# the completed step-1000 evaluation.
META_DEVICES="${META_DEVICES:-2,2,2,2}"
HARD_DEVICES="${HARD_DEVICES:-2,2,2,2}"
SCORE_DEVICES="${SCORE_DEVICES:-2,2,2,2}"
RESULT_PREFIX="${RESULT_PREFIX:-${VERL_ROOT}/results/seedtts_pinyin_tone3_step}"
TABLE_MD="${TABLE_MD:-${VERL_ROOT}/results/seedtts_pinyin_tone3_checkpoint_curve.md}"
TABLE_CSV="${TABLE_CSV:-${VERL_ROOT}/results/seedtts_pinyin_tone3_checkpoint_curve.csv}"

mkdir -p logs results

expected_count() {
  wc -l < "${VERL_ROOT}/data/seed-tts-eval/$1"
}

wav_count() {
  local output_dir="$1"
  if [[ ! -d "${output_dir}/wav_res" ]]; then
    echo 0
    return
  fi
  find "${output_dir}/wav_res" -maxdepth 1 -type f -name '*.wav' | wc -l
}

generate_subset() {
  local model_path="$1" subset="$2" output_dir="$3" devices="$4" log_file="$5"
  local expected actual
  expected="$(expected_count "${subset}")"
  actual="$(wav_count "${output_dir}")"
  if [[ "${actual}" -eq "${expected}" ]]; then
    echo "Generation already complete: ${output_dir} (${actual}/${expected})"
    return
  fi

  echo "Generating ${subset} with ${model_path} on devices ${devices}"
  QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
  MODEL_PATH="${model_path}" \
  PYTHON="${TTS_PYTHON}" \
  EVAL_PYTHON="${EVAL_PYTHON}" \
  SUBSET="${subset}" \
  OUTPUT_DIR="${output_dir}" \
  DEVICES="${devices}" \
  OVERWRITE=1 \
  STAGE=generate \
  bash recipe/qwen3_tts/run_seedtts_benchmark.sh \
    >"${log_file}" 2>&1

  actual="$(wav_count "${output_dir}")"
  [[ "${actual}" -eq "${expected}" ]] || {
    echo "Generation incomplete: ${output_dir} (${actual}/${expected})" >&2
    return 1
  }
}

score_subset() {
  local subset="$1" output_dir="$2" log_file="$3"
  if [[ -f "${output_dir}/official_wer.txt" ]] && tail -n 1 "${output_dir}/official_wer.txt" | grep -q '^WER:'; then
    echo "Official score already complete: ${output_dir}/official_wer.txt"
    return
  fi

  echo "Scoring ${subset}: ${output_dir}"
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1 \
  EVAL_PYTHON="${EVAL_PYTHON}" \
  NUM_JOBS=4 \
  GPU_DEVICES="${SCORE_DEVICES}" \
  bash scripts/run_seedtts_official_wer.sh \
    "${subset}" "${output_dir}/wav_res" "${output_dir}/official_wer.txt" \
    >"${log_file}" 2>&1
  tail -n 1 "${output_dir}/official_wer.txt"
}

update_table() {
  local args=(
    --result Base zh/meta results/seedtts_base_zh_meta/official_wer.txt
    --result Base zh/hard results/seedtts_base_zh_hardcase/official_wer.txt
  )
  local step zh_dir hard_dir
  for step in ${STEPS}; do
    zh_dir="${RESULT_PREFIX}${step}_zh_meta"
    hard_dir="${RESULT_PREFIX}${step}_zh_hardcase"
    if [[ -f "${zh_dir}/official_wer.txt" && -f "${hard_dir}/official_wer.txt" ]]; then
      args+=(--result "step-${step}" zh/meta "${zh_dir}/official_wer.txt")
      args+=(--result "step-${step}" zh/hard "${hard_dir}/official_wer.txt")
    fi
  done
  args+=(
    --result step-1000 zh/meta results/seedtts_pinyin_tone3_from_base_zh_meta/official_wer.txt
    --result step-1000 zh/hard results/seedtts_pinyin_tone3_from_base_zh_hardcase/official_wer.txt
    --output-md "${TABLE_MD}"
    --output-csv "${TABLE_CSV}"
  )
  python scripts/evaluate_seedtts_pinyin_tone_er.py "${args[@]}"
}

for step in ${STEPS}; do
  model_path="${CHECKPOINT_ROOT}/global_step_${step}"
  zh_dir="${RESULT_PREFIX}${step}_zh_meta"
  hard_dir="${RESULT_PREFIX}${step}_zh_hardcase"
  [[ -f "${model_path}/model.safetensors" ]] || {
    echo "Missing checkpoint: ${model_path}" >&2
    exit 1
  }

  echo "===== step ${step}: generation ====="
  generate_subset "${model_path}" zh/meta.lst "${zh_dir}" "${META_DEVICES}" \
    "logs/seedtts_pinyin_tone3_step${step}_zh_generate.log"
  generate_subset "${model_path}" zh/hardcase.lst "${hard_dir}" "${HARD_DEVICES}" \
    "logs/seedtts_pinyin_tone3_step${step}_hard_generate.log"

  echo "===== step ${step}: official scoring ====="
  score_subset zh/meta.lst "${zh_dir}" "logs/seedtts_pinyin_tone3_step${step}_zh_wer.log"
  score_subset zh/hardcase.lst "${hard_dir}" "logs/seedtts_pinyin_tone3_step${step}_hard_wer.log"
  update_table
done

echo "===== checkpoint curve complete ====="
cat "${TABLE_MD}"
