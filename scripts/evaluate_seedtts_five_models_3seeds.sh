#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

QWEN3_TTS_REPO="${QWEN3_TTS_REPO:-/opt/data/private/jsj/Qwen3-TTS-main}"
TTS_PYTHON="${TTS_PYTHON:-${QWEN3_TTS_REPO}/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"
RESULT_ROOT="${RESULT_ROOT:-${VERL_ROOT}/results/seedtts_five_models_3seeds}"
TABLE_PREFIX="${TABLE_PREFIX:-${VERL_ROOT}/results/seedtts_five_models_3seed_mean_std}"
LOG_DIR="${LOG_DIR:-${VERL_ROOT}/logs/seedtts_five_models_3seeds}"

CHARACTER_CHECKPOINT="${CHARACTER_CHECKPOINT:-${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_character_fixed_from_base_4gpu_full/final}"

MODEL_KEYS=(base character_grpo pinyin_grpo tone_grpo gspo)
MODEL_LABELS=("Base" "Character GRPO (fixed)" "Pinyin GRPO" "Tone3 GRPO" "GSPO 1:0.3")
MODEL_PATHS=(
  "/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base"
  "${CHARACTER_CHECKPOINT}"
  "${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_pinyin_subtalker_aligned_from_base_4gpu_full/final"
  "${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_pinyin_tone3_from_base_4gpu_full/final"
  "${VERL_ROOT}/checkpoints/qwen3_tts_gspo_tone3_weighted_1to03_from_base_4gpu_full/final"
)

mkdir -p "${RESULT_ROOT}" "${LOG_DIR}"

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

seed1_dir() {
  local key="$1" suffix="$2"
  case "${key}:${suffix}" in
    base:zh_meta) echo "${VERL_ROOT}/results/seedtts_base_zh_meta" ;;
    base:en_meta) echo "${VERL_ROOT}/results/seedtts_base_en_meta" ;;
    base:zh_hardcase) echo "${VERL_ROOT}/results/seedtts_base_zh_hardcase" ;;
    pinyin_grpo:zh_meta) echo "${VERL_ROOT}/results/seedtts_subtalker_aligned_from_base_zh_meta" ;;
    pinyin_grpo:en_meta) echo "${VERL_ROOT}/results/seedtts_subtalker_aligned_from_base_en_meta" ;;
    pinyin_grpo:zh_hardcase) echo "${VERL_ROOT}/results/seedtts_subtalker_aligned_from_base_zh_hardcase" ;;
    tone_grpo:zh_meta) echo "${VERL_ROOT}/results/seedtts_pinyin_tone3_from_base_zh_meta" ;;
    tone_grpo:en_meta) echo "${VERL_ROOT}/results/seedtts_pinyin_tone3_from_base_en_meta" ;;
    tone_grpo:zh_hardcase) echo "${VERL_ROOT}/results/seedtts_pinyin_tone3_from_base_zh_hardcase" ;;
    gspo:zh_meta) echo "${VERL_ROOT}/results/seedtts_gspo_tone3_weighted_1to03_zh_meta" ;;
    gspo:en_meta) echo "${VERL_ROOT}/results/seedtts_gspo_tone3_weighted_1to03_en_meta" ;;
    gspo:zh_hardcase) echo "${VERL_ROOT}/results/seedtts_gspo_tone3_weighted_1to03_zh_hardcase" ;;
    *) return 1 ;;
  esac
}

result_dir() {
  local key="$1" seed="$2" suffix="$3"
  if [[ "${seed}" -eq 1 ]] && seed1_dir "${key}" "${suffix}"; then
    return
  fi
  echo "${RESULT_ROOT}/${key}/seed${seed}/${suffix}"
}

generate_subset() {
  local model_path="$1" seed="$2" subset="$3" output_dir="$4" devices="$5" log_file="$6"
  local expected actual
  expected="$(expected_count "${subset}")"
  actual="$(wav_count "${output_dir}")"
  if [[ "${actual}" -eq "${expected}" ]]; then
    echo "Generation complete: ${output_dir} (${actual}/${expected})"
    return
  fi

  QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
  MODEL_PATH="${model_path}" \
  PYTHON="${TTS_PYTHON}" \
  EVAL_PYTHON="${EVAL_PYTHON}" \
  SUBSET="${subset}" \
  OUTPUT_DIR="${output_dir}" \
  DEVICES="${devices}" \
  OVERWRITE=1 \
  STAGE=generate \
  RUN_SIM=0 \
  bash recipe/qwen3_tts/run_seedtts_benchmark.sh --seed "${seed}" >"${log_file}" 2>&1

  actual="$(wav_count "${output_dir}")"
  [[ "${actual}" -eq "${expected}" ]] || {
    echo "Generation incomplete: ${output_dir} (${actual}/${expected})" >&2
    return 1
  }
}

score_subset() {
  local subset="$1" output_dir="$2" log_file="$3"
  if [[ -f "${output_dir}/official_wer.txt" ]] && tail -n 1 "${output_dir}/official_wer.txt" | grep -q '^WER:'; then
    echo "Scoring complete: ${output_dir}"
    return
  fi
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1 \
  EVAL_PYTHON="${EVAL_PYTHON}" \
  NUM_JOBS=8 \
  GPU_DEVICES=0,1,2,3 \
  bash scripts/run_seedtts_official_wer.sh \
    "${subset}" "${output_dir}/wav_res" "${output_dir}/official_wer.txt" >"${log_file}" 2>&1
}

for index in "${!MODEL_KEYS[@]}"; do
  key="${MODEL_KEYS[$index]}"
  model_path="${MODEL_PATHS[$index]}"
  [[ -f "${model_path}/model.safetensors" ]] || {
    echo "Missing model checkpoint: ${model_path}/model.safetensors" >&2
    exit 1
  }

  for seed in 1 2 3; do
    zh_dir="$(result_dir "${key}" "${seed}" zh_meta)"
    en_dir="$(result_dir "${key}" "${seed}" en_meta)"
    hard_dir="$(result_dir "${key}" "${seed}" zh_hardcase)"

    generate_subset "${model_path}" "${seed}" zh/meta.lst "${zh_dir}" 0,1 \
      "${LOG_DIR}/${key}_seed${seed}_zh_meta_generate.log" &
    zh_pid=$!
    generate_subset "${model_path}" "${seed}" en/meta.lst "${en_dir}" 2 \
      "${LOG_DIR}/${key}_seed${seed}_en_meta_generate.log" &
    en_pid=$!
    generate_subset "${model_path}" "${seed}" zh/hardcase.lst "${hard_dir}" 3 \
      "${LOG_DIR}/${key}_seed${seed}_zh_hardcase_generate.log" &
    hard_pid=$!

    failed=0
    for pid in "${zh_pid}" "${en_pid}" "${hard_pid}"; do
      wait "${pid}" || failed=1
    done
    [[ "${failed}" -eq 0 ]] || {
      echo "Generation failed for ${key}, seed ${seed}; inspect ${LOG_DIR}" >&2
      exit 1
    }

    score_subset zh/meta.lst "${zh_dir}" "${LOG_DIR}/${key}_seed${seed}_zh_meta_wer.log"
    score_subset en/meta.lst "${en_dir}" "${LOG_DIR}/${key}_seed${seed}_en_meta_wer.log"
    score_subset zh/hardcase.lst "${hard_dir}" "${LOG_DIR}/${key}_seed${seed}_zh_hardcase_wer.log"
  done
done

aggregate_args=()
for index in "${!MODEL_KEYS[@]}"; do
  key="${MODEL_KEYS[$index]}"
  label="${MODEL_LABELS[$index]}"
  for seed in 1 2 3; do
    for spec in 'zh/meta:zh_meta' 'en/meta:en_meta' 'zh/hardcase:zh_hardcase'; do
      dataset="${spec%%:*}"
      suffix="${spec##*:}"
      output_dir="$(result_dir "${key}" "${seed}" "${suffix}")"
      aggregate_args+=(--result "${label}" "${seed}" "${dataset}" "${output_dir}/official_wer.txt")
    done
  done
done

"${EVAL_PYTHON}" scripts/aggregate_seedtts_repeats.py \
  "${aggregate_args[@]}" --output-prefix "${TABLE_PREFIX}"
