#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

QWEN3_TTS_REPO="${QWEN3_TTS_REPO:-/opt/data/private/jsj/Qwen3-TTS-main}"
TTS_PYTHON="${TTS_PYTHON:-${QWEN3_TTS_REPO}/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"
DEVICES="${DEVICES:-0,1,2,3}"
SCORE_DEVICES="${SCORE_DEVICES:-0,1,2,3}"
TABLE_MD="${TABLE_MD:-${VERL_ROOT}/results/tone_reward_ablation.md}"
TABLE_CSV="${TABLE_CSV:-${VERL_ROOT}/results/tone_reward_ablation.csv}"

IFS=', ' read -r -a NAMES <<< "${TONE_CONDITIONS:-tone_exp20,tone_posterior,tone_structured}"
LABELS=()
for name in "${NAMES[@]}"; do
  case "${name}" in
    tone_exp20) LABELS+=("Tone exp20") ;;
    tone_posterior) LABELS+=("Tone posterior") ;;
    tone_structured) LABELS+=("Tone structured") ;;
    *) echo "Unknown tone reward condition: ${name}" >&2; exit 2 ;;
  esac
done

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
  local model_path="$1" subset="$2" output_dir="$3" log_file="$4"
  local expected actual
  expected="$(expected_count "${subset}")"
  actual="$(wav_count "${output_dir}")"
  if [[ "${actual}" -eq "${expected}" ]]; then
    echo "Generation already complete: ${output_dir} (${actual}/${expected})"
    return
  fi

  QWEN3_TTS_REPO="${QWEN3_TTS_REPO}" \
  MODEL_PATH="${model_path}" \
  PYTHON="${TTS_PYTHON}" \
  EVAL_PYTHON="${EVAL_PYTHON}" \
  SUBSET="${subset}" \
  OUTPUT_DIR="${output_dir}" \
  DEVICES="${DEVICES}" \
  OVERWRITE=1 \
  STAGE=generate \
  bash recipe/qwen3_tts/run_seedtts_benchmark.sh >"${log_file}" 2>&1

  actual="$(wav_count "${output_dir}")"
  [[ "${actual}" -eq "${expected}" ]] || {
    echo "Generation incomplete: ${output_dir} (${actual}/${expected})" >&2
    return 1
  }
}

score_subset() {
  local subset="$1" output_dir="$2" log_file="$3"
  if [[ -f "${output_dir}/official_wer.txt" ]] && tail -n 1 "${output_dir}/official_wer.txt" | grep -q '^WER:'; then
    return
  fi
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1 \
  EVAL_PYTHON="${EVAL_PYTHON}" \
  NUM_JOBS=4 \
  GPU_DEVICES="${SCORE_DEVICES}" \
  bash scripts/run_seedtts_official_wer.sh \
    "${subset}" "${output_dir}/wav_res" "${output_dir}/official_wer.txt" >"${log_file}" 2>&1
}

mkdir -p logs results
for index in "${!NAMES[@]}"; do
  name="${NAMES[$index]}"
  checkpoint="${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_${name}_from_base/global_step_1000"
  [[ -f "${checkpoint}/model.safetensors" ]] || {
    echo "Missing final checkpoint: ${checkpoint}" >&2
    exit 1
  }

  for spec in 'zh/meta.lst:zh_meta' 'zh/hardcase.lst:zh_hardcase'; do
    subset="${spec%%:*}"
    suffix="${spec##*:}"
    output_dir="${VERL_ROOT}/results/seedtts_${name}_${suffix}"
    generate_subset "${checkpoint}" "${subset}" "${output_dir}" "logs/seedtts_${name}_${suffix}_generate.log"
    score_subset "${subset}" "${output_dir}" "logs/seedtts_${name}_${suffix}_wer.log"
  done
done

args=(
  --result Base zh/meta results/seedtts_base_zh_meta/official_wer.txt
  --result Base zh/hard results/seedtts_base_zh_hardcase/official_wer.txt
  --result 'Linear Tone3-PER' zh/meta results/seedtts_pinyin_tone3_from_base_zh_meta/official_wer.txt
  --result 'Linear Tone3-PER' zh/hard results/seedtts_pinyin_tone3_from_base_zh_hardcase/official_wer.txt
)
for index in "${!NAMES[@]}"; do
  name="${NAMES[$index]}"
  label="${LABELS[$index]}"
  args+=(--result "${label}" zh/meta "results/seedtts_${name}_zh_meta/official_wer.txt")
  args+=(--result "${label}" zh/hard "results/seedtts_${name}_zh_hardcase/official_wer.txt")
done
args+=(--output-md "${TABLE_MD}" --output-csv "${TABLE_CSV}")
"${EVAL_PYTHON}" scripts/evaluate_seedtts_pinyin_tone_er.py "${args[@]}"
cat "${TABLE_MD}"
