#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

PYTHON="${PYTHON:-/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"
ACI_GPU="${ACI_GPU:-2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
EXPECTED=32
BASE_DIR="${VERL_ROOT}/phase1_aci/runs"
LOG_DIR="${VERL_ROOT}/logs/aci_calibration"
mkdir -p "${BASE_DIR}" "${LOG_DIR}"

run_condition() {
  local name="$1" strategy="$2" heads="$3" rho="$4" ensemble="$5"
  local output_dir="${BASE_DIR}/${name}"
  local log_file="${LOG_DIR}/${name}.log"
  local completed=0
  if [[ -f "${output_dir}/samples.jsonl" ]]; then
    completed="$(wc -l < "${output_dir}/samples.jsonl")"
  fi
  if [[ "${completed}" -eq "${EXPECTED}" ]]; then
    echo "generation complete: ${name} (${completed}/${EXPECTED})"
  else
    echo "starting generation: ${name} (${completed}/${EXPECTED})"
    CUDA_VISIBLE_DEVICES="${ACI_GPU}" \
    PYTHONPATH="${VERL_ROOT}:/opt/data/private/jsj/Qwen3-TTS-main" \
    "${PYTHON}" -m phase1_aci.run_inference \
      --input phase0_attention/data/diagnostic_manifest.jsonl \
      --output_dir "${output_dir}" \
      --device cuda:0 --split calibration \
      --strategy "${strategy}" --selected_heads "${heads}" --rho "${rho}" \
      --ensemble "${ensemble}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" --min_free_gib 8 \
      --no-verify_parity --resume >>"${log_file}" 2>&1
  fi
}

score_condition() {
  local name="$1"
  local output_dir="${BASE_DIR}/${name}"
  local wer_log="${LOG_DIR}/${name}.wer.log"
  if [[ ! -f "${output_dir}/official_wer.txt" ]] || ! tail -n 1 "${output_dir}/official_wer.txt" | grep -q '^WER:'; then
    NUM_JOBS=1 GPU_DEVICES="${ACI_GPU}" \
      bash phase0_attention/run_official_wer.sh \
        "${output_dir}/meta.lst" "${output_dir}/audio" zh "${output_dir}/official_wer.txt" \
        >"${wer_log}" 2>&1
  fi
  PYTHONPATH="${VERL_ROOT}" "${PYTHON}" -m phase0_attention.label_run \
    --samples "${output_dir}/samples.jsonl" \
    --official_wer "${output_dir}/official_wer.txt" \
    --output "${output_dir}/evaluated_samples.jsonl" >>"${wer_log}" 2>&1
}

NAMES=(
  dp_top1_rho1 dp_top1_rho2 dp_top1_rho3
  dp_top3_rho1 dp_top3_rho2 dp_top3_rho3
  argmax_top1_rho2 argmax_top3_rho2 dp_top3_paper_rho
)
STRATEGIES=(dp dp dp dp dp dp argmax argmax dp)
HEADS=(
  3:0 3:0 3:0
  3:0,3:1,3:13 3:0,3:1,3:13 3:0,3:1,3:13
  3:0 3:0,3:1,3:13 3:0,3:1,3:13
)
RHOS=(1 2 3 1 2 3 2 2 paper)
ENSEMBLES=(
  independent independent independent
  median median median
  independent median median
)

for index in "${!NAMES[@]}"; do
  run_condition "${NAMES[$index]}" "${STRATEGIES[$index]}" "${HEADS[$index]}" "${RHOS[$index]}" "${ENSEMBLES[$index]}"
done
for name in "${NAMES[@]}"; do
  score_condition "${name}"
done

echo "ACI calibration generation and content evaluation complete"
