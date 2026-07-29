#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

PYTHON="${PYTHON:-/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python}"
PLOT_PYTHON="${PLOT_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"
ATTENTION_GPU="${ATTENTION_GPU:-2}"
ACI_SESSION="${ACI_SESSION:-aci_calibration}"
POLL_SECONDS="${POLL_SECONDS:-60}"
RUN_DIR="${VERL_ROOT}/phase0_attention/runs/base_eager_locked_test_seed20260727"
LOG="${VERL_ROOT}/logs/phase0_locked_test.log"
mkdir -p "${VERL_ROOT}/logs"

while tmux has-session -t "${ACI_SESSION}" 2>/dev/null; do
  echo "[$(date '+%F %T')] waiting for ${ACI_SESSION}" | tee -a "${LOG}"
  sleep "${POLL_SECONDS}"
done

for name in \
  dp_top1_rho1 dp_top1_rho2 dp_top1_rho3 \
  dp_top3_rho1 dp_top3_rho2 dp_top3_rho3 \
  argmax_top1_rho2 argmax_top3_rho2 dp_top3_paper_rho; do
  summary="${VERL_ROOT}/phase1_aci/runs/${name}/evaluated_samples.summary.json"
  [[ -f "${summary}" ]] || {
    echo "ACI queue ended without completed result: ${summary}" | tee -a "${LOG}" >&2
    exit 1
  }
done

echo "[$(date '+%F %T')] starting locked 568-row attention test" | tee -a "${LOG}"
CUDA_VISIBLE_DEVICES="${ATTENTION_GPU}" \
PYTHONPATH="${VERL_ROOT}:/opt/data/private/jsj/Qwen3-TTS-main" \
"${PYTHON}" -m phase0_attention.capture_attention \
  --input phase0_attention/data/diagnostic_manifest.jsonl \
  --split test --output_dir "${RUN_DIR}" --device cuda:0 \
  --selected_heads 3:0,3:1,3:13 --capture_selected_only --save_centers \
  --no-verify_hook_parity --min_free_gib 8 --resume >>"${LOG}" 2>&1

NUM_JOBS=1 GPU_DEVICES="${ATTENTION_GPU}" \
  bash phase0_attention/run_official_wer.sh \
    "${RUN_DIR}/meta.lst" "${RUN_DIR}/audio" zh "${RUN_DIR}/official_wer.txt" \
    >>"${LOG}" 2>&1

PYTHONPATH="${VERL_ROOT}" "${PYTHON}" -m phase0_attention.label_run \
  --samples "${RUN_DIR}/samples.jsonl" \
  --official_wer "${RUN_DIR}/official_wer.txt" \
  --output "${RUN_DIR}/evaluated_samples.jsonl" >>"${LOG}" 2>&1

PYTHONPATH="${VERL_ROOT}" "${PLOT_PYTHON}" -m phase0_attention.analyze_heads \
  --manifest phase0_attention/data/diagnostic_manifest.jsonl \
  --head_metrics "${RUN_DIR}/head_metrics.jsonl" \
  --evaluated_samples "${RUN_DIR}/evaluated_samples.jsonl" \
  --output_dir "${RUN_DIR}/analysis" --split test \
  --heads 3:0,3:1,3:13 --bootstrap_iterations 2000 --seed 20260727 \
  >>"${LOG}" 2>&1

echo "[$(date '+%F %T')] locked attention test and provisional-label statistics complete" | tee -a "${LOG}"
