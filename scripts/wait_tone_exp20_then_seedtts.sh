#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

CHECKPOINT="${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_tone_exp20_from_base/global_step_1000/model.safetensors"
OUTPUT_FRAGMENT="qwen3_tts_grpo_hardcase_tone_exp20_from_base"
LOG="${VERL_ROOT}/logs/tone_exp20_then_seedtts.log"
POLL_SECONDS="${POLL_SECONDS:-60}"
mkdir -p logs results

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${LOG}"
}

while [[ ! -f "${CHECKPOINT}" ]]; do
  log "waiting for tone_exp20 global_step_1000"
  sleep "${POLL_SECONDS}"
done

while pgrep -f -- "recipe.qwen3_tts.grpo_trainer.*${OUTPUT_FRAGMENT}" >/dev/null; do
  log "checkpoint exists; waiting for trainer shutdown"
  sleep "${POLL_SECONDS}"
done

log "starting tone_exp20 Seed-TTS zh/meta and zh/hard evaluation"
TONE_CONDITIONS=tone_exp20 \
DEVICES="${DEVICES:-0,1,3}" \
SCORE_DEVICES="${SCORE_DEVICES:-0,1,3}" \
TABLE_MD="${VERL_ROOT}/results/tone_exp20_seedtts.md" \
TABLE_CSV="${VERL_ROOT}/results/tone_exp20_seedtts.csv" \
bash scripts/evaluate_tone_reward_ablation.sh >>"${LOG}" 2>&1
log "tone_exp20 Seed-TTS evaluation complete"
