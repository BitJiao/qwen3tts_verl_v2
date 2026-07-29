#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

PYTHON="${PYTHON:-/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python}"
QWEN3_ASR_OVERLAY="${QWEN3_ASR_OVERLAY:-/opt/data/private/jsj/envs/qwen3asr_overlay}"
WAIT_INTERVAL="${WAIT_INTERVAL:-60}"
GPU_MEMORY_LIMIT_MB="${GPU_MEMORY_LIMIT_MB:-1000}"
GPU_UTIL_LIMIT_PERCENT="${GPU_UTIL_LIMIT_PERCENT:-5}"
GPU_READY_CHECKS="${GPU_READY_CHECKS:-3}"
QUEUE_LOG="${QUEUE_LOG:-${VERL_ROOT}/logs/tone_reward_ablation_queue.log}"
mkdir -p logs checkpoints results
export PYTHONPATH="${VERL_ROOT}:${QWEN3_ASR_OVERLAY}${PYTHONPATH:+:${PYTHONPATH}}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${QUEUE_LOG}"
}

gpus_available() {
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits \
    | awk -F',' \
        -v memory_limit="${GPU_MEMORY_LIMIT_MB}" \
        -v util_limit="${GPU_UTIL_LIMIT_PERCENT}" \
        '{ gsub(/ /, "", $1); gsub(/ /, "", $2); if ($1 >= memory_limit || $2 >= util_limit) busy=1 } END { exit busy ? 1 : 0 }'
}

ready_checks=0
while (( ready_checks < GPU_READY_CHECKS )); do
  if gpus_available; then
    ((ready_checks += 1))
    log "GPU idle check ${ready_checks}/${GPU_READY_CHECKS} passed"
  else
    ready_checks=0
    log "waiting for all GPUs: require <${GPU_MEMORY_LIMIT_MB} MiB and <${GPU_UTIL_LIMIT_PERCENT}% utilization"
  fi
  if (( ready_checks < GPU_READY_CHECKS )); then
    sleep "${WAIT_INTERVAL}"
  fi
done

COMMON_ENV=(
  MODEL_PATH=/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base
  TRAIN_JSONL=/opt/data/private/jsj/zh_hardcase_augmented_x10.grpo.jsonl
  REWARD_FN=recipe.qwen3_tts.tone_per_reward:compute_score
  REWARD_ASR_BACKEND=qwen3_asr
  ASR_MODEL_PATH=/opt/data/private/jsj/Qwen3-ASR-1.7B
  ASR_LANGUAGE=Chinese
  ROLLOUT_DEVICES=0,1,2,3
  RAY_NUM_WORKERS=4
  ASR_BATCH_SIZE=8
  MAX_STEPS=-1
  NUM_EPOCHS=1
  SAVE_FREQ=200
)

log "running real Qwen3-ASR posterior smoke test"
env "${COMMON_ENV[@]}" "${PYTHON}" tools/smoke_tone_posterior_reward.py \
  >>"${QUEUE_LOG}" 2>&1

run_training() {
  local name="$1" mode="$2"
  local output_dir="${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_${name}_from_base"
  local train_log="${VERL_ROOT}/logs/grpo_hardcase_${name}_from_base.log"
  if [[ -f "${output_dir}/global_step_1000/model.safetensors" ]]; then
    log "${name} already complete; skipping training"
    return
  fi
  if [[ -e "${output_dir}" ]]; then
    log "refusing to overwrite incomplete output: ${output_dir}"
    return 1
  fi

  log "starting ${name} (${mode})"
  env "${COMMON_ENV[@]}" \
    TONE_REWARD_MODE="${mode}" \
    OUTPUT_DIR="${output_dir}" \
    LOG="${train_log}" \
    bash scripts/run_zh_hardcase_qwen3asr_grpo.sh --seed 1
  [[ -f "${output_dir}/global_step_1000/model.safetensors" ]] || {
    log "${name} did not produce global_step_1000"
    return 1
  }
  log "completed ${name}"
}

run_training tone_exp20 exp
run_training tone_posterior posterior
run_training tone_structured structured

log "all training runs complete; starting Seed-TTS evaluation"
bash scripts/evaluate_tone_reward_ablation.sh >>"${QUEUE_LOG}" 2>&1
log "tone reward ablation and evaluation complete"
