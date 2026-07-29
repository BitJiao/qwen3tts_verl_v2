#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

QUEUE_LOG="${QUEUE_LOG:-${VERL_ROOT}/logs/fixed_character_grpo_and_3seed_eval_queue.log}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_character_fixed_from_base_4gpu_full}"
TRAIN_LOG="${TRAIN_LOG:-${VERL_ROOT}/logs/grpo_hardcase_qwen3asr_character_fixed_from_base_full.log}"
POLL_SECONDS="${POLL_SECONDS:-60}"
WAIT_SESSIONS="${WAIT_SESSIONS:-tone_reward_ablation,aci_calibration,phase0_locked_test}"
mkdir -p logs checkpoints results

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${QUEUE_LOG}"
}

IFS=',' read -r -a wait_sessions <<<"${WAIT_SESSIONS}"
for session in "${wait_sessions[@]}"; do
  while tmux has-session -t "${session}" 2>/dev/null; do
    log "waiting for tmux session ${session}"
    sleep "${POLL_SECONDS}"
  done
done

if [[ ! -f "${TRAIN_OUTPUT_DIR}/final/model.safetensors" ]]; then
  [[ ! -e "${TRAIN_OUTPUT_DIR}" ]] || {
    log "refusing to overwrite incomplete training output: ${TRAIN_OUTPUT_DIR}"
    exit 1
  }
  log "starting fixed-code Character-WER GRPO"
  MODEL_PATH=/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base \
  TRAIN_JSONL=/opt/data/private/jsj/zh_hardcase_augmented_x10.grpo.jsonl \
  OUTPUT_DIR="${TRAIN_OUTPUT_DIR}" \
  LOG="${TRAIN_LOG}" \
  ALGORITHM=grpo \
  REWARD_FN=recipe.qwen3_tts.combined_reward:compute_score \
  REWARD_ASR_BACKEND=qwen3_asr \
  ASR_MODEL_PATH=/opt/data/private/jsj/Qwen3-ASR-1.7B \
  ASR_LANGUAGE=Chinese \
  ASR_BATCH_SIZE=8 \
  REWARD_WER_WEIGHT=1.0 \
  REWARD_PINYIN_WEIGHT=0.0 \
  REWARD_SIM_WEIGHT=0.0 \
  REWARD_JUDGE_WEIGHT=0.0 \
  REWARD_DURATION_WEIGHT=0.0 \
  ROLLOUT_DEVICES=0,1,2,3 \
  RAY_NUM_WORKERS=4 \
  RAY_REWARD_ON_WORKER=1 \
  GROUP_SIZE=8 \
  PROMPT_BATCH_SIZE=4 \
  NUM_EPOCHS=1 \
  MAX_STEPS=-1 \
  SAVE_FREQ=200 \
  LR=1e-7 \
  POLICY_EPOCHS=1 \
  POLICY_MINIBATCHES=1 \
  CLIP_RATIO=0.2 \
  KL_COEF=0.01 \
  SUB_TALKER_LOSS_COEF=0.3 \
  MAX_NEW_TOKENS=1024 \
  bash scripts/run_zh_hardcase_qwen3asr_grpo.sh --seed 1
  [[ -f "${TRAIN_OUTPUT_DIR}/final/model.safetensors" ]] || {
    log "training ended without final checkpoint"
    exit 1
  }
else
  log "fixed Character GRPO final checkpoint already exists; skipping training"
fi

log "starting five-model Seed-TTS evaluation over seeds 1,2,3"
CHARACTER_CHECKPOINT="${TRAIN_OUTPUT_DIR}/final" \
  bash scripts/evaluate_seedtts_five_models_3seeds.sh >>"${QUEUE_LOG}" 2>&1
log "training and three-seed Seed-TTS evaluation complete"
