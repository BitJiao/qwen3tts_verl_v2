#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

PYTHON="${PYTHON:-/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"
LINEAR_MODEL="${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_pinyin_tone3_from_base_4gpu_full/global_step_1000"
TRAIN_JSONL="${TRAIN_JSONL:-${VERL_ROOT}/data/alignment_train_hard4000_curated2000_seed20260729.jsonl}"
AEAM_THRESHOLDS="${VERL_ROOT}/configs/aeam_soft_reward_l3_top3_dev20260727.json"
LOG="${LOG:-${VERL_ROOT}/logs/reward_ablation_v2_seed1_queue.log}"
POLL_SECONDS="${POLL_SECONDS:-60}"
DEVICES="${DEVICES:-0,1,2,3}"
TRAIN_STEPS="${TRAIN_STEPS:-1500}"

CURRENT_NAME="structured_sdi_pbc2000_from_linear_tone3_seed1"
WEIGHTED_NAME="weighted_sdi15_pbc2000_from_linear_tone3_seed1"
MINPR_NAME="min_tone3_pr_pbc2000_from_linear_tone3_seed1"
AEAM_NAME="min_tone3_pr_aeamsoft025_pbc2000_from_linear_tone3_seed1"
AEAM_SMOKE_NAME="min_tone3_pr_aeamsoft025_smoke2_pbc2000_from_linear_tone3_seed1"

mkdir -p logs checkpoints results

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${LOG}"
}

trainer_running() {
  pgrep -f -- "recipe.qwen3_tts.grpo_trainer.*$1" >/dev/null
}

wav_count() {
  local directory="$1"
  [[ -d "${directory}/wav_res" ]] || { echo 0; return; }
  find "${directory}/wav_res" -maxdepth 1 -type f -name '*.wav' | wc -l
}

evaluate_condition() {
  local name="$1" checkpoint="$2"
  local spec subset suffix expected output_dir
  for spec in 'zh/meta.lst:zh_meta:2020' 'zh/hardcase.lst:zh_hardcase:400'; do
    subset="${spec%%:*}"
    suffix="${spec#*:}"; suffix="${suffix%%:*}"
    expected="${spec##*:}"
    output_dir="${VERL_ROOT}/results/seedtts_${name}_${suffix}"
    if [[ "$(wav_count "${output_dir}")" -ne "${expected}" ]]; then
      log "generating ${name} ${subset}"
      MODEL_PATH="${checkpoint}" SUBSET="${subset}" OUTPUT_DIR="${output_dir}" \
      DEVICES="${DEVICES}" OVERWRITE=1 STAGE=generate RUN_SIM=0 \
        bash recipe/qwen3_tts/run_seedtts_benchmark.sh \
        >"${VERL_ROOT}/logs/seedtts_${name}_${suffix}_generate.log" 2>&1
    fi
    if [[ ! -f "${output_dir}/official_wer.txt" ]] || \
       ! tail -n 1 "${output_dir}/official_wer.txt" | grep -q '^WER:'; then
      log "official ASR ${name} ${subset}"
      NUM_JOBS=4 GPU_DEVICES="${DEVICES}" bash scripts/run_seedtts_official_wer.sh \
        "${VERL_ROOT}/data/seed-tts-eval/${subset}" "${output_dir}/wav_res" \
        "${output_dir}/official_wer.txt" \
        >"${VERL_ROOT}/logs/seedtts_${name}_${suffix}_wer.log" 2>&1
    fi
    PYTHONPATH="${VERL_ROOT}" "${EVAL_PYTHON}" -m phase0_attention.label_run \
      --samples "${output_dir}/manifest.jsonl" \
      --official_wer "${output_dir}/official_wer.txt" \
      --output "${output_dir}/evaluated_samples.jsonl" \
      >"${VERL_ROOT}/logs/seedtts_${name}_${suffix}_metrics.log" 2>&1
    log "evaluated ${name} ${subset}"
  done
}

run_training() {
  local name="$1" mode="$2" aeam_weight="$3" steps="$4"
  local output_dir="${VERL_ROOT}/checkpoints/qwen3_tts_grpo_${name}"
  if [[ -f "${output_dir}/final/model.safetensors" ]]; then
    log "training already complete: ${output_dir}"
    return
  fi
  if [[ -e "${output_dir}" ]]; then
    log "refusing to overwrite incomplete output: ${output_dir}"
    return 1
  fi
  log "starting ${name}: mode=${mode}, aeam_weight=${aeam_weight}, steps=${steps}"
  env \
    MODEL_PATH="${LINEAR_MODEL}" TRAIN_JSONL="${TRAIN_JSONL}" \
    OUTPUT_DIR="${output_dir}" LOG="${VERL_ROOT}/logs/grpo_${name}.log" ALGORITHM=grpo \
    REWARD_FN=recipe.qwen3_tts.tone_per_reward:compute_score \
    REWARD_ASR_BACKEND=qwen3_asr ASR_MODEL_PATH=/opt/data/private/jsj/Qwen3-ASR-1.7B \
    ASR_LANGUAGE=Chinese ASR_BATCH_SIZE=8 \
    TONE_REWARD_MODE="${mode}" TONE_DELETION_WEIGHT=1.5 TONE_INSERTION_WEIGHT=1.5 \
    TONE_REPEAT_WEIGHT=0 TONE_DURATION_WEIGHT=0 TONE_POSTERIOR_TIE_WEIGHT=0 \
    TONE_AEAM_WEIGHT="${aeam_weight}" TONE_AEAM_HEADS=3:0,3:1,3:13 \
    TONE_AEAM_THRESHOLDS="${AEAM_THRESHOLDS}" ATTN_IMPLEMENTATION=eager \
    GROUP_SIZE=8 PROMPT_BATCH_SIZE=4 MAX_STEPS="${steps}" SAVE_FREQ=200 \
    LR=1e-7 POLICY_EPOCHS=1 POLICY_MINIBATCHES=1 CLIP_RATIO=0.2 \
    CLIP_RATIO_LOW=0.2 CLIP_RATIO_HIGH=0.2 KL_COEF=0.01 \
    MAX_NEW_TOKENS=1024 TEMPERATURE=0.9 TOP_K=50 TOP_P=1.0 \
    ROLLOUT_DEVICES="${DEVICES}" RAY_NUM_WORKERS=4 \
    bash scripts/run_zh_hardcase_qwen3asr_grpo.sh --shuffle --seed 1
  [[ -f "${output_dir}/final/model.safetensors" ]]
}

CURRENT_DIR="${VERL_ROOT}/checkpoints/qwen3_tts_grpo_${CURRENT_NAME}"
while [[ ! -f "${CURRENT_DIR}/final/model.safetensors" ]]; do
  if ! trainer_running "${CURRENT_NAME}" && \
     ! tmux has-session -t alignment_reward_pbc2000_queue 2>/dev/null; then
    log "active structured run exited without a final checkpoint"
    exit 1
  fi
  log "waiting for active structured run"
  sleep "${POLL_SECONDS}"
done
while tmux has-session -t alignment_reward_pbc2000_queue 2>/dev/null; do
  log "waiting for legacy queue to finish current evaluation and stop at superseded branch"
  sleep "${POLL_SECONDS}"
done
evaluate_condition "grpo_${CURRENT_NAME}" "${CURRENT_DIR}/final"

run_training "${WEIGHTED_NAME}" structured 0 "${TRAIN_STEPS}"
evaluate_condition "grpo_${WEIGHTED_NAME}" \
  "${VERL_ROOT}/checkpoints/qwen3_tts_grpo_${WEIGHTED_NAME}/final"

run_training "${MINPR_NAME}" min_pr 0 "${TRAIN_STEPS}"
evaluate_condition "grpo_${MINPR_NAME}" \
  "${VERL_ROOT}/checkpoints/qwen3_tts_grpo_${MINPR_NAME}/final"

run_training "${AEAM_SMOKE_NAME}" min_pr 0.25 2
log "AEAM batch capture and reward smoke test passed"
run_training "${AEAM_NAME}" min_pr 0.25 "${TRAIN_STEPS}"
evaluate_condition "grpo_${AEAM_NAME}" \
  "${VERL_ROOT}/checkpoints/qwen3_tts_grpo_${AEAM_NAME}/final"

log "starting paired fixed ACI ablation: none versus top3 median DP rho=3"
bash scripts/run_alignment_aci_ablation.sh \
  "${VERL_ROOT}/checkpoints/qwen3_tts_grpo_${AEAM_NAME}/final" \
  "grpo_${AEAM_NAME}"

comparison_args=()
for spec in \
  "Current-structured:zh/meta:${VERL_ROOT}/results/seedtts_grpo_${CURRENT_NAME}_zh_meta/official_wer.txt" \
  "Current-structured:zh/hard:${VERL_ROOT}/results/seedtts_grpo_${CURRENT_NAME}_zh_hardcase/official_wer.txt" \
  "Weighted-SDI:zh/meta:${VERL_ROOT}/results/seedtts_grpo_${WEIGHTED_NAME}_zh_meta/official_wer.txt" \
  "Weighted-SDI:zh/hard:${VERL_ROOT}/results/seedtts_grpo_${WEIGHTED_NAME}_zh_hardcase/official_wer.txt" \
  "MinPR:zh/meta:${VERL_ROOT}/results/seedtts_grpo_${MINPR_NAME}_zh_meta/official_wer.txt" \
  "MinPR:zh/hard:${VERL_ROOT}/results/seedtts_grpo_${MINPR_NAME}_zh_hardcase/official_wer.txt" \
  "MinPR-AEAM:zh/meta:${VERL_ROOT}/results/seedtts_grpo_${AEAM_NAME}_zh_meta/official_wer.txt" \
  "MinPR-AEAM:zh/hard:${VERL_ROOT}/results/seedtts_grpo_${AEAM_NAME}_zh_hardcase/official_wer.txt" \
  "MinPR-AEAM-paired-none:zh/meta:${VERL_ROOT}/results/seedtts_grpo_${AEAM_NAME}_aci_none_paired_zh_meta/official_wer.txt" \
  "MinPR-AEAM-paired-none:zh/hard:${VERL_ROOT}/results/seedtts_grpo_${AEAM_NAME}_aci_none_paired_zh_hardcase/official_wer.txt" \
  "MinPR-AEAM-ACI:zh/meta:${VERL_ROOT}/results/seedtts_grpo_${AEAM_NAME}_aci_top3_rho3_zh_meta/official_wer.txt" \
  "MinPR-AEAM-ACI:zh/hard:${VERL_ROOT}/results/seedtts_grpo_${AEAM_NAME}_aci_top3_rho3_zh_hardcase/official_wer.txt"; do
  IFS=: read -r model dataset path <<<"${spec}"
  comparison_args+=(--result "${model}" "${dataset}" "${path}")
done
"${EVAL_PYTHON}" scripts/evaluate_seedtts_pinyin_tone_er.py \
  "${comparison_args[@]}" \
  --output-csv results/reward_ablation_v2_seed1_comparison.csv \
  --output-md results/reward_ablation_v2_seed1_comparison.md \
  >logs/reward_ablation_v2_seed1_comparison.log 2>&1
log "reward ablation v2 queue complete"
