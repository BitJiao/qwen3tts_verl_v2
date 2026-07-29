#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

PYTHON="${PYTHON:-/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"
LINEAR_MODEL="${VERL_ROOT}/checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_pinyin_tone3_from_base_4gpu_full/global_step_1000"
TRAIN_JSONL="${TRAIN_JSONL:-${VERL_ROOT}/data/alignment_train_hard4000_curated2000_seed20260729.jsonl}"
VALIDATION="${VERL_ROOT}/results/reset_detector_validation_seed20260729/summary.json"
LOG="${LOG:-${VERL_ROOT}/logs/alignment_reward_pbc2000_experiment_queue.log}"
POLL_SECONDS="${POLL_SECONDS:-60}"
DEVICES="${DEVICES:-0,1,2,3}"
TRAIN_STEPS="${TRAIN_STEPS:-1500}"
TEMPORAL_WEIGHT="${TEMPORAL_WEIGHT:-0.25}"
TEMPORAL_WEIGHT_TAG="${TEMPORAL_WEIGHT/./}"

STRUCTURED_NAME="${STRUCTURED_NAME:-structured_sdi_pbc2000_from_linear_tone3_seed1}"
STRUCTURED_MODEL="${STRUCTURED_MODEL:-${LINEAR_MODEL}}"
STRUCTURED_STEPS="${STRUCTURED_STEPS:-${TRAIN_STEPS}}"
ALIGN_GRPO_NAME="${ALIGN_GRPO_NAME:-alignment_resetw025_pbc2000_from_linear_tone3_seed1}"
ALIGN_GSPO_NAME="${ALIGN_GSPO_NAME:-alignment_resetw025_pbc2000_from_linear_tone3_seed1}"
TEMPORAL_NAME="${TEMPORAL_NAME:-temporal_coverage_tw${TEMPORAL_WEIGHT_TAG}_pbc2000_from_linear_tone3_seed1}"
STRUCTURED_DIR="${VERL_ROOT}/checkpoints/qwen3_tts_grpo_${STRUCTURED_NAME}"
ALIGN_GRPO_DIR="${VERL_ROOT}/checkpoints/qwen3_tts_grpo_${ALIGN_GRPO_NAME}"
ALIGN_GSPO_DIR="${VERL_ROOT}/checkpoints/qwen3_tts_gspo_${ALIGN_GSPO_NAME}"
TEMPORAL_DIR="${VERL_ROOT}/checkpoints/qwen3_tts_grpo_${TEMPORAL_NAME}"
mkdir -p logs checkpoints results

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${LOG}"
}

trainer_running() {
  local output_fragment="$1"
  pgrep -f -- "recipe.qwen3_tts.grpo_trainer.*${output_fragment}" >/dev/null
}

wait_for_training() {
  local output_dir="$1"
  local checkpoint="${output_dir}/final/model.safetensors"
  while [[ ! -f "${checkpoint}" ]]; do
    if ! trainer_running "$(basename "${output_dir}")"; then
      log "training exited before the final checkpoint: ${output_dir}"
      return 1
    fi
    log "waiting for training: ${output_dir}"
    sleep "${POLL_SECONDS}"
  done
  while trainer_running "$(basename "${output_dir}")"; do
    log "checkpoint exists; waiting for trainer shutdown: ${output_dir}"
    sleep "${POLL_SECONDS}"
  done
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
  local algorithm="$1" name="$2" repeat_weight="$3" output_dir="$4"
  local model_path="${5:-${LINEAR_MODEL}}" train_steps="${6:-${TRAIN_STEPS}}"
  if [[ -f "${output_dir}/final/model.safetensors" ]]; then
    log "training already complete: ${output_dir}"
    return
  fi
  if [[ -e "${output_dir}" ]]; then
    if trainer_running "$(basename "${output_dir}")"; then
      wait_for_training "${output_dir}"
      return
    fi
    log "refusing to overwrite incomplete output: ${output_dir}"
    return 1
  fi
  local train_log="${VERL_ROOT}/logs/${algorithm}_${name}.log"
  log "starting ${algorithm} ${name}, repeat_weight=${repeat_weight}"
  env \
    MODEL_PATH="${model_path}" TRAIN_JSONL="${TRAIN_JSONL}" \
    OUTPUT_DIR="${output_dir}" LOG="${train_log}" ALGORITHM="${algorithm}" \
    REWARD_FN=recipe.qwen3_tts.tone_per_reward:compute_score \
    REWARD_ASR_BACKEND=qwen3_asr ASR_MODEL_PATH=/opt/data/private/jsj/Qwen3-ASR-1.7B \
    ASR_LANGUAGE=Chinese ASR_BATCH_SIZE=8 \
    TONE_REWARD_MODE=structured TONE_DELETION_WEIGHT=1.5 TONE_INSERTION_WEIGHT=1.5 \
    TONE_REPEAT_WEIGHT="${repeat_weight}" TONE_DURATION_WEIGHT=0.1 \
    TONE_DURATION_TOLERANCE=0.2 TONE_POSTERIOR_TIE_WEIGHT=0.25 \
    TONE_RESET_PENALTY=0.75 TONE_RESET_MIN_GAIN=0.25 \
    TONE_RESET_MIN_MATCHES=2 TONE_MAX_RESETS=2 \
    GROUP_SIZE=8 PROMPT_BATCH_SIZE=4 MAX_STEPS="${train_steps}" SAVE_FREQ=200 \
    LR=1e-7 POLICY_EPOCHS=1 POLICY_MINIBATCHES=1 CLIP_RATIO=0.2 \
    CLIP_RATIO_LOW=0.2 CLIP_RATIO_HIGH=0.2 KL_COEF=0.01 \
    MAX_NEW_TOKENS=1024 TEMPERATURE=0.9 TOP_K=50 TOP_P=1.0 \
    ROLLOUT_DEVICES="${DEVICES}" RAY_NUM_WORKERS=4 \
    bash scripts/run_zh_hardcase_qwen3asr_grpo.sh --shuffle --seed 1
  [[ -f "${output_dir}/final/model.safetensors" ]]
}

run_temporal_training() {
  if [[ -f "${TEMPORAL_DIR}/final/model.safetensors" ]]; then
    log "training already complete: ${TEMPORAL_DIR}"
    return
  fi
  if [[ -e "${TEMPORAL_DIR}" ]]; then
    if trainer_running "$(basename "${TEMPORAL_DIR}")"; then
      wait_for_training "${TEMPORAL_DIR}"
      return
    fi
    log "refusing to overwrite incomplete output: ${TEMPORAL_DIR}"
    return 1
  fi
  log "starting grpo ${TEMPORAL_NAME}, temporal_weight=${TEMPORAL_WEIGHT}"
  env \
    MODEL_PATH="${LINEAR_MODEL}" TRAIN_JSONL="${TRAIN_JSONL}" \
    OUTPUT_DIR="${TEMPORAL_DIR}" LOG="${VERL_ROOT}/logs/grpo_${TEMPORAL_NAME}.log" \
    ALGORITHM=grpo REWARD_FN=recipe.qwen3_tts.temporal_coverage_reward:compute_score \
    REWARD_ASR_BACKEND=qwen3_asr ASR_MODEL_PATH=/opt/data/private/jsj/Qwen3-ASR-1.7B \
    ASR_LANGUAGE=Chinese ASR_BATCH_SIZE=8 \
    ASR_FORCED_ALIGNER_PATH=/opt/data/private/jsj/Qwen3-ForcedAligner-0.6B \
    ASR_FORCED_ALIGNER_DEVICE=cpu ASR_FORCED_ALIGNER_DTYPE=fp32 \
    ASR_FORCED_ALIGNER_ATTN_IMPLEMENTATION=eager \
    TEMPORAL_TOKEN_REWARDS=1 TEMPORAL_REWARD_WEIGHT="${TEMPORAL_WEIGHT}" \
    TONE_DELETION_WEIGHT=1.5 TONE_INSERTION_WEIGHT=1.5 \
    TONE_DURATION_WEIGHT=0.1 TONE_DURATION_TOLERANCE=0.2 \
    TONE_POSTERIOR_TIE_WEIGHT=0.25 \
    GROUP_SIZE=8 PROMPT_BATCH_SIZE=4 MAX_STEPS="${TRAIN_STEPS}" SAVE_FREQ=200 \
    LR=1e-7 POLICY_EPOCHS=1 POLICY_MINIBATCHES=1 CLIP_RATIO=0.2 \
    CLIP_RATIO_LOW=0.2 CLIP_RATIO_HIGH=0.2 KL_COEF=0.01 \
    MAX_NEW_TOKENS=1024 TEMPERATURE=0.9 TOP_K=50 TOP_P=1.0 \
    ROLLOUT_DEVICES="${DEVICES}" RAY_NUM_WORKERS=4 \
    bash scripts/run_zh_hardcase_qwen3asr_grpo.sh --shuffle --seed 1
  [[ -f "${TEMPORAL_DIR}/final/model.safetensors" ]]
}

run_training grpo "${STRUCTURED_NAME}" 0.0 "${STRUCTURED_DIR}" \
  "${STRUCTURED_MODEL}" "${STRUCTURED_STEPS}"
evaluate_condition "grpo_${STRUCTURED_NAME}" "${STRUCTURED_DIR}/final"

run_temporal_training
evaluate_condition "grpo_${TEMPORAL_NAME}" "${TEMPORAL_DIR}/final"

"${EVAL_PYTHON}" - "${VALIDATION}" <<'PY'
import json, sys
row = json.load(open(sys.argv[1], encoding="utf-8"))["test"]
assert row["precision"] >= 0.95 and row["recall"] >= 0.80, row
PY
log "reset detector gate passed"

run_training grpo "${ALIGN_GRPO_NAME}" 0.25 "${ALIGN_GRPO_DIR}"
evaluate_condition "grpo_${ALIGN_GRPO_NAME}" "${ALIGN_GRPO_DIR}/final"

run_training gspo "${ALIGN_GSPO_NAME}" 0.25 "${ALIGN_GSPO_DIR}"
evaluate_condition "gspo_${ALIGN_GSPO_NAME}" "${ALIGN_GSPO_DIR}/final"

log "starting alignment-aware GRPO + ACI rho=3 ablation"
bash scripts/run_alignment_aci_ablation.sh "${ALIGN_GRPO_DIR}/final" \
  "grpo_${ALIGN_GRPO_NAME}"

comparison_args=()
for spec in \
  "Base:zh/meta:${VERL_ROOT}/results/seedtts_base_zh_meta/official_wer.txt" \
  "Base:zh/hard:${VERL_ROOT}/results/seedtts_base_zh_hardcase/official_wer.txt" \
  "Linear-Tone3:zh/meta:${VERL_ROOT}/results/seedtts_pinyin_tone3_from_base_zh_meta/official_wer.txt" \
  "Linear-Tone3:zh/hard:${VERL_ROOT}/results/seedtts_pinyin_tone3_from_base_zh_hardcase/official_wer.txt" \
  "Structured-GRPO:zh/meta:${VERL_ROOT}/results/seedtts_grpo_${STRUCTURED_NAME}_zh_meta/official_wer.txt" \
  "Structured-GRPO:zh/hard:${VERL_ROOT}/results/seedtts_grpo_${STRUCTURED_NAME}_zh_hardcase/official_wer.txt" \
  "Temporal-Coverage-GRPO:zh/meta:${VERL_ROOT}/results/seedtts_grpo_${TEMPORAL_NAME}_zh_meta/official_wer.txt" \
  "Temporal-Coverage-GRPO:zh/hard:${VERL_ROOT}/results/seedtts_grpo_${TEMPORAL_NAME}_zh_hardcase/official_wer.txt" \
  "Alignment-GRPO:zh/meta:${VERL_ROOT}/results/seedtts_grpo_${ALIGN_GRPO_NAME}_zh_meta/official_wer.txt" \
  "Alignment-GRPO:zh/hard:${VERL_ROOT}/results/seedtts_grpo_${ALIGN_GRPO_NAME}_zh_hardcase/official_wer.txt" \
  "Alignment-GSPO:zh/meta:${VERL_ROOT}/results/seedtts_gspo_${ALIGN_GSPO_NAME}_zh_meta/official_wer.txt" \
  "Alignment-GSPO:zh/hard:${VERL_ROOT}/results/seedtts_gspo_${ALIGN_GSPO_NAME}_zh_hardcase/official_wer.txt" \
  "Alignment-GRPO+ACI:zh/meta:${VERL_ROOT}/results/seedtts_grpo_${ALIGN_GRPO_NAME}_aci_top3_rho3_zh_meta/official_wer.txt" \
  "Alignment-GRPO+ACI:zh/hard:${VERL_ROOT}/results/seedtts_grpo_${ALIGN_GRPO_NAME}_aci_top3_rho3_zh_hardcase/official_wer.txt"; do
  IFS=: read -r model dataset path <<<"${spec}"
  comparison_args+=(--result "${model}" "${dataset}" "${path}")
done
"${EVAL_PYTHON}" scripts/evaluate_seedtts_pinyin_tone_er.py \
  "${comparison_args[@]}" \
  --output-csv results/alignment_reward_pbc2000_seedtts_comparison.csv \
  --output-md results/alignment_reward_pbc2000_seedtts_comparison.md \
  >logs/alignment_reward_pbc2000_seedtts_comparison.log 2>&1
log "alignment reward experiment queue complete"
