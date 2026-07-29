#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

EVAL_SESSION="${EVAL_SESSION:-step400_eval_then_bugfix}"
EVAL_TABLE="${EVAL_TABLE:-${VERL_ROOT}/results/seedtts_base_vs_grpo_vs_pinyin_step400.md}"
SFT_DATA="${SFT_DATA:-/opt/data/private/jsj/Qwen3-TTS-main/data/minds14_qwen3tts/zh-CN_with_codes.jsonl}"
SFT_MODEL="${SFT_MODEL:-/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base}"
SFT_OUTPUT="${SFT_OUTPUT:-${VERL_ROOT}/checkpoints/qwen3-tts-sft/minds14_zh_8sample_4gpu_20260722}"
SFT_LOG="${SFT_LOG:-${VERL_ROOT}/logs/sft_minds14_zh_8sample_4gpu_20260722.log}"
FINAL_REPORT="${FINAL_REPORT:-${VERL_ROOT}/results/step400_eval_then_sft_report.txt}"

mkdir -p logs results "$(dirname -- "${SFT_OUTPUT}")"

while [[ ! -s "${EVAL_TABLE}" ]]; do
  sleep 1
done

# The already-running evaluation shell predates the stop-after-eval guard and
# would otherwise launch another GRPO job immediately after writing the table.
if tmux has-session -t "${EVAL_SESSION}" 2>/dev/null; then
  tmux send-keys -t "${EVAL_SESSION}:0.0" C-c
fi
for _ in $(seq 1 60); do
  tmux has-session -t "${EVAL_SESSION}" 2>/dev/null || break
  sleep 1
done

start_time="$(date '+%F %T %Z')"
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_PATH="${SFT_MODEL}" \
QWEN3_TTS_REPO=/opt/data/private/jsj/Qwen3-TTS-main \
VENV_DIR=/opt/data/private/jsj/Qwen3-TTS-main/.venv \
TRAIN_JSONL="${SFT_DATA}" \
PROJECT_NAME=qwen3-tts-sft \
EXPERIMENT_NAME=minds14_zh_8sample_4gpu_20260722 \
N_GPUS_PER_NODE=4 \
TRAIN_BATCH_SIZE=4 \
MICRO_BATCH_SIZE_PER_GPU=1 \
TOTAL_EPOCHS=1 \
SAVE_FREQ=after_each_epoch \
bash recipe/qwen3_tts/run_qwen3_tts_sft_fsdp.sh \
  trainer.default_local_dir="${SFT_OUTPUT}" \
  trainer.resume_mode=disable \
  >"${SFT_LOG}" 2>&1
sft_status=$?
end_time="$(date '+%F %T %Z')"

{
  cat "${EVAL_TABLE}"
  printf '\nSFT status: %s\n' "$([[ "${sft_status}" -eq 0 ]] && printf SUCCESS || printf FAILED)"
  printf 'SFT data: %s\n' "${SFT_DATA}"
  printf 'SFT model init: %s\n' "${SFT_MODEL}"
  printf 'SFT GPUs: 0,1,2,3\n'
  printf 'SFT epochs: 1\n'
  printf 'SFT started: %s\n' "${start_time}"
  printf 'SFT finished: %s\n' "${end_time}"
  printf 'SFT checkpoint: %s\n' "${SFT_OUTPUT}"
  printf 'SFT log: %s\n' "${SFT_LOG}"
} >"${FINAL_REPORT}"

cat "${FINAL_REPORT}"
exit "${sft_status}"
