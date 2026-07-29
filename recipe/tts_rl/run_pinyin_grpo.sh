#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="${1:?usage: $0 cosyvoice2|cosyvoice3|f5tts}"
TRAIN_JSONL="${TRAIN_JSONL:-/opt/data/private/jsj/zh_hardcase_augmented_x10.grpo.jsonl}"
PHYSICAL_GPU="${PHYSICAL_GPU:-3}"
STEPS="${STEPS:-1000}"
GROUP_SIZE="${GROUP_SIZE:-4}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/checkpoints/cross_model_pinyin_grpo}"
PYTHON="${PYTHON:-/tmp/f5tts-env/bin/python}"

export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}"
export PYTHONPATH="/opt/data/private/jsj/F5-TTS/src:/opt/data/private/jsj/CosyVoice:/opt/data/private/jsj/CosyVoice/third_party/Matcha-TTS:${PYTHONPATH:-}"
cd "${ROOT_DIR}"

common_args=(
  --train_jsonl "${TRAIN_JSONL}"
  --device cuda:0
  --asr_device_index 0
  --steps "${STEPS}"
  --group_size "${GROUP_SIZE}"
  --train_last_n_layers "${TRAIN_LAST_N_LAYERS:-4}"
  --learning_rate "${LEARNING_RATE:-1e-6}"
  --save_every "${SAVE_EVERY:-100}"
)

case "${MODEL}" in
  cosyvoice2)
    exec "${PYTHON}" recipe/tts_rl/cosyvoice_grpo.py \
      --model_dir /opt/data/private/jsj/CosyVoice/pretrained_models/CosyVoice2-0.5B \
      --output_dir "${OUTPUT_ROOT}/cosyvoice2" \
      "${common_args[@]}" \
      --top_k "${TOP_K:-25}" \
      --temperature "${TEMPERATURE:-1.0}" \
      --clip_eps "${CLIP_EPS:-0.2}"
    ;;
  cosyvoice3)
    exec "${PYTHON}" recipe/tts_rl/cosyvoice_grpo.py \
      --model_dir /opt/data/private/jsj/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B-2512 \
      --output_dir "${OUTPUT_ROOT}/cosyvoice3" \
      "${common_args[@]}" \
      --top_k "${TOP_K:-25}" \
      --temperature "${TEMPERATURE:-1.0}" \
      --clip_eps "${CLIP_EPS:-0.2}"
    ;;
  f5tts)
    exec "${PYTHON}" recipe/tts_rl/f5_flow_grpo.py \
      --checkpoint /opt/data/private/jsj/F5-TTS/ckpts/F5TTS_v1_Base/model_1250000.safetensors \
      --vocab_file /opt/data/private/jsj/F5-TTS/ckpts/F5TTS_v1_Base/vocab.txt \
      --vocoder_dir /opt/data/private/jsj/F5-TTS/ckpts/vocos-mel-24khz \
      --output_dir "${OUTPUT_ROOT}/f5tts" \
      "${common_args[@]}" \
      --nfe_steps "${NFE_STEPS:-16}" \
      --stochastic_window "${STOCHASTIC_WINDOW:-3}" \
      --window_start_fraction "${WINDOW_START_FRACTION:-0.1}" \
      --window_end_fraction "${WINDOW_END_FRACTION:-0.5}" \
      --noise_level "${NOISE_LEVEL:-0.8}" \
      --clip_eps "${CLIP_EPS:-1e-5}"
    ;;
  *)
    echo "unknown model: ${MODEL}; expected cosyvoice2, cosyvoice3, or f5tts" >&2
    exit 2
    ;;
esac
