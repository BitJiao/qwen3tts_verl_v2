#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
OFFICIAL_REPO="${OFFICIAL_REPO:-${VERL_ROOT}/third_party/seed-tts-eval}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-${VERL_ROOT}/data/seed-tts-eval}"
NUM_JOBS="${NUM_JOBS:-4}"
GPU_COUNT="${GPU_COUNT:-4}"
GPU_DEVICES="${GPU_DEVICES:-}"
MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${VERL_ROOT}/models/seedtts/modelscope}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

usage() {
  echo "Usage: $0 {zh/meta.lst|en/meta.lst|zh/hardcase.lst} WAV_DIR [OUTPUT_FILE]" >&2
}

[[ $# -ge 2 && $# -le 3 ]] || { usage; exit 2; }
subset="$1"
wav_dir="$(realpath "$2")"
case "${subset}" in
  zh/meta.lst|zh/hardcase.lst) language=zh ;;
  en/meta.lst) language=en ;;
  *) echo "Unsupported official Seed-TTS subset: ${subset}" >&2; exit 2 ;;
esac

meta="${DATA_ROOT}/${subset}"
output_file="${3:-${wav_dir}/official_wer.txt}"
[[ -f "${meta}" ]] || { echo "Metadata not found: ${meta}" >&2; exit 1; }
[[ -d "${wav_dir}" ]] || { echo "WAV directory not found: ${wav_dir}" >&2; exit 1; }

work_dir="$(mktemp -d -p /tmp seedtts-official-wer.XXXXXX)"
trap 'rm -rf -- "${work_dir}"' EXIT
wav_ref_text="${work_dir}/wav_res_ref_text"

"${EVAL_PYTHON}" "${OFFICIAL_REPO}/get_wav_res_ref_text.py" \
  "${meta}" "${wav_dir}" "${wav_ref_text}"

expected="$(wc -l < "${meta}")"
actual="$(wc -l < "${wav_ref_text}")"
[[ "${actual}" -eq "${expected}" ]] || {
  echo "Only ${actual}/${expected} generated WAV files are available" >&2
  exit 1
}

lines_per_job=$(( (actual + NUM_JOBS - 1) / NUM_JOBS ))
split -l "${lines_per_job}" -d -a 2 --additional-suffix=.lst \
  "${wav_ref_text}" "${work_dir}/thread-"

pids=()
rank=0
gpu_devices=()
if [[ -n "${GPU_DEVICES}" ]]; then
  IFS=',' read -r -a gpu_devices <<<"${GPU_DEVICES}"
  GPU_COUNT="${#gpu_devices[@]}"
fi
for shard in "${work_dir}"/thread-*.lst; do
  score="${shard%.lst}.wer.out"
  if [[ "${#gpu_devices[@]}" -gt 0 ]]; then
    device_rank="${gpu_devices[$((rank % GPU_COUNT))]}"
  else
    device_rank=$((rank % GPU_COUNT))
  fi
  CUDA_VISIBLE_DEVICES="${device_rank}" \
  PYTHONPATH="${OFFICIAL_REPO}/compat${PYTHONPATH:+:${PYTHONPATH}}" \
  MODELSCOPE_CACHE="${MODELSCOPE_CACHE}" \
  HF_ENDPOINT="${HF_ENDPOINT}" \
  "${EVAL_PYTHON}" "${OFFICIAL_REPO}/run_wer.py" \
    "${shard}" "${score}" "${language}" \
    >"${shard%.lst}.log" 2>&1 &
  pids+=("$!")
  rank=$((rank + 1))
done

failed=0
for pid in "${pids[@]}"; do
  wait "${pid}" || failed=1
done
if [[ "${failed}" -ne 0 ]]; then
  cat "${work_dir}"/thread-*.log >&2
  exit 1
fi

merged="${work_dir}/merged.wer.out"
cat "${work_dir}"/thread-*.wer.out > "${merged}"
mkdir -p "$(dirname -- "${output_file}")"
"${EVAL_PYTHON}" "${OFFICIAL_REPO}/average_wer.py" \
  "${merged}" "${output_file}"
echo "Official Seed-TTS ${subset} result: ${output_file}"
