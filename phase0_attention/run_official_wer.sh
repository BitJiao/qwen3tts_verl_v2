#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: $0 META_LST WAV_DIR {zh|en} [OUTPUT_FILE]" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
official_repo="${OFFICIAL_REPO:-${repo_root}/third_party/seed-tts-eval}"
eval_python="${EVAL_PYTHON:-${repo_root}/.seedtts-eval-venv/bin/python}"
meta="$(realpath "$1")"
wav_dir="$(realpath "$2")"
language="$3"
output_file="${4:-${wav_dir}/official_wer.txt}"
num_jobs="${NUM_JOBS:-1}"
gpu_devices="${GPU_DEVICES:-0}"
modelscope_cache="${MODELSCOPE_CACHE:-${repo_root}/models/seedtts/modelscope}"

[[ "${language}" == "zh" || "${language}" == "en" ]] || { echo "language must be zh or en" >&2; exit 2; }
work_dir="$(mktemp -d -p /tmp phase0-seedtts-wer.XXXXXX)"
trap 'rm -rf -- "${work_dir}"' EXIT
wav_ref_text="${work_dir}/wav_res_ref_text"

"${eval_python}" "${official_repo}/get_wav_res_ref_text.py" "${meta}" "${wav_dir}" "${wav_ref_text}"
expected="$(wc -l < "${meta}")"
actual="$(wc -l < "${wav_ref_text}")"
[[ "${actual}" -eq "${expected}" ]] || { echo "Only ${actual}/${expected} generated WAV files are available" >&2; exit 1; }

lines_per_job=$(( (actual + num_jobs - 1) / num_jobs ))
split -l "${lines_per_job}" -d -a 2 --additional-suffix=.lst "${wav_ref_text}" "${work_dir}/thread-"
IFS=',' read -r -a devices <<<"${gpu_devices}"
pids=()
rank=0
for shard in "${work_dir}"/thread-*.lst; do
  score="${shard%.lst}.wer.out"
  device="${devices[$((rank % ${#devices[@]}))]}"
  CUDA_VISIBLE_DEVICES="${device}" \
  PYTHONPATH="${official_repo}/compat${PYTHONPATH:+:${PYTHONPATH}}" \
  MODELSCOPE_CACHE="${modelscope_cache}" \
  "${eval_python}" "${official_repo}/run_wer.py" "${shard}" "${score}" "${language}" \
    >"${shard%.lst}.log" 2>&1 &
  pids+=("$!")
  rank=$((rank + 1))
done
failed=0
for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
if [[ "${failed}" -ne 0 ]]; then cat "${work_dir}"/thread-*.log >&2; exit 1; fi
cat "${work_dir}"/thread-*.wer.out > "${work_dir}/merged.wer.out"
mkdir -p "$(dirname -- "${output_file}")"
"${eval_python}" "${official_repo}/average_wer.py" "${work_dir}/merged.wer.out" "${output_file}"
echo "Official Seed-TTS result: ${output_file}"
