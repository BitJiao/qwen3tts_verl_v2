#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:?usage: $0 MODEL_PATH CONDITION_NAME}"
CONDITION="${2:?usage: $0 MODEL_PATH CONDITION_NAME}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VERL_ROOT}"

PYTHON="${PYTHON:-/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python}"
EVAL_PYTHON="${EVAL_PYTHON:-${VERL_ROOT}/.seedtts-eval-venv/bin/python}"
ACI_GPU="${ACI_GPU:-2}"

for spec in 'zh_meta:2020' 'zh_hardcase:400'; do
  suffix="${spec%%:*}"
  expected="${spec##*:}"
  input_dir="${VERL_ROOT}/results/seedtts_${CONDITION}_${suffix}"
  for condition_spec in 'aci_none_paired:none' 'aci_top3_rho3:dp'; do
    condition_suffix="${condition_spec%%:*}"
    strategy="${condition_spec##*:}"
    output_dir="${VERL_ROOT}/results/seedtts_${CONDITION}_${condition_suffix}_${suffix}"
    completed=0
    [[ -f "${output_dir}/samples.jsonl" ]] && completed="$(wc -l < "${output_dir}/samples.jsonl")"
    if [[ "${completed}" -ne "${expected}" ]]; then
      parity_arg=--no-verify_parity
      [[ "${strategy}" == none ]] && parity_arg=--verify_parity
      CUDA_VISIBLE_DEVICES="${ACI_GPU}" \
      PYTHONPATH="${VERL_ROOT}:/opt/data/private/jsj/Qwen3-TTS-main" \
        "${PYTHON}" -m phase1_aci.run_inference \
        --input "${input_dir}/manifest.jsonl" --split all \
        --output_dir "${output_dir}" --model_path "${MODEL_PATH}" --device cuda:0 \
        --strategy "${strategy}" --selected_heads 3:0,3:1,3:13 --ensemble median --rho 3 \
        --max_new_tokens 2048 --min_free_gib 8 "${parity_arg}" \
        --no-save_attention_maps --resume \
        >"${VERL_ROOT}/logs/${CONDITION}_${condition_suffix}_${suffix}_generate.log" 2>&1
    fi
    NUM_JOBS=1 GPU_DEVICES="${ACI_GPU}" bash phase0_attention/run_official_wer.sh \
      "${output_dir}/meta.lst" "${output_dir}/audio" zh "${output_dir}/official_wer.txt" \
      >"${VERL_ROOT}/logs/${CONDITION}_${condition_suffix}_${suffix}_wer.log" 2>&1
    PYTHONPATH="${VERL_ROOT}" "${EVAL_PYTHON}" -m phase0_attention.label_run \
      --samples "${output_dir}/samples.jsonl" --official_wer "${output_dir}/official_wer.txt" \
      --output "${output_dir}/evaluated_samples.jsonl"
  done
done
