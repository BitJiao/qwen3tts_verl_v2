#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR=${DATA_DIR:-${VERL_ROOT}/data/seed-tts-eval}
OFFICIAL_REPO=${OFFICIAL_REPO:-${VERL_ROOT}/third_party/seed-tts-eval}
SIM_MODEL_DIR=${SIM_MODEL_DIR:-${VERL_ROOT}/models/seedtts}
S3PRL_REPO=${S3PRL_REPO:-${VERL_ROOT}/third_party/s3prl}
HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
GITHUB_PROXY=${GITHUB_PROXY:-https://ghfast.top/}
DOWNLOAD_SIM=${DOWNLOAD_SIM:-1}
PYTHON=${PYTHON:-python3}

if command -v hf >/dev/null 2>&1; then
  HF_CLI=(hf)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_CLI=(huggingface-cli)
elif "${PYTHON}" -c 'import huggingface_hub' >/dev/null 2>&1; then
  HF_CLI=("${PYTHON}" -m huggingface_hub.commands.huggingface_cli)
else
  echo "huggingface_hub CLI is required (pip install huggingface-hub)." >&2
  exit 1
fi

mkdir -p "${DATA_DIR}" "$(dirname -- "${OFFICIAL_REPO}")" "${SIM_MODEL_DIR}"
HF_ENDPOINT="${HF_ENDPOINT}" HF_HUB_DISABLE_XET=1 "${HF_CLI[@]}" download \
  zhaochenyang20/seed-tts-eval \
  --repo-type dataset \
  --local-dir "${DATA_DIR}"

if [[ ! -f "${OFFICIAL_REPO}/run_wer.py" ]]; then
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf -- "${tmp_dir}"' EXIT
  curl -L --fail --retry 3 \
    "${GITHUB_PROXY}https://github.com/BytedanceSpeech/seed-tts-eval/archive/refs/heads/main.tar.gz" \
    -o "${tmp_dir}/seed-tts-eval.tar.gz"
  tar -xzf "${tmp_dir}/seed-tts-eval.tar.gz" -C "${tmp_dir}"
  rm -rf -- "${OFFICIAL_REPO}"
  mv "${tmp_dir}/seed-tts-eval-main" "${OFFICIAL_REPO}"
fi

if [[ ! -f "${S3PRL_REPO}/hubconf.py" ]]; then
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf -- "${tmp_dir}"' EXIT
  curl -L --fail --retry 3 \
    "${GITHUB_PROXY}https://github.com/s3prl/s3prl/archive/refs/heads/main.tar.gz" \
    -o "${tmp_dir}/s3prl.tar.gz"
  tar -xzf "${tmp_dir}/s3prl.tar.gz" -C "${tmp_dir}"
  rm -rf -- "${S3PRL_REPO}"
  mv "${tmp_dir}/s3prl-main" "${S3PRL_REPO}"
fi

case "${DOWNLOAD_SIM}" in
  1|true|True|TRUE|yes|Yes|YES)
    HF_ENDPOINT="${HF_ENDPOINT}" HF_HUB_DISABLE_XET=1 "${HF_CLI[@]}" download \
      lmzjms/wavlm-large wavlm_large_finetune.pth \
      --local-dir "${SIM_MODEL_DIR}"
    expected_sha=51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b
    actual_sha="$(sha256sum "${SIM_MODEL_DIR}/wavlm_large_finetune.pth" | awk '{print $1}')"
    [[ "${actual_sha}" == "${expected_sha}" ]] || {
      echo "WavLM checkpoint checksum mismatch: ${actual_sha}" >&2
      exit 1
    }
    HF_ENDPOINT="${HF_ENDPOINT}" HF_HUB_DISABLE_XET=1 "${HF_CLI[@]}" download \
      dorni/SpeakerVid-5M-data-curation-models weights/WavLM-Large.pt \
      --local-dir "${SIM_MODEL_DIR}"
    mv -f "${SIM_MODEL_DIR}/weights/WavLM-Large.pt" "${SIM_MODEL_DIR}/WavLM-Large.pt"
    rmdir "${SIM_MODEL_DIR}/weights" 2>/dev/null || true
    expected_base_sha=6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f
    actual_base_sha="$(sha256sum "${SIM_MODEL_DIR}/WavLM-Large.pt" | awk '{print $1}')"
    [[ "${actual_base_sha}" == "${expected_base_sha}" ]] || {
      echo "WavLM base checkpoint checksum mismatch: ${actual_base_sha}" >&2
      exit 1
    }
    ;;
esac

declare -A expected_lines=(
  ["en/meta.lst"]=1088
  ["en/non_para_reconstruct_meta.lst"]=1086
  ["zh/meta.lst"]=2020
  ["zh/non_para_reconstruct_meta.lst"]=2018
  ["zh/hardcase.lst"]=400
)
for relative_path in "${!expected_lines[@]}"; do
  actual="$(wc -l < "${DATA_DIR}/${relative_path}")"
  expected="${expected_lines[${relative_path}]}"
  [[ "${actual}" -eq "${expected}" ]] || {
    echo "Unexpected row count for ${relative_path}: ${actual}, expected ${expected}" >&2
    exit 1
  }
done

echo "Seed-TTS data: ${DATA_DIR}"
echo "Official eval code: ${OFFICIAL_REPO}"
if [[ -f "${SIM_MODEL_DIR}/wavlm_large_finetune.pth" ]]; then
  echo "Official SIM checkpoint: ${SIM_MODEL_DIR}/wavlm_large_finetune.pth"
fi
