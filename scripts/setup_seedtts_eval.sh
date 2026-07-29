#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
BASE_PYTHON=${BASE_PYTHON:-python3}
EVAL_VENV=${EVAL_VENV:-${VERL_ROOT}/.seedtts-eval-venv}

if ! "${BASE_PYTHON}" -c 'import torch, torchaudio' >/dev/null 2>&1; then
  echo "BASE_PYTHON must already provide a compatible torch and torchaudio installation." >&2
  exit 1
fi

"${BASE_PYTHON}" -m venv "${EVAL_VENV}"
base_site_packages="$("${BASE_PYTHON}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
eval_site_packages="$("${EVAL_VENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "${base_site_packages}" > "${eval_site_packages}/qwen3tts_base.pth"
"${EVAL_VENV}/bin/python" -m pip install -r "${VERL_ROOT}/requirements-seedtts-eval.txt"
PYTHON="${EVAL_VENV}/bin/python" bash "${SCRIPT_DIR}/download_seedtts_eval.sh"

"${EVAL_VENV}/bin/python" - <<'PY'
import funasr
import pypinyin
import s3prl
import torch
import torchaudio
import zhconv

print(f"Seed-TTS eval environment ready: torch={torch.__version__}, torchaudio={torchaudio.__version__}")
PY
