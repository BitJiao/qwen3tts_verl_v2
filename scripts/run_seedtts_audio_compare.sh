#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"

cd "${VERL_ROOT}"
exec "${PYTHON}" tools/seedtts_audio_compare_server.py --host "${HOST}" --port "${PORT}"
