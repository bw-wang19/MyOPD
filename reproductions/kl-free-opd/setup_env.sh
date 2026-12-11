#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${KL_FREE_WORK_DIR:-$ROOT/work}"
mkdir -p "$WORK_DIR"
WORK_DIR="$(cd "$WORK_DIR" && pwd)"
export UV_CACHE_DIR="$WORK_DIR/uv-cache"
export UV_PYTHON_INSTALL_DIR="$WORK_DIR/python"
export UV_PYTHON_BIN_DIR="$WORK_DIR/python-bin"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-5}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-12}"
mkdir -p "$WORK_DIR/wheels"
export UV_FIND_LINKS="${UV_FIND_LINKS:-$WORK_DIR/wheels}"

ENV_DIR="$WORK_DIR/repro-env"
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    uv venv --python 3.12 --managed-python "$ENV_DIR"
fi
PYTHON="$ENV_DIR/bin/python"
uv pip sync --python "$PYTHON" "$ROOT/requirements.lock.txt"

abi="$("$PYTHON" -c 'import torch; print(str(torch.compiled_with_cxx11_abi()).upper())')"
wheel="flash_attn-2.8.1+cu12torch2.8cxx11abi${abi}-cp312-cp312-linux_x86_64.whl"
if [[ ! -s "$WORK_DIR/wheels/$wheel" ]]; then
    curl --fail --show-error --silent --location --retry 2 \
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/$wheel" \
        --output "$WORK_DIR/wheels/$wheel.partial"
    mv "$WORK_DIR/wheels/$wheel.partial" "$WORK_DIR/wheels/$wheel"
fi
uv pip install --python "$PYTHON" --no-deps "$WORK_DIR/wheels/$wheel"
PYTHONPATH="$ROOT/upstream/verl" "$PYTHON" -c \
    'import flash_attn, torch, vllm, verl; print(torch.__version__, vllm.__version__, flash_attn.__version__, verl.__file__)'
