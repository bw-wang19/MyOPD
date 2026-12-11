#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${KL_FREE_WORK_DIR:-$ROOT/work}"
JUDGE_DIR="${CMOPD_JUDGE_DIR:-$WORK/cmopd-judge}"
PYTHON="${PYTHON_BIN:-$WORK/repro-env/bin/python}"
export UV_CACHE_DIR="$WORK/uv-cache"
export UV_PYTHON_INSTALL_DIR="$WORK/python"
mkdir -p "$JUDGE_DIR"
JUDGE_DIR="$(cd "$JUDGE_DIR" && pwd)"
if ! command -v bwrap >/dev/null && [[ ! -x "${CMOPD_BWRAP:-$JUDGE_DIR/bubblewrap/usr/bin/bwrap}" ]]; then
    (
        cd "$JUDGE_DIR"
        apt-get download bubblewrap
        packages=(bubblewrap_*.deb)
        if [[ "${#packages[@]}" != 1 ]]; then
            echo "Expected one Bubblewrap package. Set CMOPD_BWRAP to a usable binary." >&2
            exit 1
        fi
        dpkg-deb -x "${packages[0]}" bubblewrap
    )
fi

ifbench_revision=36e538d6c7fd293a810c662db36f2e359f87855d
mkdir -p "$JUDGE_DIR/IFBench"
git -C "$JUDGE_DIR/IFBench" init --quiet
if [[ "$(git -C "$JUDGE_DIR/IFBench" rev-parse HEAD 2>/dev/null)" != "$ifbench_revision" ]]; then
    git -C "$JUDGE_DIR/IFBench" fetch --quiet --depth=1 \
        https://github.com/allenai/IFBench.git "$ifbench_revision"
    git -C "$JUDGE_DIR/IFBench" checkout --quiet --detach FETCH_HEAD
fi
# Dependencies used by the AllenAI verifier, pinned to its published uv lock.
uv pip install --python "$PYTHON" --target "$JUDGE_DIR/ifbench-deps" \
    langdetect==1.0.9 nltk==3.9.2 immutabledict==4.2.2 emoji==2.15.0 \
    syllapy==0.8.0 joblib==1.5.3 regex==2025.11.3 tqdm==4.67.1 click==8.3.1 six==1.17.0
NLTK_DATA="$JUDGE_DIR/nltk_data" PYTHONPATH="$JUDGE_DIR/ifbench-deps" "$PYTHON" -B - <<'PY'
import os
import nltk

destination = os.environ["NLTK_DATA"]
for resource in ("punkt", "punkt_tab", "stopwords", "averaged_perceptron_tagger_eng"):
    nltk.download(resource, download_dir=destination, quiet=True, raise_on_error=True)
PY
