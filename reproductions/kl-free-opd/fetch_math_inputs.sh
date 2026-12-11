#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${KL_FREE_WORK_DIR:-$ROOT/work}"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'HELP'
Usage: bash fetch_math_inputs.sh

Fetch the Table 2 training and evaluation inputs from the pinned
LemonTea03/BinaryOPD-Data revision and check each Parquet's SHA-256.
The student and teacher model files are also fetched at pinned revisions.

Paths read by run_math.sh, relative to this reproduction directory:
  Training    work/inputs/data/train/DAPO-Math-17k.parquet
  Evaluation  work/inputs/data/eval/math_eval.parquet

Set KL_FREE_WORK_DIR to replace work/ for both scripts.
HELP
    exit 0
fi

mkdir -p "$WORK_DIR/inputs"
INPUTS="$(cd "$WORK_DIR/inputs" && pwd)"
HF="https://huggingface.co"

download() {
    local url="$1" destination="$2" hash="${3:-}" temp
    mkdir -p "$(dirname "$destination")"
    if [[ -s "$destination" ]]; then
        if [[ -z "$hash" ]] || printf '%s  %s\n' "$hash" "$destination" | sha256sum --check --status; then
            return
        fi
    fi
    temp="$(mktemp "$destination.part.XXXXXX")"
    if ! curl --fail --show-error --silent --location --retry 3 --connect-timeout 20 \
        --max-time 3600 --output "$temp" "$url" ||
        { [[ -n "$hash" ]] && ! printf '%s  %s\n' "$hash" "$temp" | sha256sum --check --status; }; then
        rm -f "$temp"
        echo "Download or checksum failed for $destination" >&2
        return 1
    fi
    mv -f "$temp" "$destination"
    echo "Downloaded $destination"
}

model() {
    local repo="$1" revision="$2" hash="$3" file
    for file in config.json generation_config.json tokenizer_config.json tokenizer.json; do
        download "$HF/$repo/resolve/$revision/$file" "$INPUTS/models/${repo##*/}/$file" || return
    done
    download "$HF/$repo/resolve/$revision/model.safetensors" \
        "$INPUTS/models/${repo##*/}/model.safetensors" "$hash"
}

DATA="$HF/datasets/LemonTea03/BinaryOPD-Data/resolve/3b77414ca51214ea685792f0b4650b93f7288d53"
download "$DATA/train/DAPO-Math-17k.parquet" "$INPUTS/data/train/DAPO-Math-17k.parquet" \
    24500ae4a000369a4fa0525b09b253b8248a560622a8aea9e6d937c4f123226d
download "$DATA/eval/math_eval.parquet" "$INPUTS/data/eval/math_eval.parquet" \
    5bf0a6acff0726183ab7c7e37fbb233e748e26a44bbafa273a5a3a5de8a7a9c5

model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562 \
    58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945 &
student_pid=$!
model hbx/JustRL-DeepSeek-1.5B 0637e4096c789c67f9eecbe8355e0bdeddede1c2 \
    1bedcdf243c4e2e633fa04c05617809cf6a1bbc1a07221609035f6347efecffb &
teacher_pid=$!
status=0
wait "$student_pid" || status=1
wait "$teacher_pid" || status=1
exit "$status"
