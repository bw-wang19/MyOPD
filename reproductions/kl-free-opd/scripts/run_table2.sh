#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
state="$PWD/work/iclr2027-repro"
mkdir -p "$state/metrics"
mode=${1:?Choose train or baselines}
export CUDA_DEVICE_ORDER=PCI_BUS_ID RAY_USAGE_STATS_ENABLED=0 HYDRA_FULL_ERROR=1
export WANDB_MODE=disabled HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${2:?Provide a comma-separated GPU list}
status="$state/$mode.status"
stage=initializing
record_status() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" > "$status.tmp"
    mv -f "$status.tmp" "$status"
    cat "$status"
}
trap 'rc=$?; record_status "failed ($rc) $stage"; exit "$rc"' ERR

train() {
    local method=$1 marker
    export EXPERIMENT_NAME="iclr2027-$method"
    marker="$PWD/work/runs/$EXPERIMENT_NAME/checkpoints/latest_checkpointed_iteration.txt"
    if [[ -r "$marker" ]] && [[ "$(cat "$marker")" == 165 ]]; then return; fi
    stage="training $method"
    record_status "$stage"
    SAVE_FREQ=5 TEST_FREQ=-1 bash run_math.sh train paper "$method" \
        trainer.max_actor_ckpt_to_keep=2 ray_kwargs.ray_init.num_cpus=24
    [[ "$(cat "$marker")" == 165 ]]
}

evaluate() {
    local label=$1 method=$2 ckpt=$3 result generated
    export EXPERIMENT_NAME="iclr2027-$label"
    result="$state/metrics/$label.json"
    if [[ -s "$result" ]]; then return; fi
    stage="evaluating $label Avg@8"
    record_status "$stage"
    CKPT_PATH="$ckpt" bash run_math.sh eval paper "$method"
    generated=$(work/repro-env/bin/python - "$PWD/work/runs/$EXPERIMENT_NAME/eval/avg8" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
print(max(root.glob('*/generations/0.jsonl'), key=lambda path: path.stat().st_mtime_ns))
PY
    )
    work/repro-env/bin/python summarize_math.py "$generated" > "$result.tmp"
    mv -f "$result.tmp" "$result"
}

case "$mode" in
    train)
        train opd
        train binaryopd
        evaluate opd opd "$PWD/work/runs/iclr2027-opd/checkpoints"
        evaluate binaryopd binaryopd "$PWD/work/runs/iclr2027-binaryopd/checkpoints"
        ;;
    baselines)
        evaluate student opd "$PWD/work/inputs/models/DeepSeek-R1-Distill-Qwen-1.5B"
        evaluate teacher opd "$PWD/work/inputs/models/JustRL-DeepSeek-1.5B"
        ;;
    *) exit 2 ;;
esac
record_status complete
