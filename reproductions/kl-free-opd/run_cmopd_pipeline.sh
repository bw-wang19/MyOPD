#!/usr/bin/env bash
# Resume completed phases by their markers; table4 training also resumes from veRL checkpoints.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
WORK="$ROOT/work"
RUNS="$WORK/cmopd-repro"
ASSETS="$WORK/inputs/c-mopd"
PYTHON="$WORK/repro-env/bin/python"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
mkdir -p "$RUNS"
exec 9>"$RUNS/pipeline.lock"
flock -n 9 || { echo "The C-MOPD pipeline is already running" >&2; exit 1; }
exec >>"$RUNS/pipeline.log" 2>&1

log() {
    printf '[%s] %s\n' "$(date -Is)" "$*" | tee "$RUNS/status.txt"
}
trap 'log "Stopped after an error at line $LINENO. See pipeline.log and the current run log."' ERR

wait_for_gpus() {
    local usage notified=0
    local fields="memory.free,utilization.gpu"
    usage="$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu="$fields" --format=csv,noheader,nounits)"
    while ! awk -F, '$1 < 52000 || $2 > 55 { busy=1 } END { exit (NR == 0 || busy) }' <<< "$usage"; do
        if [[ "$notified" == 0 ]]; then
            log "Waiting for 52000 MiB free and at most 55% GPU utilization on $CUDA_VISIBLE_DEVICES before $1"
            notified=1
        fi
        sleep 30
        usage="$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu="$fields" --format=csv,noheader,nounits)"
    done
}

log "Waiting for checksum-verified C-MOPD assets"
until "$PYTHON" - "$ASSETS/manifest.json" <<'PY'
import json
from pathlib import Path
import sys

manifest = Path(sys.argv[1])
if not manifest.is_file():
    raise SystemExit(1)
inputs = json.loads(manifest.read_text())
ready = bool(inputs) and all(
    item["verified_sha256"]
    and (manifest.parent / item["local_path"]).is_file()
    for item in inputs
)
raise SystemExit(0 if ready else 1)
PY
do
    sleep 20
done

log "Checking derived datasets, the IF teacher tokenizer, and sandboxed evaluators"
if [[ ! -s "$ASSETS/runtime/Qwen3-4B-IF-RL-Specialist/config.json" ]]; then
    "$PYTHON" "$ROOT/scripts/prepare_if_runtime.py"
fi
if [[ ! -s "$ASSETS/data/train/table4.parquet" ||
      ! -s "$ASSETS/data/train/table4-data.json" ||
      ! -s "$ASSETS/data/train/smoke-table4.parquet" ||
      ! -s "$ASSETS/data/eval/IFBench.parquet" ||
      ! -s "$ASSETS/data/eval/table4-math.parquet" ]]; then
    "$PYTHON" "$ROOT/prepare_cmopd_data.py"
fi
test -s "$ROOT/cmopd_eval_reward.py"
test -x "$WORK/cmopd-judge/bubblewrap/usr/bin/bwrap" || command -v bwrap
test -f "$WORK/cmopd-judge/IFBench/evaluation_lib.py"

train() {
    local profile="$1" method="$2" steps="$3"
    local run="$RUNS/$profile-$method"
    if [[ -s "$run/train.done" ]]; then
        return
    fi
    wait_for_gpus "$profile $method training"
    log "Training $profile $method ($steps steps) on GPUs $CUDA_VISIBLE_DEVICES"
    bash "$ROOT/run_cmopd.sh" train "$profile" "$method"
    test "$(cat "$run/checkpoints/latest_checkpointed_iteration.txt")" = "$steps"
    if [[ "$method" == cmopd ]]; then
        rg -q 'cmopd/consensus_zero_frac:' "$run/logs/$profile-$method.log"
    fi
    printf '%s\n' "$steps" > "$run/train.done"
}

evaluate() {
    local profile="$1" method="$2" samples="$3" questions="$4"
    local run="$RUNS/$profile-$method" result
    if [[ -s "$run/eval.done" ]]; then
        return
    fi
    wait_for_gpus "$profile $method evaluation"
    log "Evaluating $profile $method (Avg@$samples)"
    bash "$ROOT/run_cmopd.sh" eval "$profile" "$method"
    result="$("$PYTHON" - "$run/eval/avg$samples" "$samples" "$questions" <<'PY'
from pathlib import Path
import sys

root, samples, questions = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
run = max(path.parent for path in root.glob("*/eval_plan.json"))
with (run / "generations/0.jsonl").open(encoding="utf-8") as dump:
    count = sum(1 for line in dump if line.strip())
if count != samples * questions:
    raise ValueError(f"Expected {samples * questions} evaluation samples, found {count}")
print(run)
PY
)"
    printf '%s\n' "$result" > "$run/eval.done"
}

train smoke cmopd 1
train smoke mopd 1
evaluate smoke cmopd 1 10
evaluate smoke mopd 1 10
train table4 cmopd 300
train table4 mopd 300
evaluate table4 cmopd 8 2729
evaluate table4 mopd 8 2729

"$PYTHON" "$ROOT/summarize_cmopd.py" \
    "$(cat "$RUNS/table4-mopd/eval.done")" "$(cat "$RUNS/table4-cmopd/eval.done")" \
    > "$RUNS/table4-comparison.json.tmp"
mv "$RUNS/table4-comparison.json.tmp" "$RUNS/table4-comparison.json"
log "Complete. Comparison saved to $RUNS/table4-comparison.json"
