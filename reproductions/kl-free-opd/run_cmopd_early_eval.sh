#!/usr/bin/env bash
# Score the final C-MOPD checkpoint on its four cards while MOPD trains on the other four.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
RUN="$ROOT/work/cmopd-repro/table4-cmopd"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
TRAIN_SESSION="${CMOPD_TMUX_SESSION:-kl-free-c-mopd}"

exec 9>"$RUN/early-eval.lock"
flock -n 9
exec >>"$RUN/early-eval.log" 2>&1
log() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
trap 'log "Early evaluation stopped at line $LINENO. See the evaluation log."' ERR

log "Waiting for C-MOPD training to finish on GPUs $CUDA_VISIBLE_DEVICES"
until [[ -s "$RUN/train.done" && $(<"$RUN/train.done") == 300 ]]; do
    tmux has-session -t "$TRAIN_SESSION"
    sleep 30
done

notified=false
while :; do
    memory="$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)"
    if awk '$1 < 52000 { low=1 } END { exit (NR != 4 || low) }' <<< "$memory"; then
        break
    fi
    if [[ "$notified" == false ]]; then
        log "Waiting for the training workers to release GPUs $CUDA_VISIBLE_DEVICES"
        notified=true
    fi
    sleep 30
done

log "Starting C-MOPD Table 4 Avg@8"
bash "$ROOT/run_cmopd.sh" eval table4 cmopd
test -s "$RUN/eval.done"
log "C-MOPD evaluation complete: $(<"$RUN/eval.done")"
