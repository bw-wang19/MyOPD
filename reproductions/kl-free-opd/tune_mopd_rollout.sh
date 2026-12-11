#!/usr/bin/env bash
# Apply rollout-only tuning after the running MOPD baseline commits a checkpoint.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
RUN="$ROOT/work/cmopd-repro/table4-mopd"
SOURCE_SESSION="${MOPD_TMUX_SESSION:-kl-free-mopd-parallel}"
MARKER="$RUN/checkpoints/latest_checkpointed_iteration.txt"
GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

exec 9>"$RUN/tune.lock"
flock -n 9
exec >>"$RUN/tune.log" 2>&1
log() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
trap 'log "Tuning stopped at line $LINENO. See the training log."' ERR

source_pane=
if [[ "${1:-}" == --resume-committed ]]; then
    if tmux has-session -t "$SOURCE_SESSION" 2>/dev/null; then
        log "The original MOPD session is still running"
        exit 1
    fi
    step="$(<"$MARKER")"
    [[ "$step" =~ ^[0-9]+$ ]]
else
    read -r source_pane source_pid < <(tmux list-panes -t "$SOURCE_SESSION" -F '#{pane_id} #{pane_pid}')
    start="$(<"$MARKER")"
    [[ "$start" =~ ^[0-9]+$ && "$start" -lt 300 ]]
    target=$(( (start / 10 + 1) * 10 ))
    log "Waiting for MOPD to commit step $target before increasing the rollout cache"
    while :; do
        step="$(<"$MARKER")"
        if [[ "$step" =~ ^[0-9]+$ && "$step" -ge "$target" ]]; then
            break
        fi
        tmux has-session -t "$SOURCE_SESSION"
        sleep 3
    done
fi
if [[ "$step" -ge 300 ]]; then
    log "Training already complete at step $step"
    exit 0
fi

checkpoint="$RUN/checkpoints/global_step_$step"
test -s "$checkpoint/data.pt"
for rank in 0 1 2 3; do
    for shard in model optim extra_state; do
        test -s "$checkpoint/actor/${shard}_world_size_4_rank_${rank}.pt"
    done
done
log "Verified step $step has all actor, optimizer and dataloader files"
if [[ -n "$source_pane" ]]; then
    test "$(tmux display-message -p -t "$source_pane" '#{pane_pid}')" = "$source_pid"
    tmux send-keys -t "$source_pane" C-c
fi
flock -w 90 "$RUN/train.lock" true

run_training() {
    local utilization="$1" sequences="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="$GPUS" CMOPD_SKIP_COMPLETED=1 bash "$ROOT/run_cmopd.sh" train table4 mopd \
        actor_rollout_ref.rollout.enforce_eager=True \
        "actor_rollout_ref.rollout.gpu_memory_utilization=$utilization" \
        "actor_rollout_ref.rollout.max_num_seqs=$sequences" \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.forward_prefetch=False \
        actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
        actor_rollout_ref.actor.use_torch_compile=False \
        "+ray_kwargs.ray_init._temp_dir=$ROOT/.ray" "$@"
}

tune_ready=false
for attempt in {1..15}; do
    memory="$(nvidia-smi --id="$GPUS" --query-gpu=memory.free --format=csv,noheader,nounits)"
    if awk '$1 < 64000 { low=1 } END { exit (NR != 4 || low) }' <<< "$memory"; then
        tune_ready=true
        break
    fi
    sleep 2
done
if [[ "$tune_ready" == true ]]; then
    log "Resuming step $step with vLLM 0.30 and up to 64 sequences per GPU"
    if ! run_training 0.30 64 trainer.resume_mode=resume_path "trainer.resume_from_path=$checkpoint" \
        ++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_LOGGING_LEVEL=INFO; then
        log "The tuned launch stopped. Resuming from the latest checkpoint with vLLM 0.23"
        run_training 0.23 48
    fi
else
    log "GPU free memory changed during handover. Resuming with vLLM 0.23"
    run_training 0.23 48
fi
test "$(<"$MARKER")" = 300
printf '300\n' > "$RUN/train.done"
log "MOPD training complete"
