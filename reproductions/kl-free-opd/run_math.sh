#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${KL_FREE_WORK_DIR:-$ROOT/work}"
mkdir -p "$WORK_DIR"
WORK_DIR="$(cd "$WORK_DIR" && pwd)"

if [[ $# -lt 3 ]]; then
    echo "Usage: bash run_math.sh {train|eval} {smoke|paper} {opd|binaryopd} [--dry-run] [Hydra overrides for training]" >&2
    exit 2
fi
action="$1" profile="$2" method="$3"
shift 3
case "$method" in
    opd) launcher=opd_baseline.sh ;;
    binaryopd) launcher=BinaryOPD.sh ;;
    *) echo "Unknown method: $method" >&2; exit 2 ;;
esac
case "$profile" in
    smoke|paper) ;;
    *) echo "Unknown profile: $profile" >&2; exit 2 ;;
esac

export PYTHON_BIN="${PYTHON_BIN:-$WORK_DIR/repro-env/bin/python}"
export PYTHONPATH="$ROOT/upstream/verl${PYTHONPATH:+:$PYTHONPATH}"
export ACTOR_MODEL_PATH="$WORK_DIR/inputs/models/DeepSeek-R1-Distill-Qwen-1.5B"
export TEACHER_MODEL_PATH="$WORK_DIR/inputs/models/JustRL-DeepSeek-1.5B"
export TRAIN_DATASET="$WORK_DIR/inputs/data/train/DAPO-Math-17k.parquet"
export EVAL_DATASETS_COLON="$WORK_DIR/inputs/data/eval/math_eval.parquet"
export PROJECT_NAME="KL-Free-OPD-Math"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-$profile-$method}"
RUN="$WORK_DIR/runs/$EXPERIMENT_NAME"
export FINAL_CKPT_DIR="$RUN/checkpoints"
export VALIDATION_DIR="$RUN/training-validation"
export LOG_DIR="$RUN/logs"
export WANDB_DIR="$RUN/wandb"
export HF_HOME="$WORK_DIR/hf"
export XDG_CACHE_HOME="$WORK_DIR/cache"
export OUTLINES_CACHE_DIR="$WORK_DIR/cache/outlines"
export WANDB_MODE=disabled
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p "$LOG_DIR"

if [[ "$profile" == smoke ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

case "$action" in
    train)
        overrides=(
            'trainer.logger=[console]'
            "hydra.run.dir=\"$RUN/hydra\""
            data.seed=42
            +ray_kwargs.ray_init.object_store_memory=2147483648
        )
        if [[ "$profile" == smoke ]]; then
            export N_GPUS=1 MINI_BATCH_SIZE=4
            export MAX_RESP_LENGTH=256 MAX_VAL_RESP_LENGTH=256
            export PPO_MAX_TOKEN_LEN_PER_GPU=4096 LOG_PROB_MAX_TOKEN_LEN_PER_GPU=4096
            export REWARD_MAX_TOKEN_LEN_PER_GPU=4096 VLLM_GPU_MEMORY_UTILIZATION=0.35
            export TOTAL_EPOCHS=1 SAVE_FREQ=1 TEST_FREQ=-1
            overrides+=(
                data.train_max_samples=16
                data.val_max_samples=4
                data.dataloader_num_workers=0
                trainer.total_training_steps=1
                trainer.resume_mode=disable
                actor_rollout_ref.actor.use_torch_compile=False
                actor_rollout_ref.rollout.enforce_eager=True
                actor_rollout_ref.rollout.max_num_seqs=32
                ray_kwargs.ray_init.num_cpus=12
            )
        elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
            IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
            export N_GPUS="${#gpus[@]}"
        fi
        if [[ "${1:-}" == --dry-run ]]; then
            shift
            exec bash "$ROOT/upstream/$launcher" --dry-run "${overrides[@]}" "$@"
        fi
        exec bash "$ROOT/upstream/$launcher" "${overrides[@]}" "$@"
        ;;
    eval)
        export CKPT_PATH="${CKPT_PATH:-$FINAL_CKPT_DIR}"
        export EVAL_TEMPERATURE=0.7 EVAL_TOP_P=0.95
        export EVAL_CACHE_ROOT="$WORK_DIR/eval_hf_models"
        export EVAL_OUTPUT_ROOT="$RUN/eval"
        export EVAL_LOG_FILE="$LOG_DIR/eval.log"
        export EVAL_SKIP_GPU_MEMORY_CHECK=0
        export EVAL_VAL_BATCH_SIZE=8
        if [[ "$profile" == smoke ]]; then
            export EVAL_N_SAMPLES=1 EVAL_MAX_RESPONSE_LENGTH=1024
            export EVAL_MAX_PROMPT_LENGTH=1024
            export EVAL_MAX_NUM_SEQS=32 EVAL_GPU_MEMORY_UTILIZATION=0.35
            export EVAL_USE_TORCH_COMPILE=false EVAL_ENFORCE_EAGER=true
            subset="$RUN/math_eval_smoke.parquet"
            "$PYTHON_BIN" - "$EVAL_DATASETS_COLON" "$subset" <<'PY'
import sys
from collections import Counter

import pyarrow.parquet as pq

table = pq.read_table(sys.argv[1])
counts = Counter()
keep = []
for index, source in enumerate(table["data_source"].to_pylist()):
    if source in {"math", "aime", "aime25", "amc", "minerva", "olympiad_bench"} and counts[source] < 2:
        keep.append(index)
        counts[source] += 1
if len(keep) != 12:
    raise ValueError(f"Expected 12 smoke questions, found {counts}")
pq.write_table(table.take(keep), sys.argv[2])
PY
            export EVAL_DATASETS_COLON="$subset"
        else
            export EVAL_N_SAMPLES=8 EVAL_MAX_RESPONSE_LENGTH=16384
            export EVAL_MAX_PROMPT_LENGTH="${EVAL_MAX_PROMPT_LENGTH:-1280}"
        fi
        exec bash "$ROOT/upstream/eval.sh" "$@"
        ;;
    *) echo "Unknown action: $action" >&2; exit 2 ;;
esac
