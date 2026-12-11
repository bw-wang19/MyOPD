#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$ROOT/work"
INPUTS="$WORK/inputs/c-mopd"
RUNS="$WORK/cmopd-repro"

if [[ $# -lt 3 ]]; then
    echo "Usage: bash run_cmopd.sh {train|eval} {smoke|table4} {mopd|cmopd} [--dry-run] [Hydra overrides for training]" >&2
    exit 2
fi
action="$1" profile="$2" method="$3"
shift 3
case "$profile" in
    smoke|table4) ;;
    *) echo "Unknown profile: $profile" >&2; exit 2 ;;
esac
case "$method" in
    mopd) launcher=mopd_baseline.sh ;;
    cmopd) launcher=C-MOPD.sh ;;
    *) echo "Unknown method: $method" >&2; exit 2 ;;
esac

export PYTHON_BIN="$WORK/repro-env/bin/python"
export HF_HOME="$WORK/hf"
export XDG_CACHE_HOME="$WORK/cache"
export OUTLINES_CACHE_DIR="$WORK/cache/outlines"
export WANDB_MODE=disabled
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONPATH="$ROOT/upstream/verl${PYTHONPATH:+:$PYTHONPATH}"
export ACTOR_MODEL_PATH="$INPUTS/models/Qwen3-4B"
export MATH_TEACHER_PATH="$INPUTS/models/Qwen3-4B-Non-Thinking-RL-Math-Step500"
export CODE_TEACHER_PATH="$INPUTS/models/Qwen3-4B-Non-Thinking-RL-Code-Step300"
IF_TEACHER_PATH="$INPUTS/runtime/Qwen3-4B-IF-RL-Specialist"
export PROJECT_NAME=KL-Free-OPD-C-MOPD
export EXPERIMENT_NAME="$profile-$method"
RUN="$RUNS/$EXPERIMENT_NAME"
export FINAL_CKPT_DIR="$RUN/checkpoints"
export LOG_DIR="$RUN/logs"
export VALIDATION_DIR="$RUN/training-validation"
export WANDB_DIR="$RUN/wandb"
mkdir -p "$LOG_DIR"

DATA="$INPUTS/data"
SMOKE_DATA="$DATA/train/smoke-table4.parquet"
IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
export N_GPUS="${#gpus[@]}"
export PARALLEL_SIZE=1

case "$action" in
    train)
        export TRAIN_DATASET="$DATA/train/table4.parquet"
        export EVAL_DATASETS_COLON="$SMOKE_DATA"
        export LEARNING_RATE=1e-6 MAX_PROMPT_LENGTH=1024 TEST_FREQ=-1
        export CONSENSUS_EPSILON=0.8 MODEL_DTYPE=bfloat16
        export MINI_BATCH_SIZE=256 MAX_RESP_LENGTH=8192 MAX_VAL_RESP_LENGTH=8192
        export PPO_MAX_TOKEN_LEN_PER_GPU=12288 LOG_PROB_MAX_TOKEN_LEN_PER_GPU=12288
        export REWARD_MAX_TOKEN_LEN_PER_GPU=12288 VLLM_GPU_MEMORY_UTILIZATION=0.35
        export TOTAL_EPOCHS=3 SAVE_FREQ=10
        steps=300
        rollout_sequences=128
        smoke_overrides=()
        if [[ "$profile" == smoke ]]; then
            export TRAIN_DATASET="$SMOKE_DATA"
            export MINI_BATCH_SIZE=12 MAX_RESP_LENGTH=256 MAX_VAL_RESP_LENGTH=256
            export PPO_MAX_TOKEN_LEN_PER_GPU=4096 LOG_PROB_MAX_TOKEN_LEN_PER_GPU=4096
            export REWARD_MAX_TOKEN_LEN_PER_GPU=4096 VLLM_GPU_MEMORY_UTILIZATION=0.35
            export TOTAL_EPOCHS=1 SAVE_FREQ=1
            steps=1
            rollout_sequences=16
            smoke_overrides=(
                data.shuffle=False
                trainer.resume_mode=disable
                actor_rollout_ref.actor.use_torch_compile=False
                actor_rollout_ref.rollout.enforce_eager=True
            )
        fi
        if (( MINI_BATCH_SIZE % N_GPUS != 0 )); then
            echo "Training batch $MINI_BATCH_SIZE must be divisible by $N_GPUS GPUs" >&2
            exit 2
        fi
        overrides=(
            'trainer.logger=[console]'
            "hydra.run.dir=\"$RUN/hydra\""
            data.seed=42
            data.dataloader_num_workers=0
            data.filter_overlong_prompts_workers=8
            "actor_rollout_ref.rollout.max_num_seqs=$rollout_sequences"
            actor_rollout_ref.actor.fsdp_config.model_dtype=fp32
            actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
            "custom_reward_function.path=\"$ROOT/cmopd_train_reward.py\""
            "++reward_model.teachers={math:\"$MATH_TEACHER_PATH\",code:\"$CODE_TEACHER_PATH\",if:\"$IF_TEACHER_PATH\"}"
            '++reward_model.ability_to_teacher={math:math,code:code,if:if}'
            "trainer.total_training_steps=$steps"
            trainer.max_actor_ckpt_to_keep=2
            +ray_kwargs.ray_init.object_store_memory=2147483648
            +ray_kwargs.ray_init.num_cpus=24
            "${smoke_overrides[@]}"
        )
        if [[ "${1:-}" == --dry-run ]]; then
            shift
            exec bash "$ROOT/upstream/$launcher" --dry-run "${overrides[@]}" "$@"
        fi
        if [[ "$profile" == table4 ]]; then
            exec 8>"$RUN/train.lock"
            flock 8
            completed="$FINAL_CKPT_DIR/latest_checkpointed_iteration.txt"
            if [[ ( $# -eq 0 || ${CMOPD_SKIP_COMPLETED:-0} == 1 ) &&
                  -f "$completed" && $(<"$completed") == "$steps" ]]; then
                printf 'Training checkpoint already complete at step %s: %s\n' "$steps" "$FINAL_CKPT_DIR"
                exit 0
            fi
        fi
        [[ -r "$IF_TEACHER_PATH/config.json" ]] || {
            echo "Missing IF teacher at $IF_TEACHER_PATH" >&2
            exit 1
        }
        exec bash "$ROOT/upstream/$launcher" "${overrides[@]}" "$@"
        ;;
    eval)
        export CKPT_PATH="${CKPT_PATH:-$FINAL_CKPT_DIR}"
        export WANDB_PROJECT="$PROJECT_NAME"
        export EVAL_REWARD_PATH="$ROOT/cmopd_eval_reward.py"
        export EVAL_REWARD_MANAGER=batch EVAL_REWARD_FUNCTION=batch_compute_score
        export CMOPD_IFBENCH_MODE=loose
        export CMOPD_CODE_WORKERS=8
        export EVAL_TEMPERATURE=0.7 EVAL_TOP_P=0.95
        export EVAL_CACHE_ROOT="$RUNS/eval-hf"
        export EVAL_OUTPUT_ROOT="$RUN/eval"
        export EVAL_LOG_FILE="$LOG_DIR/eval.log"
        export EVAL_SKIP_GPU_MEMORY_CHECK=0
        export EVAL_ALLOW_SHARED_GPUS=1
        export EVAL_GPU_MEMORY_UTILIZATION=0.55
        export EVAL_VAL_BATCH_SIZE=16
        export EVAL_MAX_NUM_SEQS=128
        export EVAL_MAX_PROMPT_LENGTH=1792
        export EVAL_MAX_RESPONSE_LENGTH=16384
        export EVAL_N_SAMPLES=8
        eval_data=(
            "$DATA/eval/table4-math.parquet"
            "$DATA/eval/livecodebench_v6.parquet"
            "$DATA/eval/HumanEval.parquet"
            "$DATA/eval/MBPP.parquet"
            "$DATA/eval/IFBench.parquet"
        )
        if [[ "$profile" == smoke ]]; then
            export EVAL_N_SAMPLES=1 EVAL_MAX_RESPONSE_LENGTH=1024
            export EVAL_MAX_NUM_SEQS=16 EVAL_GPU_MEMORY_UTILIZATION=0.35
            export EVAL_USE_TORCH_COMPILE=false EVAL_ENFORCE_EAGER=true
            mkdir -p "$RUN/smoke-eval"
            "$PYTHON_BIN" - "$RUN/smoke-eval" "${eval_data[@]}" <<'PY'
import sys
from pathlib import Path

import pyarrow.parquet as pq

destination = Path(sys.argv[1])
for filename in sys.argv[2:]:
    table = pq.read_table(filename)
    rows = {}
    for index, source in enumerate(table["data_source"].to_pylist()):
        if source != "imo-bench":
            rows.setdefault(source, index)
    pq.write_table(table.take(list(rows.values())), destination / Path(filename).name)
PY
            for index in "${!eval_data[@]}"; do
                eval_data[$index]="$RUN/smoke-eval/${eval_data[$index]##*/}"
            done
        fi
        EVAL_DATASETS_COLON="$(IFS=:; echo "${eval_data[*]}")"
        export EVAL_DATASETS_COLON
        if [[ "$profile" == table4 && "$CKPT_PATH" == "$FINAL_CKPT_DIR" && $# -eq 0 ]]; then
            exec 8>"$RUN/eval.lock"
            flock 8
            if [[ -s "$RUN/eval.done" ]]; then
                printf 'Evaluation already complete: %s\n' "$(<"$RUN/eval.done")"
                exit 0
            fi
            bash "$ROOT/upstream/eval.sh"
            result="$("$PYTHON_BIN" - "$RUN/eval/avg8" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
run = max(path.parent for path in root.glob("*/eval_plan.json"))
plan = json.loads((run / "eval_plan.json").read_text())
if plan["questions"] != 2729 or plan["samples_per_question"] != 8:
    raise ValueError("Expected the complete Table 4 Avg@8 evaluation")
with (run / "generations/0.jsonl").open(encoding="utf-8") as dump:
    count = sum(1 for line in dump if line.strip())
if count != 2729 * 8:
    raise ValueError(f"Expected 21832 evaluation samples, found {count}")
print(run)
PY
)"
            printf '%s\n' "$result" > "$RUN/eval.done.tmp"
            mv "$RUN/eval.done.tmp" "$RUN/eval.done"
            exit 0
        fi
        exec bash "$ROOT/upstream/eval.sh" "$@"
        ;;
    *) echo "Unknown action: $action" >&2; exit 2 ;;
esac
