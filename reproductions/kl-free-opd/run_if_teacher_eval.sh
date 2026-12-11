#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$ROOT/work"
INPUTS="$WORK/inputs/c-mopd"
RUN="$WORK/cmopd-repro/if-teacher"
cd "$ROOT"
mkdir -p "$RUN/logs"

export PYTHON_BIN="$WORK/repro-env/bin/python"
export PYTHONPATH="$ROOT/upstream/verl${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$WORK/hf"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export WANDB_MODE=disabled WANDB_PROJECT=KL-Free-OPD-C-MOPD WANDB_DIR="$RUN/wandb"
export EXPERIMENT_NAME=if-teacher-table4-ifbench
export CKPT_PATH="$INPUTS/runtime/Qwen3-4B-IF-RL-Specialist"
export EVAL_TOKENIZER_PATH="$INPUTS/models/Qwen3-4B"
export EVAL_DATASETS_COLON="$INPUTS/data/eval/IFBench.parquet"
export EVAL_LOG_FILE="$RUN/logs/eval.log"
export EVAL_OUTPUT_ROOT="$RUN/eval"

export EVAL_N_SAMPLES=8 EVAL_TEMPERATURE=0.7 EVAL_TOP_P=0.95
export EVAL_MAX_PROMPT_LENGTH=1792 EVAL_MAX_RESPONSE_LENGTH=16384
export EVAL_TRUNCATION=error EVAL_ENABLE_THINKING=false
export EVAL_VAL_BATCH_SIZE=16 EVAL_MAX_NUM_SEQS=128
export EVAL_REWARD_PATH="$ROOT/cmopd_eval_reward.py"
export EVAL_REWARD_MANAGER=batch EVAL_REWARD_FUNCTION=batch_compute_score
export CMOPD_IFBENCH_MODE=loose CMOPD_CODE_WORKERS=8

# Reserve less generation memory when the evaluation shares the node.
export EVAL_SKIP_GPU_MEMORY_CHECK=0 EVAL_ALLOW_SHARED_GPUS=1
export EVAL_GPU_MEMORY_UTILIZATION="${EVAL_GPU_MEMORY_UTILIZATION:-0.25}"
export EVAL_ENFORCE_EAGER=true

exec bash "$ROOT/upstream/eval.sh" "$@"
