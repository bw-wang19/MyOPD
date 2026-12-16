#!/usr/bin/env python3
"""Plan or run the isolated C-MOPD EOS-veto experiment. --dry-run never loads models."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from reward_policy import ARMS
from prepare_runtime import REVISION

ROOT = Path(__file__).resolve().parent
PATH_KEYS = ("reproduction", "runtime", "assets", "data", "runs", "python")
DEFAULTS = {"reproduction": "../../reproductions/kl-free-opd", "runtime": "work/upstream",
            "assets": "../../reproductions/kl-free-opd/work/inputs/c-mopd",
            "data": "work/data", "runs": "work/runs",
            "python": "../../reproductions/kl-free-opd/work/repro-env/bin/python",
            "gpus": "0,1,2,3", "steps": 300, "batch_size": 256,
            "save_freq": 50, "epsilon": 0.8, "position_bin_size": 256,
            "max_prompt_tokens": 1024, "max_response_tokens": 8192,
            "eval_max_prompt_tokens": 1792, "eval_max_response_tokens": 16384,
            "eos_token_ids": None}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_config(path):
    supplied = json.loads(path.read_text()) if path else {}
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    cfg = {**DEFAULTS, **supplied}
    for key in PATH_KEYS:
        cfg[key] = str((ROOT / cfg[key]).resolve())
    for key in ("steps", "batch_size", "save_freq", "position_bin_size", "max_prompt_tokens",
                "max_response_tokens", "eval_max_prompt_tokens", "eval_max_response_tokens"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 <= cfg["epsilon"] < float("inf"):
        raise ValueError("epsilon must be finite and nonnegative")
    gpus = cfg["gpus"].split(",")
    if not gpus or len(gpus) != len(set(gpus)) or any(not x.isdigit() for x in gpus):
        raise ValueError("gpus must be distinct comma-separated local device numbers")
    if cfg["batch_size"] % len(gpus):
        raise ValueError("batch_size must be divisible by the training GPU count")
    return cfg


def models(cfg):
    assets = Path(cfg["assets"])
    return {"student": assets / "models/Qwen3-4B",
            "math": assets / "models/Qwen3-4B-Non-Thinking-RL-Math-Step500",
            "code": assets / "models/Qwen3-4B-Non-Thinking-RL-Code-Step300",
            "if": assets / "runtime/Qwen3-4B-IF-RL-Specialist"}


def resolve_eos(cfg):
    if cfg["eos_token_ids"] is not None:
        ids = cfg["eos_token_ids"]
    else:
        file = models(cfg)["student"] / "generation_config.json"
        if not file.is_file():
            return None  # Planning remains available before model acquisition.
        ids = json.loads(file.read_text()).get("eos_token_id")
        ids = [ids] if isinstance(ids, int) else ids
    if not ids or any(not isinstance(i, int) or i < 0 for i in ids):
        raise ValueError("Set eos_token_ids to the actual generation stop-token IDs")
    return sorted(set(ids))


def verify_runtime(cfg):
    runtime = Path(cfg["runtime"])
    manifest = json.loads((runtime / "eos-veto-runtime.json").read_text())
    if manifest["upstream_revision"] != REVISION:
        raise ValueError("Wrong upstream revision")
    for name, value in manifest["experiment_sources"].items():
        if sha256(ROOT / name) != value:
            raise ValueError("Experiment code changed; prepare a new isolated runtime")
    for name, value in manifest["reproduction_sources"].items():
        if sha256(Path(cfg["reproduction"]) / name) != value:
            raise ValueError(f"Reproduction callback changed: {name}")
    # Validate the entire runtime, excluding files created after installation.
    for name, value in manifest["runtime_files"].items():
        if sha256(runtime / name) != value:
            raise ValueError(f"Runtime file changed: {name}")
    return manifest


def preflight(cfg):
    import torch
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    runtime = verify_runtime(cfg)
    model_paths = models(cfg)
    vocab = None
    for name, path in model_paths.items():
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        current = tokenizer.get_vocab()
        if vocab is not None and current != vocab:
            raise ValueError(f"Token-ID mapping differs for {name}")
        vocab = current
        if not list(path.glob("*.safetensors")):
            raise ValueError(f"Missing local model weights: {name}")
    eos = resolve_eos(cfg)
    if eos is None or any(i not in set(vocab.values()) for i in eos):
        raise ValueError("EOS IDs are missing from the shared vocabulary")
    data = Path(cfg["data"])
    split = json.loads((data / "split.json").read_text())
    if split["max_prompt_tokens"] != cfg["max_prompt_tokens"]:
        raise ValueError("Training prompt limit differs from the prepared split")
    for name, value in split["files"].items():
        if sha256(data / name) != value:
            raise ValueError(f"Dataset changed: {name}")
    eval_names = ("table4-math.parquet", "livecodebench_v6.parquet", "HumanEval.parquet", "MBPP.parquet", "IFBench.parquet")
    counts = [pq.read_metadata(Path(cfg["assets"]) / "data/eval" / n).num_rows for n in eval_names]
    if counts != [1590, 175, 164, 500, 300]:
        raise ValueError(f"Wrong evaluation coverage: {counts}")
    if not Path(cfg["python"]).is_file():
        raise ValueError("Missing reproduction Python environment")
    if not torch.cuda.is_available():
        raise ValueError("CUDA is required for training/evaluation; local unit tests need no CUDA")
    if torch.cuda.device_count() != len(cfg["gpus"].split(",")):
        raise ValueError("Visible GPU count differs from configured gpus")
    judges = Path(cfg["reproduction"]) / "work/cmopd-judge"
    if not (judges / "IFBench/evaluation_lib.py").is_file():
        raise ValueError("Run the reproduction setup_cmopd_judges.sh first")
    return {"upstream": runtime["upstream_revision"], "cuda_devices": torch.cuda.device_count(),
            "eos_token_ids": eos, "train_rows": split["training_rows"], "eval_questions": sum(counts)}


def build_plan(cfg, action, arm, seed, profile="full", resume=False):
    if arm not in ARMS or seed < 0:
        raise ValueError("Invalid arm or seed")
    runtime = Path(cfg["runtime"])
    run = Path(cfg["runs"]) / profile / f"{arm}-seed{seed}"
    model_paths = models(cfg)
    smoke = profile == "smoke"
    gpus = len(cfg["gpus"].split(","))
    batch = max(gpus, 12 // gpus * gpus) if smoke else cfg["batch_size"]
    response = 256 if smoke else cfg["max_response_tokens"]
    steps = 1 if smoke else cfg["steps"]
    quote = lambda x: json.dumps(str(x), ensure_ascii=False)
    eos = resolve_eos(cfg)
    env = {"PYTHON_BIN": cfg["python"], "CUDA_VISIBLE_DEVICES": cfg["gpus"],
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WANDB_MODE": "disabled",
           "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
           "PYTHONPATH": str(runtime / "verl"),
           "OMP_NUM_THREADS": "1", "RAY_USAGE_STATS_ENABLED": "0",
           "PROJECT_NAME": "step-eos-veto", "EXPERIMENT_NAME": run.name,
           "N_GPUS": str(gpus), "PARALLEL_SIZE": "1",
           "ACTOR_MODEL_PATH": str(model_paths["student"]),
           "MATH_TEACHER_PATH": str(model_paths["math"]), "CODE_TEACHER_PATH": str(model_paths["code"]),
           "FINAL_CKPT_DIR": str(run / "checkpoints"), "LOG_DIR": str(run / "logs"),
           "VALIDATION_DIR": str(run / "validation"), "WANDB_DIR": str(run / "wandb"),
           "TRAIN_DATASET": str(Path(cfg["data"]) / ("smoke.parquet" if smoke else "train.parquet")),
           "EVAL_DATASETS_COLON": str(Path(cfg["data"]) / "diagnostic.parquet"),
           "LEARNING_RATE": "1e-6", "MINI_BATCH_SIZE": str(batch), "MODEL_DTYPE": "bfloat16",
           "MAX_PROMPT_LENGTH": str(cfg["max_prompt_tokens"]), "MAX_RESP_LENGTH": str(response),
           "MAX_VAL_RESP_LENGTH": str(response), "PPO_MAX_TOKEN_LEN_PER_GPU": "12288",
           "LOG_PROB_MAX_TOKEN_LEN_PER_GPU": "12288", "REWARD_MAX_TOKEN_LEN_PER_GPU": "12288",
           "VLLM_GPU_MEMORY_UTILIZATION": "0.35", "TOTAL_EPOCHS": "100",
           "SAVE_FREQ": str(1 if smoke else cfg["save_freq"]), "TEST_FREQ": "-1",
           "CONSENSUS_EPSILON": str(cfg["epsilon"])}
    teachers = "{" + ",".join(n + ":" + quote(model_paths[n]) for n in ("math", "code", "if")) + "}"
    intervention = {"arm": arm, "seed": seed, "position_bin_size": cfg["position_bin_size"],
                    "eos_token_ids": eos or [], "metrics_dir": str(run / "reward-metrics")}
    hydra_map = "{" + ",".join(k + ":" + json.dumps(v) for k, v in intervention.items()) + "}"
    cmd = ["bash", str(runtime / "C-MOPD.sh"),
           "algorithm.adv_estimator=token_reward_direct", "algorithm.use_kl_in_reward=False",
           "actor_rollout_ref.actor.use_kl_loss=False", "actor_rollout_ref.actor.entropy_coeff=0",
           "actor_rollout_ref.actor.loss_agg_mode=token-mean", "actor_rollout_ref.actor.ppo_epochs=1",
           "actor_rollout_ref.actor.fsdp_config.model_dtype=fp32",
           "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
           "actor_rollout_ref.actor.fsdp_config.param_offload=False",
           "actor_rollout_ref.rollout.enforce_eager=True", "actor_rollout_ref.rollout.max_num_seqs=64",
           "actor_rollout_ref.rollout.top_p=1.0", "actor_rollout_ref.rollout.top_k=-1",
           "actor_rollout_ref.rollout.ignore_eos=False", f"++actor_rollout_ref.rollout.seed={seed}",
           "actor_rollout_ref.rollout.binary_opd=False", f"data.seed={seed}",
           "data.dataloader_num_workers=0", "data.filter_overlong_prompts_workers=4",
           f"++reward_model.teachers={teachers}", "++reward_model.ability_to_teacher={math:math,code:code,if:if}",
           f"++reward_model.eos_veto={hydra_map}",
           f"custom_reward_function.path={quote(Path(cfg['reproduction']) / 'cmopd_train_reward.py')}",
           f"trainer.total_training_steps={steps}", "trainer.max_actor_ckpt_to_keep=10",
           "trainer.resume_mode=" + ("auto" if resume else "disable"),
           "trainer.logger=[console]", f"hydra.run.dir={quote(run / 'hydra')}",
           "+ray_kwargs.ray_init.object_store_memory=2147483648", "+ray_kwargs.ray_init.num_cpus=24"]
    if action == "eval":
        env.update({"CKPT_PATH": str(run / "checkpoints" / f"global_step_{steps}" / "actor"),
                    "EVAL_OUTPUT_ROOT": str(run / "eval"), "EVAL_CACHE_ROOT": str(run / "eval-models"),
                    "EVAL_LOG_FILE": str(run / "logs/eval.log"),
                    "EVAL_REWARD_PATH": str(Path(cfg["reproduction"]) / "cmopd_eval_reward.py"),
                    "CMOPD_IFBENCH_MODE": "loose", "CMOPD_CODE_WORKERS": "8",
                    "CMOPD_JUDGE_DIR": str(Path(cfg["reproduction"]) / "work/cmopd-judge"),
                    "EVAL_TEMPERATURE": "0.7", "EVAL_TOP_P": "0.95", "EVAL_N_SAMPLES": "1" if smoke else "8",
                    "EVAL_MAX_PROMPT_LENGTH": str(cfg["eval_max_prompt_tokens"]),
                    "EVAL_MAX_RESPONSE_LENGTH": "256" if smoke else str(cfg["eval_max_response_tokens"]),
                    "EVAL_VAL_BATCH_SIZE": "16", "EVAL_MAX_NUM_SEQS": "64",
                    "EVAL_GPU_MEMORY_UTILIZATION": "0.55", "EVAL_ALLOW_SHARED_GPUS": "0",
                    "EVAL_SKIP_GPU_MEMORY_CHECK": "0"})
        evaldir = Path(cfg["assets"]) / "data/eval"
        names = ("table4-math.parquet", "livecodebench_v6.parquet", "HumanEval.parquet", "MBPP.parquet", "IFBench.parquet")
        env["EVAL_DATASETS_COLON"] = ":".join(str(evaldir / name) for name in names)
        cmd = ["bash", str(runtime / "eval.sh")]
    return {"schema": 1, "action": action, "arm": arm, "seed": seed, "profile": profile,
            "steps": steps, "run": str(run), "command": cmd, "environment": env,
            "config": cfg, "eos_token_ids": eos}


@contextmanager
def exclusive_lock(path):
    import fcntl
    with Path(path).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This experiment run is already active") from None
        yield


def prepare_smoke_evaluation(plan):
    import pyarrow.parquet as pq
    directory = Path(plan["run"]) / "eval-smoke-data"
    directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    for source in plan["environment"]["EVAL_DATASETS_COLON"].split(":"):
        table = pq.read_table(source)
        selected = {}
        for index, label in enumerate(table["data_source"].to_pylist()):
            selected.setdefault(label, index)
        subset = table.take(list(selected.values()))
        output = directory / Path(source).name
        if output.exists():
            if not pq.read_table(output).equals(subset):
                raise ValueError("Existing smoke evaluation data changed")
        else:
            pq.write_table(subset, output)
        outputs.append(str(output))
    plan["environment"]["EVAL_DATASETS_COLON"] = ":".join(outputs)


def execute(plan, resume, config_path):
    run = Path(plan["run"])
    cfg = plan["config"]
    env = {**os.environ, **plan["environment"]}
    check_cmd = [cfg["python"], str(ROOT / "run.py")]
    if config_path:
        check_cmd += ["--config", str(config_path.resolve())]
    check_cmd += ["preflight"]
    subprocess.run(check_cmd, env=env, check=True)
    run.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(run / "run.lock"):
        signature = {"arm": plan["arm"], "seed": plan["seed"], "profile": plan["profile"],
                     "config": cfg, "eos_token_ids": plan["eos_token_ids"],
                     "runtime_manifest_sha256": sha256(Path(cfg["runtime"]) / "eos-veto-runtime.json"),
                     "split_sha256": sha256(Path(cfg["data"]) / "split.json")}
        signature_path = run / "experiment.json"
        if signature_path.exists():
            if json.loads(signature_path.read_text()) != signature:
                raise ValueError("Existing run configuration differs; use a new runs directory")
            if plan["action"] == "train" and not resume:
                raise ValueError("Run already exists; use --resume or a new runs directory")
        elif plan["action"] != "train":
            raise ValueError("Evaluation requires the matching training manifest")
        else:
            atomic_json(signature_path, signature)
        if plan["action"] == "eval" and plan["profile"] == "smoke":
            prepare_smoke_evaluation(plan)
            env.update(plan["environment"])
        atomic_json(run / (plan["action"] + "-plan.json"), plan)
        from recovery import recover_training, recover_evaluation
        from summarize import summarize_metrics
        marker = run / "checkpoints/latest_checkpointed_iteration.txt"
        if plan["action"] == "train":
            if recover_training(run, plan["steps"], atomic_json, summarize_metrics):
                print("Matching final checkpoint and metrics verified; completion receipt ready")
                return
        else:
            if not recover_training(run, plan["steps"], atomic_json, summarize_metrics):
                raise ValueError("Training has not reached the declared final step")
            if recover_evaluation(run, cfg, env, ROOT, atomic_json):
                print("Existing evaluation revalidated; completion receipt ready")
                return
        started = time.time()
        atomic_json(run / "status.json", {"phase": plan["action"], "state": "running", "start_time": started})
        (run / "logs").mkdir(exist_ok=True)
        with (run / "logs" / (plan["action"] + "-wrapper.log")).open("a") as log:
            result = subprocess.run(plan["command"], env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        receipt = {"phase": plan["action"], "exit_code": result.returncode,
                   "wall_seconds": time.time() - started, "allocated_visible_gpus": len(cfg["gpus"].split(",")),
                   "note": "GPU-seconds below are allocated wall time, not measured accelerator utilization"}
        receipt["gpu_seconds"] = receipt["wall_seconds"] * receipt["allocated_visible_gpus"]
        with (run / "attempts.jsonl").open("a") as attempts:
            attempts.write(json.dumps({"started_at": started, **receipt}) + "\n")
        prior = [json.loads(line) for line in (run / "attempts.jsonl").read_text().splitlines()]
        receipt["cumulative_wall_seconds"] = sum(x["wall_seconds"] for x in prior if x["phase"] == plan["action"])
        receipt["cumulative_gpu_seconds"] = sum(x["gpu_seconds"] for x in prior if x["phase"] == plan["action"])
        receipt["timing_scope"] = "completed wrapper attempts including failures; abruptly killed wrappers may be missing"
        receipt["state"] = "process_finished_pending_verification" if result.returncode == 0 else "failed"
        atomic_json(run / "status.json", receipt)
        if result.returncode:
            raise RuntimeError(f"{plan['action']} failed, exit={result.returncode}; inspect {run / 'logs'}")
        if plan["action"] == "train":
            if not marker.exists() or int(marker.read_text()) != plan["steps"]:
                raise ValueError("Process exited without the expected final checkpoint")
            from summarize import summarize_metrics
            atomic_json(run / "reward-summary.json", summarize_metrics(run))
        else:
            evaluations = sorted((run / "eval").glob("avg*/*/eval_plan.json"), key=lambda p: p.stat().st_mtime_ns)
            if not evaluations:
                raise ValueError("Evaluation did not create eval_plan.json")
            evaluation = evaluations[-1].parent
            # Validate full output coverage and re-score IF strict/loose before success.
            subprocess.run([cfg["python"], str(ROOT / "summarize.py"), "eval", str(evaluation),
                            "--reproduction", cfg["reproduction"], "--output", str(run / "evaluation.json")], env=env, check=True)
            receipt["state"] = "complete"
            atomic_json(run / "eval.done.json", {"evaluation": str(evaluation), **receipt})
        if plan["action"] == "train":
            receipt["state"] = "complete"
            atomic_json(run / "train.done.json", receipt)
        atomic_json(run / "status.json", receipt)
        print(json.dumps(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("preflight")
    for action in ("train", "eval"):
        p = sub.add_parser(action)
        p.add_argument("--arm", choices=ARMS, required=True)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--profile", choices=("smoke", "full"), default="full")
        p.add_argument("--resume", action="store_true")
        p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("matrix")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--profile", choices=("smoke", "full"), default="full")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
        if args.action == "preflight":
            os.environ["CUDA_VISIBLE_DEVICES"] = cfg["gpus"]
            print(json.dumps(preflight(cfg)))
            return
        pairs = [(args.arm, args.seed)] if args.action != "matrix" else [(a, s) for s in args.seeds for a in args.arms]
        actions = (args.action,) if args.action != "matrix" else ("train", "eval")
        for arm, seed in pairs:
            for action in actions:
                plan = build_plan(cfg, action, arm, seed, args.profile, args.resume)
                if args.dry_run:
                    print(json.dumps(plan, indent=2))
                else:
                    execute(plan, args.resume, args.config)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
