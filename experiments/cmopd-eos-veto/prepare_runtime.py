#!/usr/bin/env python3
"""Create an isolated pinned runtime; never modify reproduction/upstream."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
REPRO = ROOT.parents[1] / "reproductions/kl-free-opd"
REVISION = "98f57414ac6e1e9d8141f1a01cae8d4a0f23f21e"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Pinned upstream anchor changed: {old[:90]!r}")
    return text.replace(old, new, 1)


def configure_evaluator(text):
    temp = next(l for l in text.splitlines() if l.startswith("TEMPERATURE ="))
    text = replace_once(text, temp, temp + '\nTOP_P = float(os.environ.get("EVAL_TOP_P", "0.95"))\nTRUNCATION = "error"\nREWARD_PATH = Path(os.environ["EVAL_REWARD_PATH"]).resolve()')
    text = replace_once(text, '"reward_model.reward_manager=naive"', '"reward_model.reward_manager=batch"')
    text = replace_once(text, '"actor_rollout_ref.rollout.val_kwargs.top_p=1.0"', 'f"actor_rollout_ref.rollout.val_kwargs.top_p={TOP_P}"')
    text = replace_once(text, 'f"custom_reward_function.path={quote(ROOT / \'verl/verl/utils/reward_score/__init__.py\')}"', 'f"custom_reward_function.path={quote(REWARD_PATH)}"')
    text = replace_once(text, '"custom_reward_function.name=default_compute_score"', '"custom_reward_function.name=batch_compute_score"')
    text = replace_once(text, '"temperature": TEMPERATURE, "top_p": 1.0,', '"temperature": TEMPERATURE, "top_p": TOP_P,')
    text = replace_once(text, '"max_prompt_length": MAX_PROMPT, "max_response_length": MAX_RESPONSE,',
                        '"max_prompt_length": MAX_PROMPT, "max_response_length": MAX_RESPONSE,\n        "truncation": TRUNCATION, "reward_path": str(REWARD_PATH),\n        "reward_function": "batch_compute_score", "reward_manager": "batch", "ifbench_mode": "loose",')
    return text


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from eval_capture import configure_rollout, configure_trainer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPRO / "upstream", help="Existing pinned Git checkout")
    parser.add_argument("--output", type=Path, default=ROOT / "work/upstream")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists():
        raise SystemExit("Runtime already exists. Use a new --output; do not overwrite another experiment.")
    if not (source / ".git").exists():
        raise SystemExit("Prepare the pinned upstream checkout described in the README first")
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise SystemExit(f"Expected upstream {REVISION}, got {head}")
    archive = subprocess.check_output(["git", "-C", str(source), "archive", REVISION])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="step-runtime-", dir=output.parent) as temporary:
        stage = Path(temporary) / "upstream"
        stage.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            for member in tar.getmembers():
                name = Path(member.name)
                if name.is_absolute() or ".." in name.parts or member.issym() or member.islnk() or member.isdev():
                    raise ValueError("Unexpected archive member")
            tar.extractall(stage)
        route = stage / "verl/verl/workers/mopd_routing.py"
        if "def compute_consensus_scores(" not in route.read_text():
            raise ValueError("Missing pinned consensus interface")
        route.write_text(route.read_text() + '\n# Experiment-local entry point; original implementation above is retained.\nfrom verl.workers.eos_veto_worker import compute_scores as compute_consensus_scores\n')
        for src, dest in [("reward_policy.py", "eos_veto_policy.py"), ("worker.py", "eos_veto_worker.py"),
                          ("eval_capture.py", "eos_veto_capture.py")]:
            shutil.copyfile(ROOT / src, stage / "verl/verl/workers" / dest)
        for path, transform in [
            ("evaluation/run_eval.py", configure_evaluator),
            ("verl/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py", configure_rollout),
            ("verl/verl/trainer/ppo/ray_trainer.py", configure_trainer),
        ]:
            file = stage / path
            file.write_text(transform(file.read_text()))
        hashes = {str(f.relative_to(stage)): digest(f) for f in stage.rglob("*") if f.is_file()}
        manifest = {"upstream_revision": REVISION, "runtime_files": hashes,
                    "experiment_sources": {f.name: digest(f) for f in ROOT.glob("*.py")},
                    "reproduction_sources": {n: digest(REPRO / n) for n in ("cmopd_train_reward.py", "cmopd_eval_reward.py", "requirements.lock.txt")}}
        (stage / "eos-veto-runtime.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    print(json.dumps({"runtime": str(output), "revision": REVISION, "files": len(hashes)}))


if __name__ == "__main__":
    main()
