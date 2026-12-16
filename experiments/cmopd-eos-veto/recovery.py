"""Recovery of validated outputs when a wrapper was interrupted after publication."""
import json
from pathlib import Path
import subprocess
import uuid


def timing_receipt(run, phase):
    path = run / "attempts.jsonl"
    records = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    records = [x for x in records if x["phase"] == phase]
    return {"phase": phase, "exit_code": 0, "state": "complete", "recovered": True,
            "last_observed_process_exit_code": records[-1]["exit_code"] if records else None,
            "cumulative_wall_seconds": sum(x["wall_seconds"] for x in records) if records else None,
            "cumulative_gpu_seconds": sum(x["gpu_seconds"] for x in records) if records else None,
            "timing_scope": "observed completed wrapper attempts only; interrupted attempts may be missing"}


def recover_training(run, steps, write_json, summarize):
    marker = run / "checkpoints/latest_checkpointed_iteration.txt"
    if not marker.exists() or int(marker.read_text()) != steps:
        return False
    actor = run / "checkpoints" / f"global_step_{steps}" / "actor"
    if not actor.is_dir() or not any(actor.iterdir()):
        raise ValueError("Final checkpoint marker has no actor files")
    summary = summarize(run)  # Recheck complete step/rank coverage, including matching invariants.
    write_json(run / "reward-summary.json", summary)
    done = run / "train.done.json"
    if done.exists():
        receipt = json.loads(done.read_text())
        if receipt.get("exit_code") != 0 or receipt.get("state") != "complete":
            raise ValueError("Invalid existing training completion receipt")
    else:
        receipt = timing_receipt(run, "train")
        receipt["recovery_evidence"] = "final checkpoint files and complete reward step/rank records"
        write_json(done, receipt)
    write_json(run / "status.json", receipt)
    return True


def recover_evaluation(run, cfg, env, root, write_json):
    report_path = run / "evaluation.json"
    if not report_path.exists():
        return False
    report = json.loads(report_path.read_text())
    directory = Path(report["evaluation_directory"]).resolve()
    if not directory.is_relative_to((run / "eval").resolve()):
        raise ValueError("Existing evaluation report belongs to another run")
    candidate = run / ("evaluation-recheck-" + uuid.uuid4().hex + ".json")
    try:
        subprocess.run([cfg["python"], str(root / "summarize.py"), "eval", str(directory),
                        "--reproduction", cfg["reproduction"], "--output", str(candidate)],
                       env=env, check=True)
        if json.loads(candidate.read_text()) != report:
            raise ValueError("Existing evaluation no longer matches its raw data; preserve files and investigate")
    finally:
        candidate.unlink(missing_ok=True)
    receipt = timing_receipt(run, "eval")
    receipt["evaluation"] = str(directory)
    receipt["recovery_evidence"] = "raw generation coverage and IF rescoring reproduce the saved report"
    write_json(run / "eval.done.json", receipt)
    write_json(run / "status.json", receipt)
    return True
