#!/usr/bin/env python3
"""Verify canonical IFBench samples and report native, strict and loose Avg@8."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import subprocess

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from cmopd_eval_reward import score_ifbench


DATASET = Path(__file__).resolve().parent / "work/inputs/c-mopd/data/eval/IFBench.parquet"
QUESTIONS = 300
SAMPLES_PER_QUESTION = 8
SETTINGS = ("samples_per_question", "temperature", "top_p", "max_prompt_length",
            "max_response_length", "truncation", "ifbench_mode")


def canonical_questions():
    rows = pq.read_table(DATASET, columns=["data_source", "prompt", "reward_model"]).to_pylist()
    questions = []
    keys = set()
    for row in rows:
        ground_truth = row["reward_model"]["ground_truth"]
        reference = json.loads(ground_truth)
        key = str(reference["key"])
        if (row["data_source"] != "ifbench" or key in keys
                or row["prompt"] != [{"role": "user", "content": reference["prompt"]}]):
            raise ValueError(f"Invalid canonical IFBench prompt or key {key!r}")
        keys.add(key)
        questions.append((key, row["prompt"], ground_truth))
    if len(questions) != QUESTIONS:
        raise ValueError(f"Expected {QUESTIONS} canonical IFBench questions, found {len(questions)}")
    return questions


def measure(run, questions):
    plan = json.loads((run / "eval_plan.json").read_text(encoding="utf-8"))
    settings = {key: plan[key] for key in SETTINGS}
    mode = settings["ifbench_mode"]
    if settings["samples_per_question"] != SAMPLES_PER_QUESTION or settings["truncation"] != "error":
        raise ValueError(f"{run}: expected Avg@8 without prompt truncation")
    if mode not in {"strict", "loose"}:
        raise ValueError(f"{run}: unknown native IFBench scoring mode {mode!r}")
    if not plan["datasets"] or Path(plan["datasets"][-1]).resolve() != DATASET.resolve():
        raise ValueError(f"{run}: the canonical IFBench dataset must be last")
    tokenizer = AutoTokenizer.from_pretrained(plan["tokenizer"], local_files_only=True)
    total = QUESTIONS * SAMPLES_PER_QUESTION
    mixed = len(plan["datasets"]) > 1
    counts = Counter()
    lengths = []
    with subprocess.Popen(
        ["tail", "-n", str(total + 1), "--", str(run / "generations/0.jsonl")],
        stdout=subprocess.PIPE, text=True, encoding="utf-8",
    ) as tail:
        if mixed:
            preceding = json.loads(tail.stdout.readline())
            if preceding.get("gts") in {ground_truth for _, _, ground_truth in questions}:
                raise ValueError(f"{run}: unexpected IFBench sample before the canonical final block")
        for key, prompt, ground_truth in questions:
            tokens = tokenizer.apply_chat_template(
                prompt, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            )
            expected_prompt = tokenizer.decode(tokens, skip_special_tokens=True)
            for attempt in range(1, SAMPLES_PER_QUESTION + 1):
                line = tail.stdout.readline()
                if not line:
                    raise ValueError(f"{run}: missing output for IFBench key {key}, sample {attempt}")
                sample = json.loads(line)
                if sample.get("gts") != ground_truth or sample.get("input") != expected_prompt:
                    raise ValueError(f"{run}: prompt or ground truth mismatch at IFBench key {key}, sample {attempt}")
                if sample["score"] not in (0, 1):
                    raise ValueError(f"{run}: expected native binary score at IFBench key {key}, sample {attempt}")
                response = sample["output"]
                strict = int(score_ifbench(response, ground_truth, mode="strict"))
                loose = int(score_ifbench(response, ground_truth, mode="loose"))
                native = int(sample["score"])
                counts.update(native=native, strict=strict, loose=loose)
                counts["native_mismatches"] += native != (strict if mode == "strict" else loose)
                lengths.append(len(response))
        if tail.stdout.readline() or tail.wait() != 0:
            raise ValueError(f"{run}: unexpected additional outputs or unreadable generations")
    return {
        "experiment": plan["experiment"],
        "checkpoint": plan["checkpoint"],
        "run_directory": str(run.resolve()),
        "eval_settings": settings,
        "passed": {key: counts[key] for key in ("native", "strict", "loose")},
        "percent": {key: round(100 * counts[key] / total, 4) for key in ("native", "strict", "loose")},
        "native_mismatches": counts["native_mismatches"],
        "response_chars_median": median(lengths),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="completed directories containing eval_plan.json")
    args = parser.parse_args()
    try:
        questions = canonical_questions()
        runs = [measure(run, questions) for run in args.runs]
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps({
        "benchmark": "IFBench",
        "dataset": str(DATASET),
        "questions": QUESTIONS,
        "samples_per_question": SAMPLES_PER_QUESTION,
        "runs": runs,
    }, indent=2))


if __name__ == "__main__":
    main()
