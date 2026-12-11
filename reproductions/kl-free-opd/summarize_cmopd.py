#!/usr/bin/env python3
"""Report Table 4 Avg@8 from two completed native veRL evaluation runs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from summarize_math import TABLE_2, read_generations


BENCHMARKS = {
    **TABLE_2,
    "livecodebench/code_generation_lite": ("LCB v6", 175),
    "openai/openai_humaneval": ("HumanEval", 164),
    "google-research-datasets/mbpp": ("MBPP", 500),
    "ifbench": ("IFBench", 300),
}
PAPER_MOPD = (57.4, 50.5, 84.9, 92.5, 32.5, 58.2, 28.6, 84.8, 52.9, 40.6)
PAPER_CMOPD = (59.1, 52.4, 87.1, 93.3, 33.9, 58.7, 30.5, 86.6, 54.8, 42.5)


def measure(run):
    plan = json.loads((run / "eval_plan.json").read_text(encoding="utf-8"))
    n = plan["samples_per_question"]
    if n != 8:
        raise ValueError(f"Expected Avg@8 in {run}, found {n} samples per question")
    if plan["truncation"] != "error":
        raise ValueError("Table 4 evaluation must preserve complete prompts")
    tokenizer = AutoTokenizer.from_pretrained(plan["tokenizer"], local_files_only=True)
    generations = read_generations(run / "generations/0.jsonl")
    scores = defaultdict(list)
    for dataset in plan["datasets"]:
        rows = pq.read_table(dataset, columns=["data_source", "prompt", "reward_model"])
        for index, row in enumerate(rows.to_pylist()):
            source = row["data_source"]
            if source not in BENCHMARKS:
                raise ValueError(f"Unexpected benchmark {source!r} at {dataset}:{index}")
            expected = row["reward_model"]["ground_truth"]
            samples = [next(generations, None) for _ in range(n)]
            if any(item is None or item.get("gts") != expected for item in samples):
                raise ValueError(f"Incomplete or misaligned generations for {dataset}:{index}")
            tokens = tokenizer.apply_chat_template(
                row["prompt"], tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
            prompt = tokenizer.decode(tokens, skip_special_tokens=True)
            if any(item["input"] != prompt for item in samples):
                raise ValueError(f"Mismatched prompts for {dataset}:{index}")
            values = [item["score"] for item in samples]
            if any(value not in (0, 1) for value in values):
                raise ValueError(f"Expected binary task scores for {dataset}:{index}")
            scores[source].append(mean(values))

    if next(generations, None) is not None:
        raise ValueError(f"Extra generations after the last expected question in {run}")
    for source, (name, expected) in BENCHMARKS.items():
        if len(scores[source]) != expected:
            raise ValueError(f"Expected {expected} {name} questions, got {len(scores[source])}")
    return plan, [100 * mean(scores[source]) for source in BENCHMARKS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mopd", type=Path, help="MOPD eval directory containing eval_plan.json")
    parser.add_argument("cmopd", type=Path, help="C-MOPD eval directory containing eval_plan.json")
    args = parser.parse_args()
    try:
        baseline_plan, baseline = measure(args.mopd)
        consensus_plan, consensus = measure(args.cmopd)
        settings = (
            "datasets", "samples_per_question", "temperature", "top_p",
            "max_prompt_length", "truncation", "max_response_length", "reward_path",
            "reward_function", "reward_manager", "ifbench_mode",
        )
        baseline_settings = {key: baseline_plan[key] for key in settings if key in baseline_plan}
        consensus_settings = {key: consensus_plan[key] for key in settings if key in consensus_plan}
        if baseline_settings != consensus_settings:
            raise ValueError("Evaluation settings differ between the two methods")
        labels = [name for name, _ in BENCHMARKS.values()] + ["Macro Avg"]
        columns = [baseline, consensus, list(PAPER_MOPD), list(PAPER_CMOPD)]
        for values in columns:
            values.append(mean(values))
        comparisons = {}
        for label, (mopd, cmopd, paper_mopd, paper_cmopd) in zip(labels, zip(*columns), strict=True):
            comparisons[label] = {
                "mopd_percent": round(mopd, 4),
                "cmopd_percent": round(cmopd, 4),
                "gain_percentage_points": round(cmopd - mopd, 4),
                "paper_mopd_percent": round(paper_mopd, 4),
                "paper_cmopd_percent": round(paper_cmopd, 4),
            }
        print(json.dumps({"eval_settings": baseline_settings, "benchmarks": comparisons}, indent=2))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
