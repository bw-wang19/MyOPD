#!/usr/bin/env python3
"""Summarize the six paper math benchmarks from a native veRL evaluation dump."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean


TABLE_2 = {
    "aime": ("AIME24", 30),
    "aime25": ("AIME25", 30),
    "amc": ("AMC", 83),
    "math": ("MATH500", 500),
    "minerva": ("Minerva", 272),
    "olympiad_bench": ("OlympiadBench", 675),
}
DEFAULT_DATASET = Path(__file__).resolve().parent / "upstream/datasets/math_eval.parquet"


def read_generations(path):
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                generation = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
            if not isinstance(generation, dict):
                raise ValueError(f"Expected a JSON object on line {line_number} of {path}")
            yield generation


def summarize(generations_path, dataset_path, samples, smoke):
    import pyarrow.parquet as pq

    dataset = pq.read_table(dataset_path, columns=["data_source", "reward_model"])
    generations = read_generations(generations_path)
    scores = defaultdict(list)
    imo_questions = 0

    # The native eval runner disables validation shuffle and filtering, and veRL
    # dumps samples in order with all responses for each question consecutive.
    for index, question in enumerate(dataset.to_pylist(), 1):
        source = question["data_source"]
        if source not in TABLE_2 and source != "imo-bench":
            raise ValueError(f"Unexpected dataset source {source!r} at question {index}")
        expected_answer = question["reward_model"]["ground_truth"]
        prompt = None
        question_scores = []
        for _ in range(samples):
            generation = next(generations, None)
            if generation is None:
                raise ValueError(f"Generation dump ended early at question {index}")
            if not isinstance(generation.get("input"), str):
                raise ValueError(f"Invalid generation input at question {index}")
            if generation.get("gts") != expected_answer:
                raise ValueError(f"Ground-truth mismatch at question {index}. Check dataset and sample count.")
            if prompt is None:
                prompt = generation["input"]
            elif generation["input"] != prompt:
                raise ValueError(f"Multiple inputs at question {index}. Check sample count and dump order.")
            score = generation.get("score")
            if score not in (0, 1):
                raise ValueError(f"Expected a binary math score at question {index}, got {score!r}")
            question_scores.append(score)

        if source == "imo-bench":
            imo_questions += 1
        else:
            scores[source].append(mean(question_scores))

    if next(generations, None) is not None:
        raise ValueError("Generation dump contains more rows than the dataset and sample count imply")
    if not scores:
        raise ValueError("Generation dump contains no questions from the six paper benchmarks")

    full_coverage = all(len(scores.get(source, ())) == count for source, (_, count) in TABLE_2.items())
    benchmarks = {
        label: {"questions": len(scores[source]), "accuracy_percent": round(100 * mean(scores[source]), 4)}
        for source, (label, _) in TABLE_2.items()
        if source in scores
    }
    return {
        "scope": "six_benchmark_avg_at_8" if full_coverage and samples == 8 and not smoke else "smoke_or_partial",
        "samples_per_question": samples,
        "benchmarks": benchmarks,
        "macro_benchmark_count": len(benchmarks),
        "macro_average_percent": round(100 * mean(mean(benchmark) for benchmark in scores.values()), 4),
        "excluded_imo_bench_questions": imo_questions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generations", type=Path, help="Native generations/0.jsonl")
    parser.add_argument("--dataset", type=Path, help="Parquet used for this evaluation, in the original order")
    parser.add_argument("--samples", type=int, help="Samples per question, defaults to the eval plan or 8")
    parser.add_argument("--smoke", action="store_true", help="Label deliberately shortened evaluation as smoke")
    args = parser.parse_args()

    try:
        plan_path = args.generations.resolve().parent.parent / "eval_plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else {}
        planned_samples = plan.get("samples_per_question")
        if args.samples is not None and planned_samples is not None and args.samples != planned_samples:
            raise ValueError("--samples does not match eval_plan.json")
        samples = args.samples if args.samples is not None else plan.get("samples_per_question", 8)
        if type(samples) is not int or samples < 1:
            raise ValueError("Samples per question must be a positive integer")
        if args.smoke and args.samples is None and planned_samples is None:
            raise ValueError("Pass --samples for smoke evaluation without eval_plan.json")
        planned_datasets = plan.get("datasets", [])
        if len(planned_datasets) > 1:
            raise ValueError("This summary expects a single math evaluation Parquet")
        dataset = args.dataset or (Path(planned_datasets[0]) if planned_datasets else DEFAULT_DATASET)
        result = summarize(args.generations, dataset, samples, args.smoke)
        if plan:
            result["eval_settings"] = {
                key: plan[key]
                for key in ("temperature", "top_p", "max_prompt_length", "max_response_length")
                if key in plan
            }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ImportError, OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
