#!/usr/bin/env python3
"""Verify evaluation coverage, rescore IF, and compare paired seeds without pooling attempts."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import random
from statistics import mean, median, stdev
import sys

SOURCES = {
    "aime": ("AIME24", 30), "aime25": ("AIME25", 30), "amc": ("AMC", 83),
    "math": ("MATH500", 500), "minerva": ("Minerva", 272), "olympiad_bench": ("OlympiadBench", 675),
    "livecodebench/code_generation_lite": ("LCB v6", 175),
    "openai/openai_humaneval": ("HumanEval", 164), "google-research-datasets/mbpp": ("MBPP", 500),
    "ifbench": ("IFBench", 300)}
MATH = ["AIME24", "AIME25", "AMC", "MATH500", "Minerva", "OlympiadBench"]
CODE = ["LCB v6", "HumanEval", "MBPP"]


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_module(path):
    spec = importlib.util.spec_from_file_location("eos_veto_eval_judge", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def summarize_eval(directory, reproduction):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    directory, reproduction = Path(directory), Path(reproduction)
    plan = json.loads((directory / "eval_plan.json").read_text())
    n = plan["samples_per_question"]
    if n not in (1, 8) or plan["truncation"] != "error" or plan.get("ifbench_mode") != "loose":
        raise ValueError("Expected Avg@1 smoke or Avg@8, complete prompts, native loose scoring")
    if plan["temperature"] != 0.7 or plan["top_p"] != 0.95:
        raise ValueError("Unexpected evaluation sampling settings")
    tokenizer = AutoTokenizer.from_pretrained(plan["tokenizer"], local_files_only=True, trust_remote_code=False)
    judge = load_module(reproduction / "cmopd_eval_reward.py")
    samples = iter(read_jsonl(directory / "generations/0.jsonl"))
    questions = []
    seen = set()
    counts = Counter()
    all_chars, all_tokens = [], []
    constraint = defaultdict(lambda: Counter(total=0, failed_strict=0, failed_loose=0))
    dataset_hashes = {}
    for dataset in plan["datasets"]:
        dataset_hashes[Path(dataset).name] = file_hash(dataset)
        for index, row in enumerate(pq.read_table(dataset, columns=["data_source", "prompt", "reward_model"]).to_pylist()):
            source = row["data_source"]
            if source not in SOURCES:
                raise ValueError(f"Unknown evaluation source {source}")
            label, _ = SOURCES[source]
            encoded = tokenizer.apply_chat_template(row["prompt"], tokenize=True,
                                                    add_generation_prompt=True, enable_thinking=False)
            expected_input = tokenizer.decode(encoded, skip_special_tokens=True)
            target = row["reward_model"]["ground_truth"]
            qid = hashlib.sha256(json.dumps([source, row["prompt"], target], sort_keys=True,
                                            ensure_ascii=False).encode()).hexdigest()
            if qid in seen:
                raise ValueError("Duplicate canonical evaluation question")
            seen.add(qid)
            values, strict, chars, tokens, generated, stopped, capped = [], [], [], [], [], [], []
            for _ in range(n):
                item = next(samples, None)
                if item is None or item.get("gts") != target or item.get("input") != expected_input:
                    raise ValueError(f"Missing/misaligned evaluation sample at {Path(dataset).name}:{index}")
                if item.get("score") not in (0, 1):
                    raise ValueError("Expected a binary task score")
                response = item["output"]
                values.append(item["score"])
                chars.append(len(response))
                tokens.append(len(tokenizer.encode(response, add_special_tokens=False)))
                actual = item.get("eos_veto_generated_tokens")
                stop = item.get("eos_veto_stopped")
                cap = item.get("eos_veto_hit_length_cap")
                if not isinstance(actual, int) or actual < 0 or stop not in (0, 1) or cap not in (0, 1) or stop + cap != 1:
                    raise ValueError("Missing or invalid native generation metadata; use the isolated evaluator")
                generated.append(actual)
                stopped.append(stop)
                capped.append(cap)
                if source == "ifbench":
                    reference = json.loads(target) if isinstance(target, str) else target
                    lib = judge._ifbench()
                    example = lib.InputExample(key=int(reference["key"]), prompt=reference["prompt"],
                                               instruction_id_list=reference["instruction_id_list"],
                                               kwargs=[{k: v for k, v in (a or {}).items() if v is not None}
                                                       for a in reference["kwargs"]])
                    results = {mode: getattr(lib, "test_instruction_following_" + mode)(
                        example, {example.prompt: response}) for mode in ("strict", "loose")}
                    loose = int(results["loose"].follow_all_instructions)
                    if loose != values[-1]:
                        raise ValueError("Native loose score differs from independent IF rescore")
                    strict.append(int(results["strict"].follow_all_instructions))
                    for j, instruction in enumerate(example.instruction_id_list):
                        constraint[instruction]["total"] += 1
                        for mode in ("strict", "loose"):
                            constraint[instruction]["failed_" + mode] += not results[mode].follow_instruction_list[j]
            counts[label] += 1
            questions.append({"id": qid, "benchmark": label, "score": mean(values),
                              "strict": mean(strict) if strict else None,
                              "chars": chars, "retokenized_lengths": tokens,
                              "generated_tokens": generated, "stopped": stopped, "hit_length_cap": capped})
    if next(samples, None) is not None:
        raise ValueError("Extra evaluation samples after the expected coverage")
    expected = {label: count if n == 8 else 1 for label, count in SOURCES.values()}
    if dict(counts) != expected:
        raise ValueError(f"Incomplete benchmark coverage: {dict(counts)}")
    benchmark = {name: 100 * mean(q["score"] for q in questions if q["benchmark"] == name) for name in expected}
    ifrows = [q for q in questions if q["benchmark"] == "IFBench"]
    return {"schema": 1, "evaluation_directory": str(directory.resolve()), "settings": {
                k: plan[k] for k in ("samples_per_question", "temperature", "top_p", "max_prompt_length",
                                     "max_response_length", "truncation", "ifbench_mode")},
            "dataset_sha256": dataset_hashes, "questions": questions, "benchmark_percent": benchmark,
            "macro_percent": mean(benchmark.values()), "math_mean_percent": mean(benchmark[x] for x in MATH),
            "code_mean_percent": mean(benchmark[x] for x in CODE),
            "if_strict_percent": 100 * mean(q["strict"] for q in ifrows),
            "if_chars_median": median(x for q in ifrows for x in q["chars"]),
            "if_retokenized_length_median": median(x for q in ifrows for x in q["retokenized_lengths"]),
            "constraint_failures": {k: dict(v) for k, v in sorted(constraint.items())},
            "normal_termination_rate": mean(x for q in questions for x in q["stopped"]),
            "length_cap_rate": mean(x for q in questions for x in q["hit_length_cap"]),
            "if_normal_termination_rate": mean(x for q in ifrows for x in q["stopped"]),
            "if_length_cap_rate": mean(x for q in ifrows for x in q["hit_length_cap"]),
            "if_generated_token_median": median(x for q in ifrows for x in q["generated_tokens"]),
            "length_note": "Native vLLM token counts include sampled stop tokens; finish_reason distinguishes normal stop and length cap. Retokenized lengths are also retained separately."}


def paired_bootstrap(differences, seed=42, repetitions=2000):
    if not differences:
        raise ValueError("No paired questions")
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(repetitions))
    return [100 * means[int(.025 * (repetitions - 1))], 100 * means[int(.975 * (repetitions - 1))]]


def compare_runs(runs, baseline, min_seeds=3):
    grouped = defaultdict(dict)
    common = None
    for directory in map(Path, runs):
        manifest = json.loads((directory / "experiment.json").read_text())
        if manifest["profile"] != "full":
            raise ValueError("Smoke results cannot enter the scientific comparison")
        result = json.loads((directory / "evaluation.json").read_text())
        if result["settings"]["samples_per_question"] != 8:
            raise ValueError("Scientific comparison requires Avg@8")
        receipt = json.loads((directory / "train.done.json").read_text())
        if receipt["exit_code"] != 0:
            raise ValueError("Incomplete training run")
        config = {k: v for k, v in manifest["config"].items() if k not in ("runs",)}
        protocol = (config, manifest["split_sha256"], manifest["runtime_manifest_sha256"],
                    result["settings"], result["dataset_sha256"])
        if common is not None and common != protocol:
            raise ValueError("Compared runs differ in data, code or training/evaluation protocol")
        common = protocol
        arm, seed = manifest["arm"], manifest["seed"]
        if seed in grouped[arm]:
            raise ValueError(f"Duplicate arm/seed: {arm}/{seed}")
        grouped[arm][seed] = result
    if baseline not in grouped or len(grouped[baseline]) < min_seeds:
        raise ValueError("Missing baseline or insufficient completed training seeds")
    seeds = set(grouped[baseline])
    comparisons = {}
    for arm, results in sorted(grouped.items()):
        if set(results) != seeds:
            raise ValueError(f"Unmatched training seeds for {arm}")
        deltas = []
        for seed in sorted(seeds):
            a, b = results[seed], grouped[baseline][seed]
            qa = {q["id"]: q for q in a["questions"]}
            qb = {q["id"]: q for q in b["questions"]}
            if set(qa) != set(qb):
                raise ValueError("Unmatched canonical evaluation questions")
            differences = [qa[k]["score"] - qb[k]["score"] for k in sorted(qa)
                           if qa[k]["benchmark"] == "IFBench"]
            deltas.append({"seed": seed, "macro_pp": a["macro_percent"] - b["macro_percent"],
                           "math_pp": a["math_mean_percent"] - b["math_mean_percent"],
                           "code_pp": a["code_mean_percent"] - b["code_mean_percent"],
                           "if_loose_pp": 100 * mean(differences),
                           "if_strict_pp": a["if_strict_percent"] - b["if_strict_percent"],
                           "if_question_bootstrap_95ci_pp": paired_bootstrap(differences, seed),
                           "if_chars_median": a["if_chars_median"]})
        comparisons[arm] = {"per_seed": deltas, "mean_delta": {
            k: mean(d[k] for d in deltas) for k in ("macro_pp", "math_pp", "code_pp", "if_loose_pp", "if_strict_pp")},
            "if_loose_between_seed_std_pp": stdev(d["if_loose_pp"] for d in deltas) if len(deltas) > 1 else None}
    return {"baseline": baseline, "training_seeds": sorted(seeds), "comparisons": comparisons,
            "uncertainty_note": "Question bootstrap is conditional on each checkpoint pair; training-seed variation is reported separately. No inference of universal improvement."}


def summarize_metrics(run):
    run = Path(run)
    manifest = json.loads((run / "experiment.json").read_text())
    steps = 1 if manifest["profile"] == "smoke" else manifest["config"]["steps"]
    ranks = len(manifest["config"]["gpus"].split(","))
    records, duplicates = {}, 0
    for path in sorted((run / "reward-metrics").glob("*.jsonl"), key=lambda x: x.stat().st_mtime_ns):
        for record in read_jsonl(path):
            key = (record["step"], record["rank"])
            if key in records:
                duplicates += 1
            records[key] = record  # Later process file wins for repeated resumed steps.
    expected = {(s, r) for s in range(1, steps + 1) for r in range(ranks)}
    if set(records) != expected:
        raise ValueError(f"Missing/unexpected reward step/rank records: expected {len(expected)}, found {len(records)}")
    totals = defaultdict(Counter)
    for record in records.values():
        for row in record["buckets"]:
            totals[(row["domain"], row["position_bin"])].update({k: v for k, v in row.items() if k not in ("domain", "position_bin")})
        for row in record["strata"]:
            if record["arm"] in ("random_mask", "eos_protect") and row["actual_kept"] != row["consensus_kept"]:
                raise ValueError("Effective-token matching invariant failed")
    buckets = []
    for (domain, position), value in sorted(totals.items()):
        row = dict(value)
        row.update(domain=domain, position_bin=position)
        row["zero_fraction"] = 1 - value["actual_kept"] / value["valid"] if value["valid"] else None
        row["positive_eos_veto_fraction"] = (value["sampled_eos_positive_vetoed"] / value["sampled_eos_positive"]
                                                if value["sampled_eos_positive"] else None)
        buckets.append(row)
    return {"arm": manifest["arm"], "seed": manifest["seed"], "buckets": buckets,
            "resumed_duplicate_records_replaced": duplicates, "verified_step_rank_records": len(records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("eval")
    p.add_argument("directory", type=Path)
    p.add_argument("--reproduction", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("compare")
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--baseline", default="consensus")
    p.add_argument("--min-seeds", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("metrics")
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Output exists; choose a new report path")
        if args.command == "eval":
            result = summarize_eval(args.directory, args.reproduction)
        elif args.command == "compare":
            if args.min_seeds < 1:
                raise ValueError("min-seeds must be positive")
            result = compare_runs(args.runs, args.baseline, args.min_seeds)
        else:
            result = summarize_metrics(args.run)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        print(str(args.output))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
