#!/usr/bin/env python3
"""Split prepared reproduction training prompts, keeping prompt duplicates together."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random


def prompt_key(prompt):
    if hasattr(prompt, "tolist"):
        prompt = prompt.tolist()
    return hashlib.sha256(json.dumps(prompt, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def split_indices(rows, per_domain, seed):
    groups = defaultdict(lambda: defaultdict(list))
    seen_domains = {}
    for i, row in enumerate(rows):
        domain = str(row["ability"])
        if domain not in ("math", "code", "if") or "ifbench" in str(row.get("data_source", "")).lower():
            raise ValueError("Use prepared training data, never IFBench, for diagnostics")
        key = prompt_key(row["prompt"])
        if key in seen_domains and seen_domains[key] != domain:
            raise ValueError("Duplicate prompt crosses domains; resolve upstream before splitting")
        seen_domains[key] = domain
        groups[domain][key].append(i)
    if set(groups) != {"math", "code", "if"}:
        raise ValueError("All three domains are required")
    rng = random.Random(seed)
    heldout, representatives = set(), []
    for domain in sorted(groups):
        keys = sorted(groups[domain])
        if len(keys) <= per_domain:
            raise ValueError(f"Not enough unique {domain} prompts")
        for key in rng.sample(keys, per_domain):
            heldout.update(groups[domain][key])
            representatives.append(groups[domain][key][0])
    train = [i for i in range(len(rows)) if i not in heldout]
    return train, sorted(representatives), sorted(heldout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True, help="Local Qwen3 student tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-domain", type=int, default=150)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    args = parser.parse_args()
    if args.per_domain < 1 or args.output.exists():
        parser.error("per-domain must be positive and output must be a new directory")
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    table = pq.read_table(args.input)
    tokenizer = AutoTokenizer.from_pretrained(args.student, local_files_only=True, trust_remote_code=False)
    rows = table.to_pylist()
    eligible = []
    for i, row in enumerate(rows):
        tokens = tokenizer.apply_chat_template(row["prompt"], tokenize=True,
                                               add_generation_prompt=True, enable_thinking=False)
        if len(tokens) <= args.max_prompt_tokens:
            eligible.append(i)
    table = table.take(eligible)
    rows = table.to_pylist()
    train, diagnostic, heldout = split_indices(rows, args.per_domain, args.seed)
    if not train:
        raise ValueError("Empty training partition")
    # Construct smoke independently per domain, without adding diagnostic items.
    smoke = []
    counts = Counter()
    for i in train:
        domain = rows[i]["ability"]
        if counts[domain] < 8:
            smoke.append(i)
            counts[domain] += 1
    args.output.mkdir(parents=True)
    import pyarrow as pa
    for name, indices in [("train.parquet", train), ("diagnostic.parquet", diagnostic), ("smoke.parquet", smoke)]:
        partition = table.take(indices)
        label = "diagnostic" if name == "diagnostic.parquet" else "train"
        split_column = pa.array([label] * len(indices))
        if "split" in partition.column_names:
            partition = partition.set_column(partition.column_names.index("split"), "split", split_column)
        else:
            partition = partition.append_column("split", split_column)
        pq.write_table(partition, args.output / name)
    manifest = {"input": str(args.input.resolve()),
                "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                "seed": args.seed, "per_domain": args.per_domain,
                "max_prompt_tokens": args.max_prompt_tokens,
                "filtered_long_prompts": len(eligible) != pq.read_metadata(args.input).num_rows,
                "training_rows": len(train), "diagnostic_rows": len(diagnostic),
                "heldout_duplicate_rows_removed": len(heldout),
                "diagnostic_prompt_hashes": [prompt_key(rows[i]["prompt"]) for i in diagnostic],
                "files": {name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
                          for name in ("train.parquet", "diagnostic.parquet", "smoke.parquet")}}
    (args.output / "split.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("training_rows", "diagnostic_rows", "heldout_duplicate_rows_removed")}))


if __name__ == "__main__":
    main()
