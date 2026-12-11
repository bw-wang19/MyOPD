#!/usr/bin/env python3
"""Build the Table 4 Parquets read by run_cmopd.sh.

From reproductions/kl-free-opd after running setup_env.sh:
  work/repro-env/bin/python scripts/acquire_cmopd_inputs.py
  work/repro-env/bin/python prepare_cmopd_data.py

The downloader pins the authors' math/code and benchmark files, NVIDIA IF-RL,
and AllenAI IFBench. Preparation combines 50,552 math/code records with
10,000 IF-RL records selected using seed 42 for this reproduction.

The default directory is work/inputs/c-mopd/data. The full training input is
train/table4.parquet. The full evaluation reads eval/table4-math.parquet,
eval/livecodebench_v6.parquet, eval/HumanEval.parquet, eval/MBPP.parquet,
and eval/IFBench.parquet. See provenance/cmopd-training-data.json for the
IF-RL selection digest and prompt-length counts.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "work/inputs/c-mopd/data"
SOURCE_COUNTS = {
    "DeepMath-103K": 25_276,
    "codecontests": 9_639,
    "taco": 9_579,
    "apps": 3_462,
    "codeforces": 2_596,
}
IF_COUNT = 10_000
IFBENCH_COUNT = 300
MATH_EVAL_COUNTS = {
    "aime": 30,
    "aime25": 30,
    "amc": 83,
    "math": 500,
    "minerva": 272,
    "olympiad_bench": 675,
}
MAX_PROMPT_TOKENS = 1_024
SMOKE_PROMPT_MAX_CHARS = 1_400
IF_TRAIN_SOURCE = "cmopd_if_train"
IF_RL_REVISION = "05bbaf03bac608e804efc86c5f8bf99844f2d197"
IFBENCH_REVISION = "ed7c12452594b7028b15807b86d3938150b663ae"
MATH_CODE_REVISION = "3b77414ca51214ea685792f0b4650b93f7288d53"


@contextmanager
def staged_output(path):
    """Publish only finished files, using a temporary file on the same volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f".{path.name}.", dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        yield temporary_path
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def make_if_row(source, index, record, key_field, split):
    """Adapt source records without interpreting any prompt or verifier content."""
    label = f"{source} row {index + 1}"
    key = record.get(key_field)
    prompt = record.get("prompt")
    instruction_ids = record.get("instruction_id_list")
    kwargs = record.get("kwargs")
    if type(key) not in (int, str) or (isinstance(key, str) and not key.strip()):
        raise ValueError(f"{label}: invalid {key_field}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{label}: expected a nonempty prompt")
    if not isinstance(instruction_ids, list) or not instruction_ids or not all(
        isinstance(item, str) and item.strip() for item in instruction_ids
    ):
        raise ValueError(f"{label}: expected nonempty instruction IDs")
    if not isinstance(kwargs, list) or len(kwargs) != len(instruction_ids) or not all(
        values is None or isinstance(values, dict) for values in kwargs
    ):
        raise ValueError(f"{label}: expected one kwargs mapping or null per instruction")
    grading_data = {
        "key": key,
        "prompt": prompt,
        "instruction_id_list": instruction_ids,
        "kwargs": kwargs,
    }
    extra_info = {"index": index, "split": split}
    if split == "train":
        extra_info["opd_teacher"] = "if"
    return {
        "data_source": source,
        "prompt": [{"role": "user", "content": prompt}],
        "ability": "if",
        "reward_model": {
            "style": "rule",
            "ground_truth": json.dumps(grading_data, ensure_ascii=False, allow_nan=False),
        },
        "extra_info": extra_info,
    }


def read_if_rl(path, seed):
    # The paper gives the source and count but no selection indices or seed.
    # Sample unique row positions and preserve their original order in the output.
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append({key: value.get(key) for key in ("id", "prompt", "instruction_id_list", "kwargs")})
    if len(records) < IF_COUNT:
        raise ValueError(f"{path}: expected at least {IF_COUNT} source prompts")
    selection = sorted(random.Random(seed).sample(range(len(records)), IF_COUNT))
    selected = [make_if_row(IF_TRAIN_SOURCE, i, records[i], "id", "train") for i in selection]
    index_digest = hashlib.sha256("".join(f"{i}\n" for i in selection).encode()).hexdigest()
    return selected, len(records), index_digest


def write_ifbench(input_path, schema_path, output_path):
    raw = pq.read_table(input_path, columns=["key", "prompt", "instruction_id_list", "kwargs"])
    if raw.num_rows != IFBENCH_COUNT:
        raise ValueError(f"{input_path}: expected {IFBENCH_COUNT} official IFBench rows, found {raw.num_rows}")
    if len(set(raw["key"].to_pylist())) != IFBENCH_COUNT:
        raise ValueError(f"{input_path}: duplicate IFBench keys")
    rows = [make_if_row("ifbench", i, row, "key", "test") for i, row in enumerate(raw.to_pylist())]
    schema = pq.read_schema(schema_path).remove_metadata()
    with staged_output(output_path) as temporary:
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), temporary, compression="zstd")


def write_paper_math_eval(input_path, output_path):
    raw = pq.read_table(input_path)
    source = raw["data_source"]
    allowed = pa.array(list(MATH_EVAL_COUNTS), type=source.type)
    paper = raw.filter(pc.is_in(source, value_set=allowed))
    if Counter(paper["data_source"].to_pylist()) != Counter(MATH_EVAL_COUNTS):
        raise ValueError(f"{input_path}: math evaluation source counts differ from the paper benchmarks")
    with staged_output(output_path) as temporary:
        pq.write_table(paper, temporary, compression="zstd")
    return paper.num_rows


def verify_math_and_code(path):
    parquet = pq.ParquetFile(path)
    labels = parquet.read(columns=["data_source", "ability"])
    counts = Counter(labels["data_source"].to_pylist())
    if counts != Counter(SOURCE_COUNTS):
        raise ValueError(f"{path}: math/code source counts differ from the paper: {dict(counts)}")
    for source, ability in zip(labels["data_source"].to_pylist(), labels["ability"].to_pylist(), strict=True):
        expected = "math" if source == "DeepMath-103K" else "code"
        if ability != expected:
            raise ValueError(f"{path}: {source!r} ability is {ability!r}, expected {expected!r}")
    return parquet


def prompt_lengths(tokenizer, prompts):
    token_ids = tokenizer.apply_chat_template(
        prompts, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False
    )
    return [len(sequence) for sequence in token_ids]


def short_prompt(tokenizer, prompt):
    return (
        prompt
        and sum(len(message["content"]) for message in prompt) <= SMOKE_PROMPT_MAX_CHARS
        and prompt_lengths(tokenizer, [prompt])[0] <= MAX_PROMPT_TOKENS
    )


def get_smoke_math_and_code(parquet, tokenizer):
    # Use every published source. Table 10 takes two extra code rows from its
    # two largest strata and two extra DeepMath rows to balance both abilities.
    quotas = {"DeepMath-103K": 6, "codecontests": 2, "taco": 2, "apps": 1, "codeforces": 1}
    by_source = defaultdict(list)
    for batch in parquet.iter_batches(batch_size=128):
        labels_and_prompts = batch.select(["data_source", "prompt"]).to_pylist()
        for i, row in enumerate(labels_and_prompts):
            source = row["data_source"]
            if len(by_source[source]) < quotas[source] and short_prompt(tokenizer, row["prompt"]):
                by_source[source].extend(batch.slice(i, 1).to_pylist())
        if all(len(by_source[source]) == quota for source, quota in quotas.items()):
            return by_source
    raise ValueError("Too few short math/code prompts for the smoke subsets")


def write_smoke(parquet, tokenizer, if_rows, training_dir):
    from itertools import islice

    by_source = get_smoke_math_and_code(parquet, tokenizer)
    code_sources = [source for source in SOURCE_COUNTS if source != "DeepMath-103K"]
    math_rows = by_source["DeepMath-103K"]
    if_smoke = list(islice((row for row in if_rows if short_prompt(tokenizer, row["prompt"])), 4))
    if len(if_smoke) != 4:
        raise ValueError("Too few short IF prompts for the smoke subset")
    code4 = [by_source[source][0] for source in code_sources]
    code10 = [row for source in code_sources for row in by_source[source]]
    table4 = [row for group in zip(math_rows[:4], code4, if_smoke, strict=True) for row in group]
    table10 = [row for group in zip(math_rows, code10, strict=True) for row in group]
    for name, rows in (("smoke-table4.parquet", table4), ("smoke-table10.parquet", table10)):
        output = pa.Table.from_pylist(rows, schema=parquet.schema_arrow)
        with staged_output(training_dir / name) as temporary:
            pq.write_table(output, temporary, compression="zstd")


def write_table4(parquet, if_rows, output_path):
    if_table = pa.Table.from_pylist(if_rows, schema=parquet.schema_arrow)
    with staged_output(output_path) as temporary:
        with pq.ParquetWriter(temporary, parquet.schema_arrow, compression="zstd") as writer:
            for batch in parquet.iter_batches(batch_size=512):
                writer.write_batch(batch)
            writer.write_table(if_table, row_group_size=512)
        actual = pq.read_metadata(temporary).num_rows
        if actual != parquet.metadata.num_rows + IF_COUNT:
            raise ValueError(f"Table 4 expected {parquet.metadata.num_rows + IF_COUNT} rows, found {actual}")


def count_overlong(parquet, tokenizer, if_rows):
    overlong = dict.fromkeys(("math", "code", "if"), 0)
    for batch in parquet.iter_batches(batch_size=512, columns=["ability", "prompt"]):
        lengths = prompt_lengths(tokenizer, batch["prompt"].to_pylist())
        for ability, length in zip(batch["ability"].to_pylist(), lengths, strict=True):
            overlong[ability] += length > MAX_PROMPT_TOKENS
    for start in range(0, len(if_rows), 512):
        prompts = [row["prompt"] for row in if_rows[start:start + 512]]
        overlong["if"] += sum(length > MAX_PROMPT_TOKENS for length in prompt_lengths(tokenizer, prompts))
    return overlong


def prepare(data_dir, seed, stage, tokenizer_path):
    training_dir = data_dir / "train"
    validation_dir = data_dir / "eval"
    if stage in ("all", "eval"):
        input_ifbench = data_dir / "IFBench_test/data/train-00000-of-00001.parquet"
        output_ifbench = validation_dir / "IFBench.parquet"
        write_ifbench(input_ifbench, validation_dir / "math_eval.parquet", output_ifbench)
        print(f"{output_ifbench} ({IFBENCH_COUNT} rows)", flush=True)
        output_math_eval = validation_dir / "table4-math.parquet"
        math_rows = write_paper_math_eval(validation_dir / "math_eval.parquet", output_math_eval)
        print(f"{output_math_eval} ({math_rows} rows)", flush=True)
    if stage in ("all", "train"):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        parquet = verify_math_and_code(training_dir / "math_and_code.parquet")
        input_if_rl = data_dir / "Nemotron-Cascade-2-RL-data/IF-RL/train.jsonl"
        if_rows, raw_count, selection_sha256 = read_if_rl(input_if_rl, seed)
        write_smoke(parquet, tokenizer, if_rows, training_dir)
        print(f"{training_dir} has two 12-row smoke subsets", flush=True)
        write_table4(parquet, if_rows, training_dir / "table4.parquet")
        selection_manifest = {
            "math_code_revision": MATH_CODE_REVISION,
            "if_rl_revision": IF_RL_REVISION,
            "ifbench_revision": IFBENCH_REVISION,
            "source_counts": {**SOURCE_COUNTS, IF_TRAIN_SOURCE: IF_COUNT},
            "if_rl_source_row_count": raw_count,
            "if_rl_selection_seed": seed,
            "if_rl_selection_unit": "zero-based input JSONL row position",
            "if_rl_selection_sha256": selection_sha256,
            "if_rl_selection_note": "The paper specifies the source and count. The selected row IDs and seed were not published.",
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "training_prompts_above_limit": count_overlong(parquet, tokenizer, if_rows),
        }
        with staged_output(training_dir / "table4-data.json") as temporary:
            temporary.write_text(json.dumps(selection_manifest, indent=2) + "\n", encoding="utf-8")
        print(f"{training_dir / 'table4.parquet'} ({parquet.metadata.num_rows + IF_COUNT} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory for source and output data")
    parser.add_argument("--seed", type=int, default=42, help="IF-RL sampling seed (default: 42)")
    parser.add_argument("--stage", choices=("all", "train", "eval"), default="all", help="Files to prepare (default: all)")
    parser.add_argument("--tokenizer", type=Path, help="Local Qwen3-4B tokenizer for train prompt lengths")
    args = parser.parse_args()
    try:
        data_dir = args.data_dir.resolve()
        tokenizer_path = args.tokenizer or data_dir.parent / "models/Qwen3-4B"
        prepare(data_dir, args.seed, args.stage, tokenizer_path)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
