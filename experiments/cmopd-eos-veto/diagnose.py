#!/usr/bin/env python3
"""Frozen, local-only C-MOPD EOS diagnostic; this file has no parent-project API.

Generate only from a caller-supplied held-out diagnosis Parquet (raw ``prompt``
chat messages, ``ability`` in math/code/if). Explicit training/tuning splits and
IFBench sources are rejected. Disjointness from training is the caller's job.
Score replays the identical student token prefixes through four frozen models.
Counterfactual EOS probabilities are NOT sampled training observations.

Both phases refuse existing outputs. Temporary databases and per-model scalar
scores live in a private per-run directory under output.parent and are removed
on normal completion or exceptions. No optional dependency is imported by help,
parsing, identity validation, or the aggregation helpers.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile

DOMAINS = ("math", "code", "if")
MODELS = ("student",) + DOMAINS
SCHEMA_VERSION = 1
CHANNELS = ("sampled", "sampled_eos", "ordinary_tokens", "eos_counterfactual")
PROVENANCE_FIELDS = {"source_index", "source_indices", "sources"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def local_directory(value):
    path = Path(value).expanduser().resolve()
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError(f"Expected a local HF checkpoint directory with config.json: {value}")
    return path


def checkpoint_identity(value):
    """Content hashes, including every weight byte; paths are recorded separately."""
    root = local_directory(value)
    names = {"config.json"}
    for pattern in (
        "*config.json", "*.index.json", "tokenizer*", "vocab*", "merges.txt",
        "added_tokens.json", "special_tokens_map.json", "chat_template*",
        "*.safetensors", "pytorch_model*.bin",
    ):
        names.update(p.name for p in root.glob(pattern) if p.is_file())
    names.update(str(p.relative_to(root)) for p in (root / "chat_templates").glob("*.jinja") if p.is_file())
    for index in sorted(root.glob("*.index.json")):
        content = json.loads(index.read_text(encoding="utf-8"))
        for name in content.get("weight_map", {}).values():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Unsafe weight-index entry in {index.name}")
            names.add(name)
    if not any(name.endswith((".safetensors", ".bin")) for name in names):
        raise ValueError(f"No local HF model weights in {root}")
    manifest = []
    for name in sorted(names):
        path = root / name
        before = path.stat()
        sha = file_digest(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Checkpoint changed while fingerprinting: {path}")
        manifest.append({"file": name, "bytes": after.st_size, "sha256": sha})
    return {"algorithm": "sha256-full-file-manifest-v1", "digest": digest(manifest), "files": manifest}


def checkpoint_stamps(path, identity):
    """Cheap guard against mutations during a long model pass, after full hashing."""
    return [(entry["file"], (Path(path) / entry["file"]).stat().st_size,
             (Path(path) / entry["file"]).stat().st_mtime_ns) for entry in identity["files"]]


def tokenizer_identity(tokenizer):
    vocab = tokenizer.get_vocab()
    if not vocab or any(not isinstance(token, str) or type(i) is not int or i < 0 for token, i in vocab.items()):
        raise ValueError("Tokenizer has an invalid token-to-ID mapping")
    special = sorted(set(str(token) for token in tokenizer.all_special_tokens))
    if any(token not in vocab for token in special):
        raise ValueError("Special tokens missing from the tokenizer vocabulary")
    mapping = {"vocab": vocab, "added_vocab": tokenizer.get_added_vocab(),
               "special_vocab": {token: vocab[token] for token in special},
               "special_ids": sorted(set(tokenizer.all_special_ids))}
    return {"digest": digest(mapping), "vocabulary_entries": len(vocab),
            "special_vocab": mapping["special_vocab"]}


def require_same_tokenizer(expected, actual, label):
    if expected != actual:
        raise ValueError(f"{label}: token-to-ID mapping or special vocabulary differs from the student")


def parse_eos_override(values):
    if values is None:
        return None
    try:
        return [int(piece) for value in values for piece in value.split(",")]
    except ValueError as exc:
        raise ValueError("--eos-token-ids accepts integer IDs, separated by spaces or commas") from exc


def resolve_eos_ids(generation_ids, tokenizer_id, valid_ids, vocab_size, explicit=None):
    """Union configured generation/tokenizer stops unless an explicit list is given."""
    if explicit is not None:
        values = list(explicit)
    else:
        values = [] if generation_ids is None else (
            list(generation_ids) if isinstance(generation_ids, (list, tuple)) else [generation_ids])
        if tokenizer_id is not None:
            values.append(tokenizer_id)
    if not values:
        raise ValueError("No EOS IDs configured; supply --eos-token-ids explicitly")
    if any(type(i) is not int or i < 0 or i >= vocab_size or i not in valid_ids for i in values):
        raise ValueError("Invalid EOS ID: each stop must exist in both tokenizer vocabulary and model logits")
    return sorted(set(values))


def validate_prompt(prompt):
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("prompt must be a nonempty raw chat message list")
    for message in prompt:
        if (not isinstance(message, dict) or not isinstance(message.get("role"), str)
                or not message["role"] or not isinstance(message.get("content"), str)):
            raise ValueError("Each chat message needs a string role and string content")
    canonical(prompt)
    return prompt


def prompt_identifier(prompt):
    return "prompt-" + digest(validate_prompt(prompt))


def sample_identifier(prompt_id, seed, sample_index):
    return "sample-" + digest({"prompt_id": prompt_id, "seed": seed, "sample_index": sample_index})


def sampling_seed(prompt_id, seed, sample_index):
    return int(digest([prompt_id, seed, sample_index])[:8], 16)


def reject_non_diagnostic(row):
    source = re.sub(r"[^a-z0-9]", "", str(row.get("data_source", "")).lower())
    if "ifbench" in source:
        raise ValueError("IFBench is evaluation-only and cannot be used for this diagnosis")
    extra = row.get("extra_info") or {}
    # A new explicit split can supersede the original source split in extra_info.
    split = row.get("split") or (extra.get("split") if isinstance(extra, dict) else None)
    if split and str(split).lower() in {"train", "training", "tune", "tuning", "ifbench"}:
        raise ValueError(f"Expected a held-out diagnosis split, got declared split {split!r}")
    if row.get("ability") not in DOMAINS:
        raise ValueError("ability must be exactly math, code, or if")
    validate_prompt(row.get("prompt"))


def prompt_record(row, index, dataset):
    reject_non_diagnostic(row)
    return {"prompt_id": prompt_identifier(row["prompt"]), "prompt": row["prompt"],
            "domain": row["ability"], "dataset": dataset, "source_index": index,
            "source_indices": [index], "sources": [{"source_index": index, "record": row}]}


def merge_duplicate(old, new):
    """Exact duplicates coalesce provenance; conflicting samples or domains fail."""
    if ({k: v for k, v in old.items() if k not in PROVENANCE_FIELDS}
            != {k: v for k, v in new.items() if k not in PROVENANCE_FIELDS}):
        raise ValueError("Duplicate prompt/sample ID has conflicting domain, tokens, or frozen metadata")
    merged = dict(old)
    for field in ("source_indices", "sources"):
        unique = {canonical(item): item for item in old[field]}
        unique.update({canonical(item): item for item in new[field]})
        merged[field] = list(unique.values())
    return merged


def open_store(path):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE records (ordinal INTEGER PRIMARY KEY, id TEXT UNIQUE, prompt_id TEXT, data TEXT)")
    return db


def store_record(db, key, record):
    existing = db.execute("SELECT data FROM records WHERE id=?", (key,)).fetchone()
    if existing:
        merged = merge_duplicate(json.loads(existing[0]), record)
        db.execute("UPDATE records SET data=? WHERE id=?", (canonical(merged), key))
        return False
    db.execute("INSERT INTO records(id,prompt_id,data) VALUES (?,?,?)",
               (key, record["prompt_id"], canonical(record)))
    return True


def records(db):
    for (text,) in db.execute("SELECT data FROM records ORDER BY ordinal"):
        yield json.loads(text)


def termination(response_ids, eos_ids, max_new_tokens):
    if not response_ids or len(response_ids) > max_new_tokens:
        raise ValueError("Response must contain 1..max_new_tokens tokens")
    if any(i in eos_ids for i in response_ids[:-1]):
        raise ValueError("Response contains tokens after a designated EOS")
    normal = response_ids[-1] in eos_ids
    at_cap = len(response_ids) == max_new_tokens
    return {"response_length": len(response_ids), "normal_termination": normal,
            "at_token_cap": at_cap,
            "termination_reason": "eos" if normal else ("length_cap" if at_cap else "truncated")}


def aligned_logit_positions(prompt_length, response_length):
    if prompt_length < 1 or response_length < 1:
        raise ValueError("Alignment requires a nonempty prompt and response")
    # h[P-1] predicts response[0]; h[P+R-2] predicts response[R-1].
    return range(prompt_length - 1, prompt_length + response_length - 1)


def reward_decision(logps, domain, epsilon=0.8):
    if domain not in DOMAINS or not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Invalid domain or epsilon (must be finite and nonnegative)")
    invalid = {"valid": False, "sign": "invalid", "ell": None, "keep": False, "vetoes": []}
    if any(value is None or not math.isfinite(value) for value in logps.values()) or set(logps) != set(MODELS):
        return invalid
    ell = {name: logps[name] - logps["student"] for name in DOMAINS}
    if not all(math.isfinite(value) for value in ell.values()):
        return invalid
    value = ell[domain]
    sign = "positive" if value > 0 else ("negative" if value < 0 else "zero")
    vetoes = [name for name in DOMAINS if name != domain and (
        (sign == "positive" and ell[name] <= -epsilon)
        or (sign == "negative" and ell[name] >= epsilon))]
    return {"valid": True, "sign": sign, "ell": value,
            "keep": sign != "zero" and not vetoes, "vetoes": vetoes}


def new_counts():
    counts = dict.fromkeys(("positions", "valid_tokens", "nonfinite_excluded",
                           "positive_domain_rewards", "negative_domain_rewards", "zero_domain_rewards",
                           "cmopd_keep", "cmopd_zero", "positive_kept", "positive_vetoed",
                           "negative_kept", "negative_vetoed"), 0)
    counts["domain_ell_sum"] = 0.0
    counts["veto_by_teacher"] = {
        teacher: {"positive_denominator": 0, "positive_veto": 0,
                  "negative_denominator": 0, "negative_veto": 0} for teacher in DOMAINS}
    return counts


def add_decision(counts, decision, domain):
    counts["positions"] += 1
    if not decision["valid"]:
        counts["nonfinite_excluded"] += 1
        return
    counts["valid_tokens"] += 1
    counts["domain_ell_sum"] += decision["ell"]
    sign = decision["sign"]
    counts[sign + "_domain_rewards"] += 1
    counts["cmopd_keep" if decision["keep"] else "cmopd_zero"] += 1
    if sign != "zero":
        counts[sign + ("_kept" if decision["keep"] else "_vetoed")] += 1
        for teacher in DOMAINS:
            if teacher != domain:
                counts["veto_by_teacher"][teacher][sign + "_denominator"] += 1
                counts["veto_by_teacher"][teacher][sign + "_veto"] += teacher in decision["vetoes"]


def new_group():
    return {channel: new_counts() for channel in CHANNELS}


def merge_counts(target, source):
    for key, value in source.items():
        if isinstance(value, dict):
            merge_counts(target[key], value)
        else:
            target[key] += value


def validate_counts(group):
    for counts in group.values():
        valid = counts["valid_tokens"]
        if (counts["positions"] != valid + counts["nonfinite_excluded"]
                or valid != sum(counts[s + "_domain_rewards"] for s in ("positive", "negative", "zero"))
                or valid != counts["cmopd_keep"] + counts["cmopd_zero"]):
            raise ValueError("Count conservation failed")
        for sign in ("positive", "negative"):
            if counts[sign + "_domain_rewards"] != counts[sign + "_kept"] + counts[sign + "_vetoed"]:
                raise ValueError("Sign count conservation failed")
            for veto in counts["veto_by_teacher"].values():
                if not 0 <= veto[sign + "_veto"] <= veto[sign + "_denominator"] <= counts[sign + "_domain_rewards"]:
                    raise ValueError("Invalid veto denominator")
    if group["sampled"]["positions"] != group["eos_counterfactual"]["positions"]:
        raise ValueError("EOS counterfactual prefix alignment failed")
    for key in ("positions", "valid_tokens", "nonfinite_excluded", "cmopd_keep", "cmopd_zero"):
        if group["sampled"][key] != group["sampled_eos"][key] + group["ordinary_tokens"][key]:
            raise ValueError("Sampled EOS/ordinary partition failed")


def summarize_sequence(record, probabilities, epsilon, bin_size):
    if bin_size < 1:
        raise ValueError("position-bin-size must be positive")
    n = len(record["response_ids"])
    if set(probabilities) != set(MODELS) or any(
        len(probabilities[model][channel]) != n for model in MODELS for channel in ("sampled", "eos")
    ):
        raise ValueError("Probability vectors do not align with the response")
    overall, bins = new_group(), {}
    for position, token in enumerate(record["response_ids"]):
        start = position // bin_size * bin_size
        bucket = bins.setdefault(start, new_group())
        sampled = reward_decision({name: probabilities[name]["sampled"][position] for name in MODELS},
                                  record["domain"], epsilon)
        eos = reward_decision({name: probabilities[name]["eos"][position] for name in MODELS},
                              record["domain"], epsilon)
        token_channel = "sampled_eos" if token in record["eos_token_ids"] else "ordinary_tokens"
        for group in (overall, bucket):
            add_decision(group["sampled"], sampled, record["domain"])
            add_decision(group[token_channel], sampled, record["domain"])
            add_decision(group["eos_counterfactual"], eos, record["domain"])
    validate_counts(overall)
    for bucket in bins.values():
        validate_counts(bucket)
    return {"overall": overall, "position_bins": [
        {"start": start, "end_exclusive": start + bin_size, "counts": bucket}
        for start, bucket in sorted(bins.items())]}


def new_domain_summary():
    return {"sequences": 0, "response_tokens": 0, "normal_termination": 0,
            "length_cap": 0, "truncated": 0, "at_token_cap": 0,
            "minimum_length": None, "maximum_length": None,
            "counts": new_group(), "position_bins": {}}


def add_sequence_summary(summary, record, diagnostic):
    n = len(record["response_ids"])
    summary["sequences"] += 1
    summary["response_tokens"] += n
    summary["normal_termination"] += record["normal_termination"]
    summary["at_token_cap"] += record["at_token_cap"]
    if record["termination_reason"] != "eos":
        summary[record["termination_reason"]] += 1
    summary["minimum_length"] = n if summary["minimum_length"] is None else min(n, summary["minimum_length"])
    summary["maximum_length"] = n if summary["maximum_length"] is None else max(n, summary["maximum_length"])
    merge_counts(summary["counts"], diagnostic["overall"])
    for bucket in diagnostic["position_bins"]:
        key = bucket["start"]
        target = summary["position_bins"].setdefault(key, {
            "start": key, "end_exclusive": bucket["end_exclusive"], "counts": new_group()})
        merge_counts(target["counts"], bucket["counts"])


def matched_comparisons(by_domain):
    comparisons = []
    for domain, summary in by_domain.items():
        for bucket in sorted(summary["position_bins"].values(), key=lambda value: value["start"]):
            for sign in ("positive", "negative", "zero"):
                groups = {}
                for channel in ("sampled_eos", "ordinary_tokens"):
                    counts = bucket["counts"][channel]
                    n = counts[sign + "_domain_rewards"]
                    veto = counts.get(sign + "_vetoed", 0)
                    groups[channel] = {"n": n, "kept": counts.get(sign + "_kept", 0),
                                       "vetoed": veto, "veto_rate": veto / n if n and sign != "zero" else None}
                left, right = groups["sampled_eos"], groups["ordinary_tokens"]
                if left["n"] or right["n"]:
                    comparisons.append({"domain": domain, "sign": sign, "start": bucket["start"],
                                        "end_exclusive": bucket["end_exclusive"], **groups,
                                        "both_observed": bool(left["n"] and right["n"]),
                                        "veto_rate_difference": left["veto_rate"] - right["veto_rate"]
                                        if left["veto_rate"] is not None and right["veto_rate"] is not None else None})
    return comparisons


def ensure_new_outputs(*paths):
    resolved = [Path(path).expanduser().absolute() for path in paths]
    if len({path.resolve() for path in resolved}) != len(resolved):
        raise ValueError("Output and summary paths must differ")
    for path in resolved:
        if os.path.lexists(path):
            raise FileExistsError(f"Refusing to overwrite {path}; choose a separate output path")
        path.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def publish_artifacts(pairs):
    """Atomic no-clobber publication per file, rolling back our links on failure."""
    staged, published = [], []
    try:
        for source, destination in pairs:
            destination = Path(destination)
            with tempfile.NamedTemporaryFile(prefix=".step-diagnose-", dir=destination.parent, delete=False) as tmp:
                staged.append((Path(tmp.name), destination))
                with Path(source).open("rb") as src:
                    shutil.copyfileobj(src, tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
        for temporary, destination in staged:
            os.link(temporary, destination)
            published.append((temporary, destination))
    except BaseException:
        for temporary, destination in published:
            if destination.exists() and os.path.samestat(temporary.stat(), destination.stat()):
                destination.unlink()
        raise
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def write_json(handle, value):
    handle.write(canonical(value) + "\n")


def runtime_dependencies():
    # Do this before any Transformers/HF import. All loads additionally pass
    # local_files_only=True and trust_remote_code=False and resolve local paths.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed
    except ImportError as exc:
        raise RuntimeError("Generation/scoring needs the existing torch/Transformers environment; --help and pure tests do not") from exc
    return torch, AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed


def load_tokenizer(cls, path):
    try:
        return cls.from_pretrained(str(local_directory(path)), local_files_only=True, trust_remote_code=False)
    except (ValueError, OSError) as exc:
        raise ValueError(f"Cannot load local tokenizer at {path}. For IF use the repository's prepared runtime/Qwen3-4B-IF-RL-Specialist directory") from exc


def versions():
    result = {"python": sys.version.split()[0]}
    for package in ("torch", "transformers", "tokenizers", "pyarrow"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def encode_prompt(tokenizer, prompt):
    ids = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, enable_thinking=False,
                                        tokenize=True, return_dict=False)
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Chat template did not return a nonempty token-ID list")
    return ids


def generate(args):
    output, = ensure_new_outputs(args.output)
    dataset_path = Path(args.dataset).expanduser().resolve()
    if not dataset_path.is_file() or dataset_path.suffix.lower() != ".parquet":
        raise ValueError("--dataset must be a local held-out diagnosis Parquet")
    if "ifbench" in re.sub(r"[^a-z0-9]", "", dataset_path.name.lower()):
        raise ValueError("IFBench cannot be used for this diagnosis")
    model_path = local_directory(args.student)
    identity = checkpoint_identity(model_path)
    stamps = checkpoint_stamps(model_path, identity)
    torch, AutoConfig, AutoModel, AutoTokenizer, GenerationConfig, set_seed = runtime_dependencies()
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("generate needs pyarrow from the existing experiment environment") from exc
    tokenizer = load_tokenizer(AutoTokenizer, model_path)
    tokenizer_id = tokenizer_identity(tokenizer)
    config = AutoConfig.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    original_generation = (GenerationConfig.from_pretrained(str(model_path), local_files_only=True,
                           trust_remote_code=False) if (model_path / "generation_config.json").is_file()
                           else GenerationConfig.from_model_config(config))
    eos_ids = resolve_eos_ids(original_generation.eos_token_id, tokenizer.eos_token_id,
                              set(tokenizer.get_vocab().values()), config.vocab_size,
                              parse_eos_override(args.eos_token_ids))
    # A fresh config prevents checkpoint-specific top-k, penalties, min length,
    # forced EOS, or stopping strings from altering full-distribution sampling.
    sampling = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                max_new_tokens=args.max_new_tokens, eos_token_id=eos_ids,
                                pad_token_id=eos_ids[0], bos_token_id=tokenizer.bos_token_id,
                                repetition_penalty=1.0, use_cache=True)
    model_metadata = {"requested_path": args.student, "resolved_path": str(model_path), "identity": identity,
                      "tokenizer": tokenizer_id, "config": config.to_dict(),
                      "original_generation_config": original_generation.to_dict()}
    generation_metadata = {"max_new_tokens": args.max_new_tokens, "max_prompt_tokens": args.max_prompt_tokens,
                           "samples_per_prompt": args.samples_per_prompt, "enable_thinking": False,
                           "eos_source": "explicit" if args.eos_token_ids is not None else "generation_config_union_tokenizer",
                           "sampling_config": sampling.to_dict(), "versions": versions(),
                           "prompt_overlength_policy": "filter_without_truncating"}
    dataset = {"path": str(dataset_path), "sha256": file_digest(dataset_path),
               "split_contract": "caller-supplied held-out diagnosis; training overlap not independently verified"}
    counts = {"source_rows": 0, "duplicate_prompt_rows": 0, "overlong_prompts": 0, "sequences": 0}
    with tempfile.TemporaryDirectory(prefix="step-diagnose-", dir=output.parent) as temporary:
        work = Path(temporary)
        with closing(open_store(work / "prompts.sqlite")) as db:
            for batch in pq.ParquetFile(dataset_path).iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    record = prompt_record(row, counts["source_rows"], dataset)
                    counts["source_rows"] += 1
                    if not store_record(db, record["prompt_id"], record):
                        counts["duplicate_prompt_rows"] += 1
            # Validate/tokenize the entire input before loading the model or sampling.
            for record in records(db):
                ids = encode_prompt(tokenizer, record["prompt"])
                if len(ids) > args.max_prompt_tokens:
                    counts["overlong_prompts"] += 1
                    db.execute("DELETE FROM records WHERE id=?", (record["prompt_id"],))
                else:
                    record["prompt_token_ids"] = ids
                    record["rendered_prompt"] = tokenizer.apply_chat_template(
                        record["prompt"], add_generation_prompt=True, enable_thinking=False, tokenize=False)
                    db.execute("UPDATE records SET data=? WHERE id=?", (canonical(record), record["prompt_id"]))
            db.commit()
            eligible = db.execute("SELECT COUNT(*) FROM records").fetchone()[0]
            if not eligible:
                raise ValueError("No eligible diagnostic prompts remain")
            generation_metadata["input_counts"] = {
                **{key: value for key, value in counts.items() if key != "sequences"},
                "eligible_unique_prompts": eligible, "expected_sequences": eligible * args.samples_per_prompt}
            model = AutoModel.from_pretrained(str(model_path), local_files_only=True,
                                             trust_remote_code=False, dtype="auto").to(args.device).eval()
            try:
                with (work / "rollouts.jsonl").open("w", encoding="utf-8") as handle, torch.inference_mode():
                    for prompt in records(db):
                        for index in range(args.samples_per_prompt):
                            seed = sampling_seed(prompt["prompt_id"], args.seed, index)
                            set_seed(seed)
                            inputs = torch.tensor([prompt["prompt_token_ids"]], device=args.device, dtype=torch.long)
                            result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                                    generation_config=sampling, use_model_defaults=False)
                            token_ids = result[0].tolist()
                            response = token_ids[len(prompt["prompt_token_ids"]):]
                            if token_ids[:len(prompt["prompt_token_ids"])] != prompt["prompt_token_ids"]:
                                raise ValueError("Generation changed the frozen prompt token IDs")
                            record = {**prompt, "schema_version": SCHEMA_VERSION, "kind": "cmopd_eos_rollout",
                                      "sample_id": sample_identifier(prompt["prompt_id"], args.seed, index),
                                      "sample_index": index, "seed": args.seed, "sample_seed": seed,
                                      "student": model_metadata, "generation": generation_metadata,
                                      "eos_token_ids": eos_ids, "token_ids": token_ids, "response_ids": response,
                                      "response_text": tokenizer.decode(response, skip_special_tokens=False),
                                      **termination(response, eos_ids, args.max_new_tokens)}
                            write_json(handle, record)
                            counts["sequences"] += 1
            finally:
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if checkpoint_stamps(model_path, identity) != stamps:
                raise ValueError("Student checkpoint changed during generation")
            if file_digest(dataset_path) != dataset["sha256"]:
                raise ValueError("Diagnosis dataset changed during generation")
            publish_artifacts([(work / "rollouts.jsonl", output)])
    print(canonical({"output": str(output), **counts}))


def validate_rollout(record, model_path, identity, tokenizer_id, valid_ids, vocab_size, eos_override=None):
    if record.get("schema_version") != SCHEMA_VERSION or record.get("kind") != "cmopd_eos_rollout":
        raise ValueError("Unsupported rollout schema")
    if record.get("domain") not in DOMAINS or record["prompt_id"] != prompt_identifier(record["prompt"]):
        raise ValueError("Invalid rollout domain or prompt ID")
    for field in ("seed", "sample_index", "sample_seed"):
        if type(record.get(field)) is not int or record[field] < 0:
            raise ValueError(f"Invalid rollout {field}")
    if record["sample_id"] != sample_identifier(record["prompt_id"], record["seed"], record["sample_index"]):
        raise ValueError("Sample ID does not match prompt, seed, and sample index")
    if record["sample_seed"] != sampling_seed(record["prompt_id"], record["seed"], record["sample_index"]):
        raise ValueError("Sample seed does not match the frozen sampling scheme")
    student = record["student"]
    if Path(student["resolved_path"]).resolve() != model_path or student["identity"] != identity:
        raise ValueError("Scoring requires the same frozen student path and checkpoint identity as generation")
    require_same_tokenizer(student["tokenizer"], tokenizer_id, "Frozen rollout")
    eos = resolve_eos_ids(None, None, valid_ids, vocab_size, record["eos_token_ids"])
    if eos != record["eos_token_ids"] or (eos_override is not None and eos != sorted(set(eos_override))):
        raise ValueError("Scoring EOS IDs must match the frozen generation EOS IDs")
    for field in ("prompt_token_ids", "response_ids", "token_ids"):
        ids = record.get(field)
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i not in valid_ids or i >= vocab_size for i in ids):
            raise ValueError(f"Invalid rollout {field}")
    if record["token_ids"] != record["prompt_token_ids"] + record["response_ids"]:
        raise ValueError("Rollout token_ids do not equal prompt_token_ids + response_ids")
    generation = record["generation"]
    if (generation["enable_thinking"] is not False
            or any(type(generation.get(key)) is not int or generation[key] < 1
                   for key in ("max_new_tokens", "max_prompt_tokens", "samples_per_prompt"))
            or len(record["prompt_token_ids"]) > generation["max_prompt_tokens"]
            or record["sample_index"] >= generation["samples_per_prompt"]):
        raise ValueError("Invalid frozen generation metadata")
    sampling = generation["sampling_config"]
    expected_sampling = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
                         "eos_token_id": eos, "max_new_tokens": generation["max_new_tokens"]}
    if any(sampling.get(key) != value for key, value in expected_sampling.items()):
        raise ValueError("Frozen sampling configuration disagrees with full sampling or EOS IDs")
    for key, value in termination(record["response_ids"], eos, generation["max_new_tokens"]).items():
        if record.get(key) != value:
            raise ValueError(f"Rollout termination metadata disagrees with token IDs: {key}")
    if not record.get("sources") or not record.get("source_indices"):
        raise ValueError("Missing original source provenance")
    for source in record["sources"]:
        row = source["record"]
        reject_non_diagnostic(row)
        if row["prompt"] != record["prompt"] or row["ability"] != record["domain"]:
            raise ValueError("Source provenance does not match the frozen prompt/domain")
    return eos


def selected_log_probs(logits, prompt_length, response_ids, eos_ids, chunk_size):
    """Only cast position chunks to FP32, never the entire sequence x vocabulary."""
    import torch

    positions = aligned_logit_positions(prompt_length, len(response_ids))
    if chunk_size < 1 or logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] < positions.stop:
        raise ValueError("Invalid logits shape or chunk size for next-token alignment")
    if not eos_ids or any(i < 0 or i >= logits.shape[-1] for i in response_ids + eos_ids):
        raise ValueError("Sampled/EOS token ID outside model output vocabulary")
    sampled, eos = [], []
    stop_indices = torch.tensor(eos_ids, dtype=torch.long, device=logits.device)
    for offset in range(0, len(response_ids), chunk_size):
        count = min(chunk_size, len(response_ids) - offset)
        chunk = logits[0, positions.start + offset:positions.start + offset + count].float()
        targets = torch.tensor(response_ids[offset:offset + count], dtype=torch.long, device=logits.device)
        normalizer = torch.logsumexp(chunk, dim=-1)
        sampled.extend((chunk.gather(1, targets[:, None]).squeeze(1) - normalizer).cpu().tolist())
        eos.extend((torch.logsumexp(chunk.index_select(1, stop_indices), dim=-1) - normalizer).cpu().tolist())
        del chunk, targets, normalizer
    # Strict JSON has no NaN/Infinity; None retains the excluded-position marker.
    return {"sampled": [v if math.isfinite(v) else None for v in sampled],
            "eos": [v if math.isfinite(v) else None for v in eos]}


def score_model(args, model_path, db, target, eos_ids, torch, AutoModel):
    model = AutoModel.from_pretrained(str(model_path), local_files_only=True,
                                     trust_remote_code=False, dtype="auto").to(args.device).eval()
    try:
        with target.open("w", encoding="utf-8") as handle, torch.inference_mode():
            for record in records(db):
                # The final response token is a target, not a further prefix.
                tokens = torch.tensor([record["token_ids"][:-1]], dtype=torch.long, device=args.device)
                logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False).logits
                probabilities = selected_log_probs(logits, len(record["prompt_token_ids"]), record["response_ids"],
                                                   eos_ids, args.logits_chunk_size)
                write_json(handle, {"sample_id": record["sample_id"], **probabilities})
                del logits, tokens, probabilities
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def score(args):
    output, summary_output = ensure_new_outputs(args.output, args.summary)
    rollout_path = Path(args.rollouts).expanduser().resolve()
    if not rollout_path.is_file():
        raise ValueError("--rollouts must be a local JSONL file")
    paths = {name: local_directory(getattr(args, "student" if name == "student" else name + "_teacher")) for name in MODELS}
    identities = {name: checkpoint_identity(path) for name, path in paths.items()}
    stamps = {name: checkpoint_stamps(paths[name], identities[name]) for name in MODELS}
    torch, AutoConfig, AutoModel, AutoTokenizer, _, _ = runtime_dependencies()
    tokenizer = load_tokenizer(AutoTokenizer, paths["student"])
    tokenizer_id = tokenizer_identity(tokenizer)
    valid_ids = set(tokenizer.get_vocab().values())
    configs = {}
    for name in MODELS:
        if name != "student":
            teacher_tokenizer = load_tokenizer(AutoTokenizer, paths[name])
            require_same_tokenizer(tokenizer_id, tokenizer_identity(teacher_tokenizer), name)
            del teacher_tokenizer
        configs[name] = AutoConfig.from_pretrained(str(paths[name]), local_files_only=True, trust_remote_code=False)
    override = parse_eos_override(args.eos_token_ids)
    if override is not None:
        resolve_eos_ids(None, None, valid_ids, configs["student"].vocab_size, override)
    input_sha = file_digest(rollout_path)
    input_count, duplicate_count = 0, 0
    eos_ids, frozen_run = None, None
    with tempfile.TemporaryDirectory(prefix="step-diagnose-", dir=output.parent) as temporary:
        work = Path(temporary)
        with closing(open_store(work / "rollouts.sqlite")) as db:
            with rollout_path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        current_eos = validate_rollout(record, paths["student"], identities["student"],
                                                       tokenizer_id, valid_ids, configs["student"].vocab_size, override)
                        current_run = {key: record[key] for key in ("student", "dataset", "generation", "seed")}
                        if eos_ids is None:
                            eos_ids, frozen_run = current_eos, current_run
                        elif eos_ids != current_eos or frozen_run != current_run:
                            raise ValueError("Mixed frozen runs/EOS configurations in one diagnosis input")
                        if encode_prompt(tokenizer, record["prompt"]) != record["prompt_token_ids"]:
                            raise ValueError("Prompt no longer tokenizes to the frozen student states")
                        if tokenizer.decode(record["response_ids"], skip_special_tokens=False) != record["response_text"]:
                            raise ValueError("Response text disagrees with frozen response IDs")
                        input_count += 1
                        duplicate_count += not store_record(db, record["sample_id"], record)
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ValueError(f"Invalid rollout at line {line_number}: {exc}") from exc
            db.commit()
            if eos_ids is None:
                raise ValueError("Rollout file has no samples")
            for name in MODELS:
                resolve_eos_ids(None, None, valid_ids, configs[name].vocab_size, eos_ids)
                score_model(args, paths[name], db, work / (name + ".jsonl"), eos_ids, torch, AutoModel)
                if checkpoint_stamps(paths[name], identities[name]) != stamps[name]:
                    raise ValueError(f"{name} checkpoint changed during scoring")
            by_domain = {domain: new_domain_summary() for domain in DOMAINS}
            overall = new_domain_summary()
            scoring_metadata = {
                "epsilon": args.epsilon, "position_bin_size": args.position_bin_size,
                "logits_chunk_size": args.logits_chunk_size,
                "model_digests": {name: identities[name]["digest"] for name in MODELS},
                "eos_counterfactual_aggregation": "logsumexp over designated stop IDs",
                "summary_path": str(summary_output)}
            handles = {name: (work / (name + ".jsonl")).open(encoding="utf-8") for name in MODELS}
            try:
                with (work / "scores.jsonl").open("w", encoding="utf-8") as result:
                    for record in records(db):
                        probabilities = {name: json.loads(handle.readline()) for name, handle in handles.items()}
                        if any(value["sample_id"] != record["sample_id"] for value in probabilities.values()):
                            raise ValueError("Per-model score shards have inconsistent sample order")
                        diagnostic = summarize_sequence(record, probabilities, args.epsilon, args.position_bin_size)
                        add_sequence_summary(overall, record, diagnostic)
                        add_sequence_summary(by_domain[record["domain"]], record, diagnostic)
                        write_json(result, {**record, "kind": "cmopd_eos_score",
                                            "scoring": scoring_metadata, "diagnostics": diagnostic})
                if any(handle.readline() for handle in handles.values()):
                    raise ValueError("Unexpected trailing per-model scores")
            finally:
                for handle in handles.values():
                    handle.close()
            comparisons = matched_comparisons(by_domain)
            for domain in [overall, *by_domain.values()]:
                validate_counts(domain["counts"])
                domain["mean_length"] = domain["response_tokens"] / domain["sequences"] if domain["sequences"] else None
                domain["position_bins"] = sorted(domain["position_bins"].values(), key=lambda bucket: bucket["start"])
            summary = {
                "schema_version": SCHEMA_VERSION, "kind": "cmopd_eos_summary", "epsilon": args.epsilon,
                "position_bin_size": args.position_bin_size, "logits_chunk_size": args.logits_chunk_size,
                "rollouts": {"path": str(rollout_path), "sha256": input_sha, "input_records": input_count,
                             "duplicate_samples_removed": duplicate_count, "unique_samples": overall["sequences"],
                             "unique_prompts": db.execute("SELECT COUNT(DISTINCT prompt_id) FROM records").fetchone()[0]},
                "models": {name: {"path": str(paths[name]), "identity": identities[name],
                                  "tokenizer": tokenizer_id, "config": configs[name].to_dict()} for name in MODELS},
                "frozen_generation": frozen_run, "scoring_versions": versions(), "eos_token_ids": eos_ids,
                "definitions": {
                    "reward": "ell=log p_teacher(sampled token)-log p_student(sampled token); domain routes by ability",
                    "positive_keep": "domain ell > 0 AND every other ell > -epsilon (strict)",
                    "negative_keep": "domain ell < 0 AND every other ell < epsilon (strict)",
                    "nonfinite": "exclude the channel position if any of the four logps or three log-ratios is nonfinite",
                    "cmopd_zero": "valid positions with zero domain ell or a veto; excluded positions are not counted as zeros",
                    "veto_denominators": "valid positive/negative domain positions for which this teacher is non-domain",
                    "veto_counts_overlap": True,
                    "encouragement": "positive_domain_rewards; positive_vetoed counts vetoed encouragement",
                    "sampled_eos": "actual sampled stop-token logp, including its terminating token; training-style observation",
                    "eos_counterfactual": "at every response prefix, logsumexp of designated EOS logps; NOT sampled training observations",
                    "eos_aggregation": "logsumexp over the union stop event" if len(eos_ids) > 1 else "single stop-token logp",
                    "counterfactual_valid_tokens": "valid prefixes, not observed EOS tokens",
                    "position": "zero-based absolute response position, without length normalization; bin end is exclusive",
                    "comparison": "descriptive sampled EOS vs ordinary tokens within domain, sign, and absolute position bin; no causal claim",
                    "termination": "eos wins if EOS occurs at the cap; at_token_cap also records that boundary; truncated means early non-EOS end",
                    "sampling": "full sampling temperature=1, top_p=1, top_k=0; enable_thinking=False; overlong prompts filtered",
                },
                "overall": overall, "by_domain": by_domain, "sampled_eos_vs_ordinary": comparisons,
            }
            if file_digest(rollout_path) != input_sha:
                raise ValueError("Rollout file changed during scoring")
            with (work / "summary.json").open("w", encoding="utf-8") as handle:
                write_json(handle, summary)
            publish_artifacts([(work / "scores.jsonl", output), (work / "summary.json", summary_output)])
    print(canonical({"output": str(output), "summary": str(summary_output), "unique_samples": overall["sequences"]}))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def finite_nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    phases = parser.add_subparsers(dest="phase", required=True)
    gen = phases.add_parser("generate", help="sample a frozen student on a held-out diagnosis Parquet")
    gen.add_argument("--student", required=True, help="local HF checkpoint directory; never downloaded")
    gen.add_argument("--dataset", required=True, help="local held-out diagnosis Parquet; never IFBench or training/tuning rows")
    gen.add_argument("--output", required=True, help="new rollout JSONL; existing files are never overwritten")
    gen.add_argument("--seed", type=nonnegative_int, default=42)
    gen.add_argument("--max-new-tokens", type=positive_int, default=8192)
    gen.add_argument("--max-prompt-tokens", type=positive_int, default=1024,
                     help="filter longer prompts; preserve exact prompts without truncation")
    gen.add_argument("--samples-per-prompt", type=positive_int, default=1)
    gen.set_defaults(func=generate)
    scoring = phases.add_parser("score", help="sequential frozen-model replay and C-MOPD aggregation")
    scoring.add_argument("--rollouts", required=True)
    scoring.add_argument("--student", required=True, help="same local frozen checkpoint used by generate")
    for domain in DOMAINS:
        scoring.add_argument("--" + domain + "-teacher", required=True,
                             help="local HF directory; IF supports the repository's prepared runtime tokenizer")
    scoring.add_argument("--output", required=True, help="new per-sequence scores JSONL")
    scoring.add_argument("--summary", required=True, help="new aggregate JSON, distinct from --output")
    scoring.add_argument("--epsilon", type=finite_nonnegative, default=0.8)
    scoring.add_argument("--position-bin-size", type=positive_int, default=256)
    scoring.add_argument("--logits-chunk-size", type=positive_int, default=64,
                         help="FP32 normalization positions per chunk; the model still returns full logits for one sequence")
    scoring.set_defaults(func=score)
    for phase in (gen, scoring):
        phase.add_argument("--device", default="cuda:0")
        phase.add_argument("--eos-token-ids", nargs="+", metavar="ID",
                           help="explicit space/comma-separated stops; score must match the frozen rollout stops")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"diagnose: {exc}\n")


if __name__ == "__main__":
    main()
