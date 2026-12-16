"""stdlib tests, plus optional CPU tensor/model tests (no downloads).

Run: python -B -m unittest discover -s experiments/cmopd-eos-veto/tests -p test_diagnose.py -v
"""

import argparse
from contextlib import closing, nullcontext, redirect_stdout, redirect_stderr
import copy
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "diagnose.py"
SPEC = importlib.util.spec_from_file_location("standalone_cmopd_eos_diagnose", SCRIPT)
d = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(d)
SCRATCH = os.environ.get("PI_SCRATCH_DIR")
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


class FakeTokenizer:
    eos_token_id = 9
    bos_token_id = 0
    all_special_tokens = ["<stop8>", "<stop9>"]
    all_special_ids = [8, 9]

    def get_vocab(self):
        return {**{f"t{i}": i for i in range(8)}, "<stop8>": 8, "<stop9>": 9}

    def get_added_vocab(self):
        return {"<stop8>": 8, "<stop9>": 9}

    def apply_chat_template(self, prompt, **kwargs):
        if kwargs.get("enable_thinking") is not False or kwargs.get("add_generation_prompt") is not True:
            raise AssertionError("The non-thinking generation chat template must be explicit")
        ids = [0, 1, 2, 3, 4] if prompt[0]["content"] == "long" else [0, 1]
        return ids if kwargs["tokenize"] else "rendered:" + prompt[0]["content"]

    def decode(self, ids, **kwargs):
        if kwargs.get("skip_special_tokens") is not False:
            raise AssertionError("Actual EOS must remain in response provenance")
        return ",".join(map(str, ids))

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        assert kwargs["local_files_only"] is True and kwargs["trust_remote_code"] is False
        assert Path(path).is_dir()
        return cls()


class FakeConfig:
    vocab_size = 10

    def to_dict(self):
        return {"vocab_size": 10, "model_type": "fake"}

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        assert kwargs["local_files_only"] is True and kwargs["trust_remote_code"] is False
        return cls()


class FakeGenerationConfig:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def to_dict(self):
        return dict(self.__dict__)

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        assert kwargs["local_files_only"] is True and kwargs["trust_remote_code"] is False
        return cls(eos_token_id=[8], temperature=0.6, top_p=0.95, top_k=20)

    @classmethod
    def from_model_config(cls, config):
        return cls(eos_token_id=[8])


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        return FakeTensor(self.values[index])

    def tolist(self):
        return self.values


class FakeModel:
    calls = []

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        assert kwargs["local_files_only"] is True and kwargs["trust_remote_code"] is False
        return cls()

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, generation_config, **kwargs):
        # Transformers >=4.50 can inherit model defaults even with a fresh config.
        assert kwargs.get("use_model_defaults") is False
        assert generation_config.temperature == 1.0 and generation_config.top_p == 1.0
        assert generation_config.top_k == 0 and generation_config.eos_token_id == [8, 9]
        self.calls.append(input_ids.tolist())
        return FakeTensor([input_ids.tolist()[0] + [2, 8]])


FAKE_TORCH = types.SimpleNamespace(tensor=lambda values, **kw: FakeTensor(values),
                                   ones_like=lambda values: values, long="long",
                                   inference_mode=nullcontext,
                                   cuda=types.SimpleNamespace(is_available=lambda: False))


def row(content="exact prompt\nwith Unicode π", ability="if"):
    return {"prompt": [{"role": "user", "content": content}], "ability": ability,
            "data_source": "heldout_if_rl", "extra_info": {"split": "diagnostic", "index": 17}}


def make_checkpoint(root, name="student"):
    path = root / name
    path.mkdir()
    (path / "config.json").write_text('{"vocab_size":10}', encoding="utf-8")
    (path / "generation_config.json").write_text('{"eos_token_id":[8]}', encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"test-weight-fingerprint-only")
    return path


def rollout(model_path, sample_index=0):
    prompt = d.prompt_record(row(), 0, {"path": "diagnostic.parquet", "sha256": "test"})
    ids, response = [0, 1], [2, 9]
    return {**prompt, "schema_version": 1, "kind": "cmopd_eos_rollout",
            "sample_id": d.sample_identifier(prompt["prompt_id"], 42, sample_index),
            "seed": 42, "sample_index": sample_index,
            "sample_seed": d.sampling_seed(prompt["prompt_id"], 42, sample_index),
            "student": {"resolved_path": str(model_path.resolve()), "identity": d.checkpoint_identity(model_path),
                        "tokenizer": d.tokenizer_identity(FakeTokenizer())},
            "generation": {"enable_thinking": False, "max_new_tokens": 4, "max_prompt_tokens": 8,
                           "samples_per_prompt": 2, "sampling_config": {
                               "do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
                               "eos_token_id": [8, 9], "max_new_tokens": 4}},
            "prompt_token_ids": ids, "response_ids": response, "token_ids": ids + response,
            "response_text": "2,9", "eos_token_ids": [8, 9], **d.termination(response, [8, 9], 4)}


class RewardTests(unittest.TestCase):
    def decision(self, domain_ell, other_math=0.0, other_code=0.0, epsilon=0.8):
        return d.reward_decision({"student": 0.0, "if": domain_ell, "math": other_math, "code": other_code}, "if", epsilon)

    def test_positive_strict_boundary_and_overlapping_vetoes(self):
        self.assertTrue(self.decision(1.0, math.nextafter(-0.8, math.inf))["keep"])
        for value in (-0.8, math.nextafter(-0.8, -math.inf)):
            result = self.decision(1.0, value, -1.0)
            self.assertFalse(result["keep"])
            self.assertEqual(result["vetoes"], ["math", "code"])

    def test_negative_strict_boundary(self):
        self.assertTrue(self.decision(-1.0, math.nextafter(0.8, -math.inf))["keep"])
        for value in (0.8, math.nextafter(0.8, math.inf)):
            result = self.decision(-1.0, value)
            self.assertEqual(result["sign"], "negative")
            self.assertEqual(result["vetoes"], ["math"])
            self.assertFalse(result["keep"])

    def test_zero_is_not_a_veto_and_epsilon_zero_is_strict(self):
        result = self.decision(0.0, -100, 100)
        self.assertEqual(result["sign"], "zero")
        self.assertTrue(result["valid"])
        self.assertFalse(result["keep"])
        self.assertEqual(result["vetoes"], [])
        self.assertFalse(self.decision(1, 0, 1, epsilon=0)["keep"])
        self.assertTrue(self.decision(1, 1, 1, epsilon=0)["keep"])

    def test_routing_uses_domain_not_always_if_teacher(self):
        logs = {"student": -5, "math": -4, "code": -5, "if": -6}
        self.assertEqual(d.reward_decision(logs, "math")["vetoes"], ["if"])
        self.assertEqual(d.reward_decision(logs, "if")["vetoes"], ["math"])
        self.assertEqual(d.reward_decision(logs, "code")["sign"], "zero")

    def test_nonfinite_in_any_model_excludes_position(self):
        for name in d.MODELS:
            for value in (float("inf"), float("-inf"), float("nan"), None):
                with self.subTest(model=name, value=value):
                    logs = dict.fromkeys(d.MODELS, -2.0)
                    logs[name] = value
                    self.assertFalse(d.reward_decision(logs, "if")["valid"])
        self.assertFalse(d.reward_decision({"student": -1e308, "math": 1e308, "code": 0, "if": 0}, "if")["valid"])

    def test_invalid_epsilon(self):
        for epsilon in (-0.1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                self.decision(1, epsilon=epsilon)


class IdentityAndDataTests(unittest.TestCase):
    def test_chat_prompt_stable_ids_and_sample_seeds(self):
        original = row()["prompt"]
        reordered = [{"content": original[0]["content"], "role": "user"}]
        prompt_id = d.prompt_identifier(original)
        self.assertEqual(prompt_id, d.prompt_identifier(reordered))
        self.assertNotEqual(prompt_id, d.prompt_identifier(row("changed")["prompt"]))
        self.assertNotEqual(d.sample_identifier(prompt_id, 42, 0), d.sample_identifier(prompt_id, 42, 1))
        self.assertNotEqual(d.sampling_seed(prompt_id, 42, 0), d.sampling_seed(prompt_id, 43, 0))
        for invalid in ("rendered string", [], [{"role": "user", "content": None}]):
            with self.assertRaises(ValueError):
                d.validate_prompt(invalid)

    def test_reject_ifbench_and_training_but_accept_declared_holdout(self):
        for source in ("ifbench", "AllenAI/IFBench", "IF-Bench/test"):
            with self.assertRaisesRegex(ValueError, "IFBench"):
                d.reject_non_diagnostic({**row(), "data_source": source})
        training = row()
        training["extra_info"]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "held-out"):
            d.reject_non_diagnostic(training)
        d.reject_non_diagnostic({**training, "split": "diagnostic"})
        with self.assertRaises(ValueError):
            d.reject_non_diagnostic(row(ability="reasoning"))

    def test_exact_vocabulary_and_special_tokens_checked_not_just_size(self):
        original = FakeTokenizer()
        swapped = FakeTokenizer()
        swapped.get_vocab = lambda: {**original.get_vocab(), "t1": 2, "t2": 1}
        with self.assertRaisesRegex(ValueError, "token-to-ID"):
            d.require_same_tokenizer(d.tokenizer_identity(original), d.tokenizer_identity(swapped), "teacher")
        changed_special = FakeTokenizer()
        changed_special.all_special_tokens = ["<stop9>"]
        changed_special.all_special_ids = [9]
        with self.assertRaises(ValueError):
            d.require_same_tokenizer(d.tokenizer_identity(original), d.tokenizer_identity(changed_special), "teacher")
        d.require_same_tokenizer(d.tokenizer_identity(original), d.tokenizer_identity(FakeTokenizer()), "teacher")

    def test_weight_and_config_hashes_detect_same_size_changes(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as directory:
            path = make_checkpoint(Path(directory))
            before = d.checkpoint_identity(path)
            weights = path / "model.safetensors"
            old = weights.stat()
            weights.write_bytes(b"X" * old.st_size)
            os.utime(weights, ns=(old.st_atime_ns, old.st_mtime_ns))
            after = d.checkpoint_identity(path)
            self.assertNotEqual(before["digest"], after["digest"])
            (path / "config.json").write_text('{"vocab_size":11}', encoding="utf-8")
            self.assertNotEqual(after["digest"], d.checkpoint_identity(path)["digest"])
            self.assertEqual(d.checkpoint_identity(path), d.checkpoint_identity(path))

    def test_duplicate_prompts_merge_source_provenance_and_conflicts_fail(self):
        with closing(d.open_store(":memory:")) as db:
            first = d.prompt_record(row(), 0, {"path": "diagnostic.parquet"})
            second = d.prompt_record(row(), 7, {"path": "diagnostic.parquet"})
            self.assertTrue(d.store_record(db, first["prompt_id"], first))
            self.assertFalse(d.store_record(db, second["prompt_id"], second))
            merged, = list(d.records(db))
            self.assertEqual(merged["source_indices"], [0, 7])
            self.assertEqual([source["source_index"] for source in merged["sources"]], [0, 7])
            with self.assertRaises(ValueError):
                d.store_record(db, first["prompt_id"], {**second, "domain": "math"})

    def test_sample_dedup_retains_distinct_samples_and_rejects_conflict(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as directory, closing(d.open_store(":memory:")) as db:
            path = make_checkpoint(Path(directory))
            first, second = rollout(path, 0), rollout(path, 1)
            for sample in (first, first, second, second):
                d.store_record(db, sample["sample_id"], sample)
            self.assertEqual(len(list(d.records(db))), 2)
            with self.assertRaises(ValueError):
                d.store_record(db, first["sample_id"], {**first, "response_ids": [3, 9]})

    def test_rollout_validation_rejects_student_or_alignment_drift(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as directory:
            path = make_checkpoint(Path(directory)).resolve()
            good = rollout(path)
            def validate(record, identity=None):
                return d.validate_rollout(record, path, identity or good["student"]["identity"],
                                          d.tokenizer_identity(FakeTokenizer()), set(range(10)), 10)
            self.assertEqual(validate(good), [8, 9])
            for field, value in (("token_ids", [0, 2, 2, 9]), ("normal_termination", False),
                                 ("sample_id", "wrong"), ("sample_seed", 0), ("eos_token_ids", [9]),
                                 ("response_ids", [9, 2]), ("source_indices", [])):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    validate({**good, field: value})
            with self.assertRaises(ValueError):
                validate(good, {"digest": "changed"})


class EOSAndAlignmentTests(unittest.TestCase):
    def test_first_and_last_prediction_alignment(self):
        self.assertEqual(list(d.aligned_logit_positions(3, 4)), [2, 3, 4, 5])
        self.assertEqual(list(d.aligned_logit_positions(1, 1)), [0])
        # For [p0,p1,p2,r0,r1,r2,r3], logits 2..5 predict r0..r3.
        tokens = [10, 11, 12, 20, 21, 22, 23]
        self.assertEqual([tokens[h + 1] for h in d.aligned_logit_positions(3, 4)], tokens[3:])
        with self.assertRaises(ValueError):
            d.aligned_logit_positions(0, 1)

    def test_multiple_eos_union_and_explicit_override(self):
        self.assertEqual(d.resolve_eos_ids([8, 8], 9, set(range(10)), 10), [8, 9])
        self.assertEqual(d.resolve_eos_ids([8], 9, set(range(10)), 10, [7]), [7])
        self.assertEqual(d.parse_eos_override(["8,9", "7"]), [8, 9, 7])
        for values in ([], [-1], [10], [True], [9.0], [None]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                d.resolve_eos_ids(None, None, set(range(10)), 10, values)
        with self.assertRaises(ValueError):
            d.resolve_eos_ids(8, None, {9}, 10)
        with self.assertRaises(ValueError):
            d.resolve_eos_ids(None, None, {9}, 10)

    def test_eos_at_cap_is_normal_and_not_synthetic(self):
        stopped = d.termination([2, 8], [8, 9], 2)
        self.assertTrue(stopped["normal_termination"])
        self.assertTrue(stopped["at_token_cap"])
        self.assertEqual(stopped["termination_reason"], "eos")
        self.assertEqual(d.termination([2, 3], [8, 9], 2)["termination_reason"], "length_cap")
        self.assertEqual(d.termination([2], [8, 9], 2)["termination_reason"], "truncated")
        for response in ([], [9, 2], [2, 3, 4]):
            with self.assertRaises(ValueError):
                d.termination(response, [8, 9], 2)


class AggregateTests(unittest.TestCase):
    def fixture(self):
        record = {"domain": "if", "response_ids": [1, 2, 3, 4, 9], "eos_token_ids": [8, 9],
                  **d.termination([1, 2, 3, 4, 9], [8, 9], 5)}
        # Sampled positions: positive kept, negative vetoed, positive vetoed,
        # nonfinite excluded, actual EOS positive vetoed by BOTH teachers.
        probs = {"student": {"sampled": [-4] * 5, "eos": [-4] * 5},
                 "if": {"sampled": [-3, -5, -3, -3, -3], "eos": [-3] * 5},
                 "math": {"sampled": [-4, -3, -5, None, -5], "eos": [-4] * 5},
                 "code": {"sampled": [-4, -4, -4, -4, -5], "eos": [-5, -4, -4, -4, -5]}}
        return record, probs

    def test_aggregate_denominators_overlap_and_nonfinite_exclusion(self):
        record, probs = self.fixture()
        diagnostics = d.summarize_sequence(record, probs, 0.8, 2)
        counts = diagnostics["overall"]["sampled"]
        self.assertEqual((counts["positions"], counts["valid_tokens"], counts["nonfinite_excluded"]), (5, 4, 1))
        self.assertEqual((counts["positive_domain_rewards"], counts["negative_domain_rewards"]), (3, 1))
        self.assertEqual((counts["cmopd_keep"], counts["cmopd_zero"]), (1, 3))
        self.assertEqual(counts["veto_by_teacher"]["math"], {"positive_denominator": 3, "positive_veto": 2,
                                                           "negative_denominator": 1, "negative_veto": 1})
        self.assertEqual(counts["veto_by_teacher"]["code"]["positive_veto"], 1)
        self.assertEqual(counts["veto_by_teacher"]["if"]["positive_denominator"], 0)
        actual = diagnostics["overall"]["sampled_eos"]
        self.assertEqual((actual["positions"], actual["positive_domain_rewards"], actual["positive_vetoed"]), (1, 1, 1))
        counterfactual = diagnostics["overall"]["eos_counterfactual"]
        self.assertEqual((counterfactual["valid_tokens"], counterfactual["positive_vetoed"]), (5, 2))
        self.assertEqual([b["start"] for b in diagnostics["position_bins"]], [0, 2, 4])
        self.assertEqual([b["counts"]["sampled"]["positions"] for b in diagnostics["position_bins"]], [2, 2, 1])
        d.canonical(diagnostics)  # No nonstandard JSON NaN/Infinity.

    def test_matched_comparisons_and_length_summary(self):
        record, probs = self.fixture()
        diagnostic = d.summarize_sequence(record, probs, 0.8, 256)
        summary = d.new_domain_summary()
        d.add_sequence_summary(summary, record, diagnostic)
        match = next(c for c in d.matched_comparisons({"if": summary}) if c["sign"] == "positive")
        self.assertEqual((match["domain"], match["start"], match["end_exclusive"]), ("if", 0, 256))
        self.assertTrue(match["both_observed"])
        self.assertEqual(match["sampled_eos"]["n"], 1)
        self.assertEqual(match["ordinary_tokens"]["n"], 2)
        self.assertEqual(match["veto_rate_difference"], 0.5)
        self.assertEqual((summary["normal_termination"], summary["length_cap"], summary["at_token_cap"]), (1, 0, 1))
        self.assertEqual((summary["minimum_length"], summary["maximum_length"]), (5, 5))
        negative = next(c for c in d.matched_comparisons({"if": summary}) if c["sign"] == "negative")
        self.assertFalse(negative["both_observed"])
        self.assertIsNone(negative["veto_rate_difference"])

    def test_zero_and_all_invalid_are_distinct(self):
        record = {"domain": "math", "response_ids": [2, 9], "eos_token_ids": [9]}
        probs = {name: {"sampled": [-1, None], "eos": [-1, None]} for name in d.MODELS}
        group = d.summarize_sequence(record, probs, 0.8, 256)["overall"]
        self.assertEqual(group["sampled"]["zero_domain_rewards"], 1)
        self.assertEqual(group["sampled"]["cmopd_zero"], 1)
        self.assertEqual(group["sampled"]["nonfinite_excluded"], 1)
        d.validate_counts(group)
        group["sampled"]["cmopd_zero"] += 1
        with self.assertRaises(ValueError):
            d.validate_counts(group)

    def test_probability_length_mismatch_rejected(self):
        record, probs = self.fixture()
        probs["math"]["sampled"].pop()
        with self.assertRaisesRegex(ValueError, "align"):
            d.summarize_sequence(record, probs, 0.8, 256)


class CLITest(unittest.TestCase):
    def test_all_help_without_site_packages(self):
        for phase in ([], ["generate"], ["score"]):
            process = subprocess.run([sys.executable, "-B", "-S", str(SCRIPT), *phase, "--help"],
                                     capture_output=True, text=True, timeout=20)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertIn("usage:", process.stdout)

    def test_requested_cli_flags_and_defaults(self):
        parser = d.build_parser()
        gen = parser.parse_args(["generate", "--student", "local/student", "--dataset", "diagnostic.parquet",
                                 "--output", "rollouts.jsonl", "--seed", "42", "--max-new-tokens", "8192",
                                 "--max-prompt-tokens", "1024", "--samples-per-prompt", "1", "--device", "cuda:0"])
        self.assertEqual((gen.seed, gen.max_new_tokens, gen.max_prompt_tokens, gen.samples_per_prompt), (42, 8192, 1024, 1))
        scoring = parser.parse_args(["score", "--rollouts", "rollouts.jsonl", "--student", "local/student",
                                     "--math-teacher", "math", "--code-teacher", "code", "--if-teacher", "runtime/if",
                                     "--output", "scores.jsonl", "--summary", "summary.json", "--epsilon", ".8",
                                     "--position-bin-size", "256", "--device", "cuda:0"])
        self.assertEqual((scoring.epsilon, scoring.position_bin_size, scoring.logits_chunk_size), (0.8, 256, 64))
        for validator, value in ((d.positive_int, "0"), (d.finite_nonnegative, "nan"),
                                 (d.finite_nonnegative, "inf"), (d.nonnegative_int, "-1")):
            with self.assertRaises(argparse.ArgumentTypeError):
                validator(value)

    def test_publication_never_overwrites_and_rolls_back_own_outputs(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as directory:
            root = Path(directory)
            source, first, second = root / "source", root / "new.jsonl", root / "existing.json"
            source.write_text("new", encoding="utf-8")
            second.write_text("old", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                d.publish_artifacts([(source, first), (source, second)])
            self.assertFalse(first.exists())
            self.assertEqual(second.read_text(), "old")
            self.assertFalse(list(root.glob(".step-diagnose-*")))
            with self.assertRaises(FileExistsError):
                d.ensure_new_outputs(second)
            with self.assertRaises(ValueError):
                d.ensure_new_outputs(first, first)
            d.publish_artifacts([(source, first)])
            self.assertEqual(first.read_text(), "new")

    def test_mocked_two_phase_io_provenance_dedup_and_cleanup(self):
        # This exercises the real two-phase orchestration with scalar-score model
        # doubles. Tensor algebra is checked independently in the optional tests.
        with tempfile.TemporaryDirectory(dir=SCRATCH) as directory:
            root = Path(directory)
            paths = {name: make_checkpoint(root, name) for name in d.MODELS}
            dataset = root / "diagnostic.parquet"
            dataset.write_bytes(b"stand-in Parquet; reader is mocked")
            input_rows = [row(), row(), row("second prompt", "math"), row("long", "code")]
            parquet = types.ModuleType("pyarrow.parquet")
            parquet.ParquetFile = lambda path: types.SimpleNamespace(iter_batches=lambda **kw: [
                types.SimpleNamespace(to_pylist=lambda: input_rows)])
            arrow = types.ModuleType("pyarrow")
            arrow.parquet = parquet
            dependencies = (FAKE_TORCH, FakeConfig, FakeModel, FakeTokenizer, FakeGenerationConfig, lambda seed: None)
            output = root / "rollouts.jsonl"
            gen = d.build_parser().parse_args(["generate", "--student", str(paths["student"]),
                                               "--dataset", str(dataset), "--output", str(output),
                                               "--max-prompt-tokens", "3", "--max-new-tokens", "4",
                                               "--samples-per-prompt", "2", "--device", "cpu"])
            with mock.patch.object(d, "runtime_dependencies", return_value=dependencies), \
                 mock.patch.dict(sys.modules, {"pyarrow": arrow, "pyarrow.parquet": parquet}), \
                 redirect_stdout(io.StringIO()):
                d.generate(gen)
            generated = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(generated), 4)
            self.assertEqual(generated[0]["source_indices"], [0, 1])
            self.assertEqual(generated[0]["prompt"], row()["prompt"])
            self.assertEqual(generated[0]["response_ids"], [2, 8])
            self.assertEqual(generated[0]["eos_token_ids"], [8, 9])
            self.assertEqual(generated[0]["generation"]["input_counts"]["overlong_prompts"], 1)
            with output.open("a", encoding="utf-8") as handle:
                d.write_json(handle, generated[0])
            order = []
            def scalar_model(args, model_path, db, target, eos_ids, torch, auto_model):
                order.append(model_path.name)
                with target.open("w", encoding="utf-8") as handle:
                    for sample in d.records(db):
                        base = -3 if model_path.name == sample["domain"] else -4
                        d.write_json(handle, {"sample_id": sample["sample_id"],
                                              "sampled": [base, base], "eos": [base, base]})
            scoring = d.build_parser().parse_args([
                "score", "--student", str(paths["student"]), "--rollouts", str(output),
                "--math-teacher", str(paths["math"]), "--code-teacher", str(paths["code"]),
                "--if-teacher", str(paths["if"]), "--output", str(root / "scores.jsonl"),
                "--summary", str(root / "summary.json"), "--device", "cpu"])
            with mock.patch.object(d, "runtime_dependencies", return_value=dependencies), \
                 mock.patch.object(d, "score_model", side_effect=scalar_model), redirect_stdout(io.StringIO()):
                d.score(scoring)
            self.assertEqual(order, list(d.MODELS))
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual(summary["rollouts"]["unique_samples"], 4)
            self.assertEqual(summary["rollouts"]["duplicate_samples_removed"], 1)
            self.assertEqual(summary["rollouts"]["unique_prompts"], 2)
            self.assertEqual(summary["overall"]["counts"]["sampled"]["valid_tokens"], 8)
            self.assertIn("NOT sampled training observations", summary["definitions"]["eos_counterfactual"])
            self.assertEqual(summary["definitions"]["eos_aggregation"], "logsumexp over the union stop event")
            scored = [json.loads(line) for line in (root / "scores.jsonl").read_text().splitlines()]
            self.assertEqual(scored[0]["sources"], generated[0]["sources"])
            self.assertFalse(list(root.glob("step-diagnose-*")))
            self.assertFalse(list(root.glob(".step-diagnose-*")))


@unittest.skipUnless(HAS_TORCH, "optional tensor integration skipped: torch is not installed")
class TorchIntegrationTests(unittest.TestCase):
    def test_chunked_gather_and_multi_eos_match_full_softmax(self):
        import torch
        logits = torch.tensor([[[0, 1, 2, 3, 4], [4, 1, 0, 2, 3],
                                [2, 3, 1, 4, 0], [1, 0, 4, 3, 2]]], dtype=torch.float32)
        response, stops = [1, 2, 4], [3, 4]
        expected = torch.log_softmax(logits[0, 1:4], dim=-1)
        for chunk_size in (1, 2, 100):
            actual = d.selected_log_probs(logits, 2, response, stops, chunk_size)
            for i, token in enumerate(response):
                self.assertAlmostEqual(actual["sampled"][i], expected[i, token].item(), places=6)
                self.assertAlmostEqual(actual["eos"][i], torch.logsumexp(expected[i, stops], dim=0).item(), places=6)
        logits[0, 2] = float("nan")
        self.assertIsNone(d.selected_log_probs(logits, 2, response, stops, 1)["sampled"][1])
        with self.assertRaises(ValueError):
            d.selected_log_probs(logits[:, :2], 2, response, stops, 1)

    @unittest.skipUnless(HAS_TRANSFORMERS, "optional local model integration skipped: transformers is not installed")
    def test_tiny_causal_model_full_forward_matches_prefix_replay(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
        torch.manual_seed(7)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=16, n_positions=16, n_embd=8,
                                         n_layer=1, n_head=2, bos_token_id=0, eos_token_id=15)).eval()
        ids = [0, 2, 3, 7, 15]
        with torch.inference_mode():
            logits = model(torch.tensor([ids[:-1]]), use_cache=False).logits
            scored = d.selected_log_probs(logits, 2, ids[2:], [15], 1)
            for offset, target in enumerate(ids[2:]):
                prefix = model(torch.tensor([ids[:2 + offset]]), use_cache=False).logits[0, -1]
                expected = torch.log_softmax(prefix.float(), dim=-1)
                self.assertAlmostEqual(scored["sampled"][offset], expected[target].item(), places=5)
                self.assertAlmostEqual(scored["eos"][offset], expected[15].item(), places=5)
        self.assertEqual(scored["sampled"][-1], scored["eos"][-1])


if __name__ == "__main__":
    unittest.main()
