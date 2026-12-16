import ast
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reward_policy import apply_policy, ARMS
from prepare_data import split_indices, prompt_key
from prepare_runtime import configure_evaluator
from eval_capture import generation_metadata, configure_rollout, configure_trainer
from run import load_config, build_plan, resolve_eos
from summarize import compare_runs, paired_bootstrap, summarize_metrics


class RewardTests(unittest.TestCase):
    def fixture(self):
        return dict(domain_ratios=[[1., 1., -1., -1., 0., 1.]],
                    other_min=[[-1., 0., -0.1, 0., -1., 0.]],
                    other_max=[[0., 0.2, 0.8, 0.79, 1., 0.]],
                    responses=[[99, 4, 5, 6, 7, 99]],
                    response_mask=[[1, 1, 1, 1, 1, 0]], domains=["if"], eos_ids=[99])

    def test_threshold_tie_and_padding(self):
        actual, _ = apply_policy(**self.fixture(), arm="consensus")
        self.assertEqual(actual, [[0., 1., 0., -1., 0., 0.]])

    def test_routed_binary_and_logratio(self):
        f = self.fixture()
        f["domain_ratios"][0][1] = 0.15
        actual, _ = apply_policy(**f, arm="routed_binary")
        self.assertEqual(actual, [[1., 1., -1., -1., 0., 0.]])
        actual, _ = apply_policy(**f, arm="routed_opd")
        self.assertEqual(actual[0][1], 0.15)

    def test_eos_restore_and_exact_donor_budget(self):
        actual, metrics = apply_policy(**self.fixture(), arm="eos_protect")
        self.assertEqual(actual, [[1., 0., 0., -1., 0., 0.]])
        self.assertEqual(metrics["buckets"][0]["eos_restored"], 1)
        self.assertEqual(metrics["buckets"][0]["ordinary_donors_removed"], 1)
        for s in metrics["strata"]:
            self.assertEqual(s["actual_kept"], s["consensus_kept"])

    def test_no_cross_position_donor(self):
        actual, metrics = apply_policy(**self.fixture(), arm="eos_protect", position_bin_size=1)
        self.assertEqual(actual[0][0], 0)
        self.assertEqual(metrics["buckets"][0]["eos_unmatched"], 1)

    def test_no_cross_domain_donor_or_non_if_restore(self):
        f = self.fixture()
        f["domains"] = ["math"]
        a, _ = apply_policy(**f, arm="consensus")
        b, _ = apply_policy(**f, arm="eos_protect")
        self.assertEqual(a, b)

    def test_random_mask_exact_strata_for_many_inputs(self):
        rng = random.Random(82)
        for seed in range(30):
            b, l = 6, 37
            f = dict(domain_ratios=[[rng.choice([-2., -.1, 0., .1, 2.]) for _ in range(l)] for _ in range(b)],
                     other_min=[[rng.uniform(-2, 0) for _ in range(l)] for _ in range(b)],
                     other_max=[[rng.uniform(0, 2) for _ in range(l)] for _ in range(b)],
                     responses=[[rng.choice([1, 2, 99, 100]) for _ in range(l)] for _ in range(b)],
                     response_mask=[[1] * 31 + [0] * 6 for _ in range(b)],
                     domains=["math", "code", "if"] * 2, eos_ids=[99, 100])
            for arm in ("random_mask", "eos_protect"):
                a, metrics = apply_policy(**f, arm=arm, seed=seed, position_bin_size=8)
                again, _ = apply_policy(**f, arm=arm, seed=seed, position_bin_size=8)
                self.assertEqual(a, again)
                for s in metrics["strata"]:
                    self.assertEqual(s["actual_kept"], s["consensus_kept"])
                for i in range(b):
                    self.assertTrue(all(x == 0 for x in a[i][31:]))
                    self.assertTrue(all(x == 0 or math.copysign(1, x) == math.copysign(1, f["domain_ratios"][i][t])
                                        for t, x in enumerate(a[i])))

    def test_nonfinite_valid_token_rejected(self):
        f = self.fixture(); f["other_min"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            apply_policy(**f, arm="consensus")
        f["response_mask"][0][0] = 0
        apply_policy(**f, arm="consensus")

    def test_malformed_inputs_rejected(self):
        for kwargs in ({"epsilon": -1}, {"epsilon": float("nan")}, {"position_bin_size": 0}):
            with self.assertRaises(ValueError):
                apply_policy(**self.fixture(), arm="consensus", **kwargs)


class SplitAndPlanTests(unittest.TestCase):
    def rows(self):
        rows = [dict(ability=d, data_source=d, prompt=[{"role": "user", "content": d + str(i)}])
                for d in ["math", "code", "if"] for i in range(12)]
        return rows + copy.deepcopy(rows)

    def test_duplicate_prompts_never_cross_split(self):
        rows = self.rows(); train, diagnostic, removed = split_indices(rows, 3, 42)
        self.assertEqual(len(diagnostic), 9)
        self.assertEqual(len(removed), 18)
        self.assertFalse({prompt_key(rows[i]["prompt"]) for i in train} &
                         {prompt_key(rows[i]["prompt"]) for i in diagnostic})
        self.assertEqual((train, diagnostic, removed), split_indices(rows, 3, 42))

    def test_testset_rejected(self):
        rows = self.rows(); rows[0]["data_source"] = "ifbench"
        with self.assertRaises(ValueError):
            split_indices(rows, 3, 42)

    def test_train_plans_preserve_objective_and_isolate_runs(self):
        cfg = load_config(None)
        plans = [build_plan(cfg, "train", a, 42) for a in ARMS]
        self.assertEqual(len({p["run"] for p in plans}), len(ARMS))
        for p in plans:
            args = p["command"]
            self.assertIn("actor_rollout_ref.actor.fsdp_config.model_dtype=fp32", args)
            self.assertIn("actor_rollout_ref.actor.loss_agg_mode=token-mean", args)
            self.assertIn("algorithm.adv_estimator=token_reward_direct", args)
            self.assertIn("actor_rollout_ref.actor.ppo_epochs=1", args)
            self.assertEqual(p["environment"]["MAX_RESP_LENGTH"], "8192")
            self.assertIn('/experiments/cmopd-eos-veto/work/', p["run"])
        self.assertNotEqual(plans[0]["run"], build_plan(cfg, "train", ARMS[0], 43)["run"])

    def test_dry_run_needs_no_assets(self):
        r = subprocess.run([sys.executable, str(ROOT / "run.py"), "train", "--arm", "eos_protect", "--dry-run"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["arm"], "eos_protect")

    def test_finish_reason_capture(self):
        outputs = [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2, 99], finish_reason="stop"),
                                              SimpleNamespace(token_ids=[1, 2], finish_reason="length")])]
        data = generation_metadata(outputs)
        self.assertEqual(data["eos_veto_generated_tokens"], [3, 2])
        self.assertEqual(data["eos_veto_stopped"], [1, 0])
        self.assertEqual(data["eos_veto_hit_length_cap"], [0, 1])
        self.assertEqual(data["eos_veto_last_token_id"], [99, 2])

    @unittest.skipUnless(os.environ.get("EOS_VETO_UPSTREAM_SOURCE"), "Pinned upstream source is optional")
    def test_real_pinned_upstream_adapters(self):
        source = Path(os.environ["EOS_VETO_UPSTREAM_SOURCE"])
        for name, fn in [("run_eval.py", configure_evaluator), ("ray_trainer.py", configure_trainer),
                         ("vllm_rollout_spmd.py", configure_rollout)]:
            text = (source / name).read_text()
            adapted = fn(text)
            ast.parse(adapted)
            with self.assertRaises((ValueError, StopIteration)):
                fn("wrong upstream revision")


class ReportTests(unittest.TestCase):
    def fixture(self, root, arm, seed, delta=0):
        directory = root / f'{arm}-{seed}'; directory.mkdir()
        manifest = {"arm": arm, "seed": seed, "profile": "full", "config": {"steps": 300},
                    "runtime_manifest_sha256": "code", "split_sha256": "split"}
        result = {"settings": {"samples_per_question": 8}, "dataset_sha256": {"test": "hash"},
                  "macro_percent": 50 + delta, "math_mean_percent": 50 + delta,
                  "code_mean_percent": 50 + delta, "if_strict_percent": 40 + delta,
                  "if_chars_median": 300,
                  "questions": [{"id": str(i), "benchmark": "IFBench", "score": .5 + delta/100} for i in range(5)]}
        for name, value in [("experiment.json", manifest), ("evaluation.json", result),
                            ("train.done.json", {"exit_code": 0})]:
            (directory/name).write_text(json.dumps(value))
        return directory

    def test_paired_seeds_and_question_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [self.fixture(root, a, s, 2 if a == "eos_protect" else 0)
                     for a in ["consensus", "eos_protect"] for s in [42, 43, 44]]
            report = compare_runs(paths, "consensus")
            self.assertAlmostEqual(report["comparisons"]["eos_protect"]["mean_delta"]["if_loose_pp"], 2)
            self.assertEqual(report["training_seeds"], [42, 43, 44])
            with self.assertRaises(ValueError):
                compare_runs(paths[:-1], "consensus")
            with self.assertRaises(ValueError):
                compare_runs(paths + [paths[0]], "consensus")

    def test_bootstrap_is_paired_and_percentage_points(self):
        self.assertEqual(paired_bootstrap([.1]*5, repetitions=100), [10., 10.])

    def test_missing_training_metrics_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'experiment.json').write_text(json.dumps({"profile": "full", "config": {"steps": 2, "gpus": "0,1"}}))
            with self.assertRaises(ValueError):
                summarize_metrics(root)


if __name__ == '__main__':
    unittest.main()
