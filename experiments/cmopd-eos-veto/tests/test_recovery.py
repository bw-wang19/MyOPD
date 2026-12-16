import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery import recover_training, recover_evaluation
from run import atomic_json, verify_runtime, sha256
from prepare_runtime import REVISION


class RecoveryTests(unittest.TestCase):
    def final_checkpoint(self, run):
        actor = run / 'checkpoints/global_step_300/actor'
        actor.mkdir(parents=True)
        (actor / 'weights.pt').write_bytes(b'fixture')
        (run / 'checkpoints/latest_checkpointed_iteration.txt').write_text('300')

    def test_final_checkpoint_without_receipt_is_verified_and_recovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.final_checkpoint(run)
            calls = []
            def summary(path):
                calls.append(path)
                return {'verified_step_rank_records': 1200}
            self.assertTrue(recover_training(run, 300, atomic_json, summary))
            self.assertEqual(calls, [run])
            done = json.loads((run / 'train.done.json').read_text())
            self.assertTrue(done['recovered'])
            self.assertIsNone(done['cumulative_wall_seconds'])
            self.assertEqual(done['state'], 'complete')
            self.assertTrue(recover_training(run, 300, atomic_json, summary))

    def test_invalid_metrics_do_not_create_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp); self.final_checkpoint(run)
            def fail(_):
                raise ValueError('missing reward ranks')
            with self.assertRaises(ValueError):
                recover_training(run, 300, atomic_json, fail)
            self.assertFalse((run / 'train.done.json').exists())

    def test_marker_without_weights_is_not_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'checkpoints').mkdir()
            (run / 'checkpoints/latest_checkpointed_iteration.txt').write_text('300')
            with self.assertRaises(ValueError):
                recover_training(run, 300, atomic_json, lambda _: {})

    def test_eval_report_rechecked_without_generating_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            evaluation = run / 'eval/avg8/test'
            evaluation.mkdir(parents=True)
            report = {'evaluation_directory': str(evaluation.resolve()), 'macro_percent': 51.0}
            atomic_json(run / 'evaluation.json', report)
            cfg = {'python': sys.executable, 'reproduction': '/repro'}
            def fake_summary(command, **kwargs):
                self.assertIn('summarize.py', command[1])
                Path(command[command.index('--output') + 1]).write_text(json.dumps(report))
            with patch('recovery.subprocess.run', side_effect=fake_summary) as process:
                self.assertTrue(recover_evaluation(run, cfg, {}, ROOT, atomic_json))
                self.assertEqual(process.call_count, 1)
            self.assertTrue((run / 'eval.done.json').exists())
            self.assertFalse(list(run.glob('evaluation-recheck-*.json')))

    def test_changed_eval_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp); evaluation = run / 'eval/avg8/test'; evaluation.mkdir(parents=True)
            report = {'evaluation_directory': str(evaluation.resolve()), 'macro_percent': 51.0}
            atomic_json(run / 'evaluation.json', report)
            def changed(command, **kwargs):
                Path(command[-1]).write_text(json.dumps({**report, 'macro_percent': 52.0}))
            with patch('recovery.subprocess.run', side_effect=changed):
                with self.assertRaises(ValueError):
                    recover_evaluation(run, {'python': sys.executable, 'reproduction': '/repro'}, {}, ROOT, atomic_json)
            self.assertEqual(json.loads((run / 'evaluation.json').read_text()), report)
            self.assertFalse((run / 'eval.done.json').exists())

    def test_runner_and_external_callback_are_fingerprinted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); runtime = root / 'runtime'; runtime.mkdir()
            repro = root / 'repro'; repro.mkdir()
            (root / 'run.py').write_text('learning_rate = 1e-6')
            (repro / 'reward.py').write_text('score = 1')
            manifest = {'upstream_revision': REVISION, 'runtime_files': {},
                        'experiment_sources': {'run.py': sha256(root / 'run.py')},
                        'reproduction_sources': {'reward.py': sha256(repro / 'reward.py')}}
            atomic_json(runtime / 'eos-veto-runtime.json', manifest)
            cfg = {'runtime': str(runtime), 'reproduction': str(repro)}
            with patch('run.ROOT', root):
                verify_runtime(cfg)
                (root / 'run.py').write_text('learning_rate = 2e-6')
                with self.assertRaises(ValueError):
                    verify_runtime(cfg)
                (root / 'run.py').write_text('learning_rate = 1e-6')
                (repro / 'reward.py').write_text('score = 0')
                with self.assertRaises(ValueError):
                    verify_runtime(cfg)


if __name__ == '__main__':
    unittest.main()
