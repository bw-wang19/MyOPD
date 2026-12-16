import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import reward_policy
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'torch required for the worker adapter test')
class WorkerAdapterTests(unittest.TestCase):
    def test_cpu_teacher_outputs_feed_correct_rewards_and_metrics(self):
        class Config(dict):
            def __getattr__(self, name):
                return self[name]
        class Proto:
            def __init__(self, tensors, non_tensors=None):
                self.batch = tensors
                self.non_tensor_batch = non_tensors or {}
                self.meta_info = {'global_steps': 1}
            def __len__(self):
                return self.batch['responses'].shape[0]
            @classmethod
            def from_dict(cls, tensors, non_tensors=None):
                return cls(tensors, non_tensors)
        verl = types.ModuleType('verl'); verl.DataProto = Proto
        workers = types.ModuleType('verl.workers')
        routing = types.ModuleType('verl.workers.mopd_routing')
        routing.validate_config = lambda config: (['code', 'if', 'math'], 'math', {'if': 'if', 'math': 'math', 'code': 'code'})
        routing.route_by_ability = lambda abilities, *args: list(abilities)
        ell = {'if': [[1., 1., -1., 0.]], 'code': [[-1., .1, -.2, 0.]], 'math': [[.1, .2, .2, 0.]]}
        calls = []
        def score(worker, data, estimator, force_teacher):
            calls.append(force_teacher)
            return Proto({'teacher_logp_sampled': torch.tensor(ell[force_teacher]) - 2,
                          'teacher_entropy': torch.ones(1, 4)})
        routing.compute_routed_scores = score
        modules = {'verl': verl, 'verl.workers': workers,
                   'verl.workers.mopd_routing': routing,
                   'verl.workers.eos_veto_policy': reward_policy}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location('eos_veto_test_worker', ROOT / 'worker.py')
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            data = Proto({'old_log_probs': torch.full((1, 4), -2.),
                          'responses': torch.tensor([[99, 7, 8, 0]]),
                          'response_mask': torch.tensor([[1, 1, 1, 0]])}, {'ability': ['if']})
            original_mask = data.batch['response_mask'].clone()
            cfg = Config(arm='eos_protect', seed=42, position_bin_size=256,
                         eos_token_ids=[99], metrics_dir=tmp)
            worker = types.SimpleNamespace(config=Config(eos_veto=cfg, consensus_epsilon=.8))
            out = module.compute_scores(worker, data)
            self.assertEqual(calls, ['code', 'if', 'math'])
            self.assertEqual(out.batch['rm_scores'].tolist(), [[1., 0., -1., 0.]])
            self.assertTrue(torch.equal(original_mask, data.batch['response_mask']))
            rows = [json.loads(line) for file in Path(tmp).glob('*.jsonl') for line in file.read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['buckets'][0]['eos_restored'], 1)
            self.assertEqual(rows[0]['buckets'][0]['ordinary_donors_removed'], 1)


if __name__ == '__main__':
    unittest.main()
