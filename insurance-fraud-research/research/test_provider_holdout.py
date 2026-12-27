import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import provider_holdout as h
import test_provider_fusion_attribution as fixtures


class TestHoldout(unittest.TestCase):
    def test_prediction_lock_and_single_evaluation(self):
        fixture = fixtures.FusionAttributionChecks()
        matrix, pairs, labels, _, roles, providers = fixture.data()
        role = roles[0]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            rules = root / 'research/protocols' / h.PROTOCOL
            rules.parent.mkdir(parents=True)
            rules.write_text('fixture')
            label_path = root / 'test/labels.csv'
            label_path.parent.mkdir()
            targets = [(i, labels[i]) for i in reversed(role['outer_ids'])]
            h.fusion.write_csv(label_path, ['node_index', 'target'],
                               [dict(node_index=i, target=y) for i, y in targets])
            inputs = {'matrix': matrix, 'providers': providers, 'accessed': {},
                      'manifest': {'output_sha256': {'test/labels.csv': h.digest(label_path)}}}
            ctx = ({'seeds': list(h.SEEDS), 'alpha_grid': [i/20 for i in range(21)]},
                   {'models': [fixture.specification()]}, fixture.neural(), {}, root, inputs, labels,
                   {'shared_patient': [(a,b,1) for a,b in pairs]}, role)
            with patch.object(h, 'read_context', return_value=ctx), patch.object(h, 'PROTOCOL_SHA', h.digest(rules)):
                with patch.object(h, 'read_test_targets', side_effect=AssertionError('opened test labels')):
                    with self.assertRaises(ValueError):
                        h.run('evaluate', root)
                    h.run('predict', root)
                    h.run('predict', root)
                    output = root / 'outputs/provider_holdout_v1'
                    locked = output / 'predictions/fit/A.csv'
                    original = locked.read_bytes()
                    locked.write_bytes(original + b'\n')
                    with self.assertRaises(ValueError):
                        h.run('evaluate', root)
                    locked.write_bytes(original)
                with patch.object(h, 'read_test_targets', wraps=h.read_test_targets) as reader:
                    h.run('evaluate', root)
                    h.run('evaluate', root)
                    self.assertEqual(reader.call_count, 1)
                summary = json.loads((output / 'evaluation.json').read_text())
                self.assertEqual(len(summary['per_seed_ap']), 3)
                self.assertEqual(len(summary['paired_ap_differences']), 5)
                for name, stats in summary['paired_ap_differences'].items():
                    left, right = name.split('-')
                    self.assertAlmostEqual(stats['mean'], summary['mean_ap'][left] - summary['mean_ap'][right])
