import unittest
from unittest.mock import patch
import stock_timing as timing


class Timing(unittest.TestCase):
    def test_swap_pressure_and_missing_counter(self):
        for values in [('Swapouts: 1.',), ('Swapouts: 0.', '2'), ('unknown',)]:
            with patch.object(timing, 'read', side_effect=values), self.assertRaises(RuntimeError):
                timing.guard()

    def test_abort_child(self):
        with patch.object(timing, 'guard', side_effect=[None, RuntimeError('pressure')]):
            with self.assertRaisesRegex(RuntimeError, 'pressure'):
                timing.measure(['sleep', '10'])

    def test_failed_command(self):
        with patch.object(timing, 'guard'), self.assertRaises(RuntimeError):
            timing.measure(['false'])

    def test_missing_phase(self):
        with self.assertRaises(ValueError):
            timing.parse('[{}]', 'f16')

    def test_archived_samples(self):
        import json
        from pathlib import Path
        root = Path(__file__).resolve().parents[1] / 'experiments/stock/results/timing'
        for i, mode in enumerate(timing.ORDER):
            record = json.loads((root / f'{i}-{mode}.json').read_text())
            rows = json.loads(record['stdout'])
            rates = timing.parse(record['stdout'], mode)
            self.assertAlmostEqual(rates[0][0], 512e9 / rows[0]['samples_ns'][0])
            self.assertAlmostEqual(rates[1][0], 64e9 / rows[1]['samples_ns'][0])
            for key, value in [('n_gpu_layers', 1), ('samples_ns', [0, 1, 2]), ('type_k', 'bad')]:
                bad = [rows[0], dict(rows[1], **{key: value})]
                with self.assertRaises(ValueError):
                    timing.parse(json.dumps(bad), mode)
