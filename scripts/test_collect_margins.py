import math
import unittest

import collect_margins as collector


class Margins(unittest.TestCase):
    def test_uniform_and_rare(self):
        _, _, steps = collector.parse('2\n1\n0 9 9 2\n1 -990 10 1')
        self.assertAlmostEqual(steps[0]['logp'], -math.log(2))
        self.assertEqual(steps[1]['logp'], -1000)

    def test_bad_inputs(self):
        for line in ['', '1 nan 2 1', '2 1 1 2', '1 2 1 1', '1 2 2 3', '0 1 1 0']:
            with self.assertRaises(ValueError):
                collector.parse('2\n0\n' + line)

    def test_pair(self):
        runs = {mode: {code: {'stdout': '10\n0\n' + ''.join(
            f'{digit} {0 if i == 0 else -i} 0 2\n' for digit in code)}
            for i, code in enumerate(collector.CODES)} for mode in ('f16', 'q8_0')}
        self.assertAlmostEqual(collector.summarize(runs)['f16']['margin'], 4)
        row = runs['q8_0']['3148']
        for old, new in [('\n0\n', '\n1\n'), ('3 0', '2 0')]:
            original = row['stdout']
            row['stdout'] = original.replace(old, new)
            with self.assertRaises(ValueError):
                collector.summarize(runs)
            row['stdout'] = original

    def test_render(self):
        text = collector.render()
        self.assertTrue(text.endswith('<|im_start|>assistant\n'))
        for code in collector.CODES:
            self.assertIn(code, text)

    def test_archived_run(self):
        import hashlib
        import json
        root = collector.STOCK / 'margins'
        raw = json.loads((root / 'raw.json').read_text())
        self.assertEqual(raw['revision'], collector.REVISION)
        self.assertEqual(raw['model'], collector.MODEL)
        self.assertEqual(raw['client'], collector.checksum(root / 'score.cpp'))
        self.assertEqual(raw['prompt_sha256'], hashlib.sha256(collector.render().encode()).hexdigest())
        scores = collector.summarize(raw['runs'])
        expected = json.loads((root / 'scores.json').read_text())
        for mode, result in scores.items():
            self.assertAlmostEqual(result['margin'], expected[mode]['margin'], places=10)
            answers = result['answers']
            for code, value in answers.items():
                self.assertAlmostEqual(value['total'], expected[mode]['answers'][code]['total'])
            # Independent processes see identical first two digits before diverging.
            for i in (0, 1):
                self.assertAlmostEqual(answers['3148']['steps'][i]['logp'],
                                       answers['3184']['steps'][i]['logp'], places=5)
