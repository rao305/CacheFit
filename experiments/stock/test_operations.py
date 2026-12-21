import json
from pathlib import Path
import unittest

import run


ROOT = Path(__file__).parent / 'operations'


def load(name):
    return json.loads((ROOT / name).read_text())


class Operations(unittest.TestCase):
    def test_documents(self):
        seen = set()
        for case in load('cases.json'):
            prompt = run.make_prompt(case)
            lines = prompt.split('DOCUMENT:\n')[1].split('\nQUESTION:')[0].splitlines()
            self.assertEqual(len(lines), len(case['filler']) + 1)
            self.assertEqual(len(set(lines)), len(lines))
            self.assertFalse(seen.intersection(lines))
            seen.update(lines)
            self.assertIn(case['facts'][0][1], case['facts'][0][0])

    def test_frozen_pairs(self):
        metadata = load('metadata.json')
        self.assertEqual(metadata['status'], 'complete')
        self.assertEqual(metadata['cases_sha256'], run.sha256(ROOT / 'cases.json'))
        self.assertEqual(metadata['swapouts_at_start'], metadata['swapouts_at_finish'])
        rows = load('results.json')
        self.assertEqual(len(rows), 8)
        cases = load('cases.json')
        self.assertEqual(len(cases), 4)
        for i, case in enumerate(cases):
            pair = rows[2*i:2*i+2]
            modes = ['f16', 'q8_0']
            self.assertEqual([r['key_type'] for r in pair], modes[::-1] if i % 2 else modes)
            self.assertEqual(pair[0]['rendered_prompt_sha256'], pair[1]['rendered_prompt_sha256'])
            for row in pair:
                self.assertEqual(row['case'], case['id'])
                self.assertLessEqual(row['prompt_tokens'] + 32, metadata['context'])
                self.assertEqual(row['expected'], [case['facts'][0][1]])
                self.assertEqual(row['correct'], run.matches(row['answer'], row['expected']))
