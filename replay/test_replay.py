import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import unittest

import generate


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.links.append(dict(attrs).get('href', ''))


class ReplayTests(unittest.TestCase):
    def test_generated_page_matches_source_and_links_resolve(self):
        self.assertEqual(generate.OUT.read_text(), generate.render())
        parser = Links()
        parser.feed(generate.OUT.read_text())
        self.assertTrue(parser.links)
        for link in parser.links:
            path = link.partition('#')[0]
            if path:
                self.assertTrue((generate.OUT.parent / path).is_file(), link)

    def test_reported_heldout_counts_and_timing_match_records(self):
        root = generate.ROOT
        records = json.loads((root / 'experiments/stock/results/2026-12-20-heldout-linked.json').read_text())['results']
        counts = {mode: sum(row['correct'] for row in records if row['key_type'] == mode)
                  for mode in ('f16', 'q8_0')}
        page = generate.OUT.read_text()
        for value in counts.values():
            self.assertIn(f'{value} / 16', page)
        with (root / 'docs/results/2026-12-20-reproduce/kernel-bench.csv').open(newline='') as source:
            rows = list(csv.DictReader(source))
        for kernel in ('fp16_neon', 'packed_neon', 'q8q_asm'):
            row = next(row for row in rows if row['kernel'] == kernel and row['tokens'] == '4096' and row['head_dim'] == '128')
            self.assertIn(f"{float(row['median_ns_per_token']):.3f} ns/token", page)


if __name__ == '__main__':
    unittest.main()
