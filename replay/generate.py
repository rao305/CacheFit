#!/usr/bin/env python3
"""Render the offline replay from committed experiment records."""
import csv
import html
import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'replay' / 'index.html'


def render():
    records = json.loads((ROOT / 'experiments/stock/results/2026-12-20-heldout-linked.json').read_text())['results']
    cases = defaultdict(dict)
    for row in records:
        if row['key_type'] not in ('f16', 'q8_0') or row['key_type'] in cases[row['case']]:
            raise ValueError('unexpected or duplicate cache mode')
        cases[row['case']][row['key_type']] = row
    if len(cases) != 16 or any(set(pair) != {'f16', 'q8_0'} for pair in cases.values()):
        raise ValueError('expected 16 paired held-out cases')
    counts = {mode: sum(pair[mode]['correct'] for pair in cases.values()) for mode in ('f16', 'q8_0')}
    if any(pair['f16']['correct'] and not pair['q8_0']['correct'] for pair in cases.values()):
        raise ValueError('held-out record contradicts the stated paired result')
    pairs = ''.join('<tr><th scope="row">{}</th><td>{}</td><td>{}</td></tr>'.format(
        html.escape(name), 'Correct' if pair['f16']['correct'] else 'Incorrect',
        'Correct' if pair['q8_0']['correct'] else 'Incorrect') for name, pair in sorted(cases.items()))
    with (ROOT / 'docs/results/2026-12-20-reproduce/kernel-bench.csv').open(newline='') as source:
        rows = list(csv.DictReader(source))
    kernels = [('fp16_neon', 'FP16 keys · NEON'), ('packed_neon', 'INT8 keys · FP32 query'),
               ('q8q_asm', 'INT8 keys · INT8 query (SDOT)')]
    selected = {}
    for row in rows:
        if row['tokens'] == '4096' and row['head_dim'] == '128' and row['kernel'] in dict(kernels):
            if row['kernel'] in selected:
                raise ValueError('duplicate kernel result')
            selected[row['kernel']] = float(row['median_ns_per_token'])
    if set(selected) != dict(kernels).keys():
        raise ValueError('missing kernel result')
    timing = ''.join(f'<tr><th scope="row">{html.escape(label)}</th><td>{selected[key]:.3f} ns/token</td></tr>' for key, label in kernels)
    return PAGE.replace('@@F16@@', str(counts['f16'])).replace('@@Q8@@', str(counts['q8_0'])).replace('@@PAIRS@@', pairs).replace('@@TIMING@@', timing)


PAGE = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CacheFit · Recorded results</title><style>
:root{color-scheme:light; font-family:system-ui,sans-serif; color:#172b33; background:#f6f4ed}body{max-width:64rem;margin:auto;padding:2rem 1.25rem;line-height:1.55}header{border-bottom:1px solid #aabbb6;padding-bottom:1.5rem}h1{font-size:clamp(2.2rem,6vw,4.4rem);line-height:1.05;letter-spacing:-.04em;margin:.5rem 0}h2{margin-top:0}a{color:#075f57}a:focus-visible,summary:focus-visible{outline:3px solid #ba641e;outline-offset:3px}.eyebrow{font-size:.8rem;font-weight:700;text-transform:uppercase;letter-spacing:.12em;color:#14675c}.lead{font-size:1.17rem;max-width:52rem}.notice{background:#e1eee9;border-left:4px solid #14675c;padding:1rem}section{background:#fff;border:1px solid #d8e0dc;border-radius:.6rem;padding:1.4rem;margin:1.2rem 0}.metrics{display:flex;gap:1rem;flex-wrap:wrap}.metric{flex:1;min-width:12rem;background:#f1f6f3;padding:1rem;border-radius:.4rem}.metric strong{display:block;font-size:2.2rem;line-height:1.2}.metric span{font-size:.9rem}table{border-collapse:collapse;width:100%;text-align:left}th,td{padding:.55rem;border-bottom:1px solid #d8e0dc}summary{cursor:pointer;font-weight:650}footer{font-size:.9rem;color:#405751}
</style></head><body><header><p class="eyebrow">CacheFit / recorded research</p><h1>What the experiments showed</h1><p class="lead">A small, offline replay of results recorded on Apple Silicon. These are archived observations, not a live model or benchmark.</p><nav aria-label="Page sections"><a href="#recall">Recall screen</a> · <a href="#kernel">Kernel timing</a> · <a href="#limits">Limits</a></nav></header>
<main><section id="recall"><p class="eyebrow">01 / Stock llama.cpp</p><h2>Held-out recall</h2><p>Sixteen synthetic linked-fact questions, run once per cache mode with greedy decoding. Values were FP16 in both modes.</p><div class="metrics"><div class="metric"><strong>@@F16@@ / 16</strong><span>FP16 keys · exact answers</span></div><div class="metric"><strong>@@Q8@@ / 16</strong><span>Q8 keys · exact answers</span></div></div><p>This small screen found no FP16-correct, Q8-wrong pair. It cannot rule out small quality differences or establish general equivalence.</p><details><summary>Show paired case outcomes</summary><table><thead><tr><th scope="col">Case</th><th scope="col">FP16</th><th scope="col">Q8</th></tr></thead><tbody>@@PAIRS@@</tbody></table></details><p><a href="../experiments/stock/results/2026-12-20-heldout-linked.json">Raw held-out record</a> · <a href="../experiments/stock/results/2026-12-20-heldout-linked.md">Screen details</a></p></section>
<section id="kernel"><p class="eyebrow">02 / Standalone kernel</p><h2>Scoring time, in isolation</h2><p>Median nanoseconds per token for 4,096 keys, head dimension 128, one thread and 15 trials on an Apple M5 Pro. Smaller is faster.</p><table><thead><tr><th scope="col">Implementation</th><th scope="col">Median</th></tr></thead><tbody>@@TIMING@@</tbody></table><p>The SDOT row uses a quantized query. It does not include query quantization and is not a comparison of end-to-end model inference.</p><p><a href="../docs/results/2026-12-20-reproduce/kernel-bench.csv">Raw benchmark CSV</a> · <a href="../docs/report.md#standalone-kernel">Methods and more sizes</a></p></section>
<section id="limits"><p class="eyebrow">03 / Interpretation</p><h2>What remains unproven</h2><p class="notice">No CacheFit integration into llama.cpp was built. These results do not demonstrate faster inference, longer usable context, or an accuracy benefit from the recent FP16 window.</p><p>The recall data uses one model and a small synthetic set; timing covers one scoring function. See the <a href="../docs/report.md">full report</a> for environment, reproducibility, and limitations.</p></section></main><footer>Generated from committed records with <code>python3 replay/generate.py</code>. No network or model required.</footer></body></html>
'''

if __name__ == '__main__':
    output = render()
    if sys.argv[1:] == ['--check']:
        if not OUT.exists() or OUT.read_text() != output:
            raise SystemExit('Replay differs from recorded data; run python3 replay/generate.py')
        print('Replay matches recorded data')
    elif sys.argv[1:]:
        raise SystemExit('usage: python3 replay/generate.py [--check]')
    else:
        OUT.write_text(output)
        print(f'Wrote {OUT.relative_to(ROOT)}')
