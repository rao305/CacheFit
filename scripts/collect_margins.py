"""Collect full-vocabulary conditional probabilities on one development case."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from build_pinned_llama import OPTIONS, REVISION, checked_source, checksum
from stock_timing import MODEL, guard, measure, read

STOCK = Path(__file__).resolve().parents[1] / 'experiments/stock'
sys.path.insert(0, str(STOCK))
from run import make_prompt
from sensitivity import margin, sequence_logprob

CODES = ('3148', '3184', '1348')
LIBS = ['src/libllama.a', 'ggml/src/libggml.a', 'ggml/src/libggml-cpu.a',
        'ggml/src/ggml-blas/libggml-blas.a', 'ggml/src/libggml-base.a']


def render():
    case = json.loads((STOCK / 'direct-distractor-cases.json').read_text())[0]
    if case['id'] != 'direct-alder' or case['facts'][0][1] != CODES[0] or any(
            code not in d['text'] for code, d in zip(CODES[1:], case['distractors'], strict=True)):
        raise ValueError('development fixture changed')
    return '<|im_start|>user\n' + make_prompt(case) + '<|im_end|>\n<|im_start|>assistant\n'


def parse(output):
    size, prefix, *lines = output.splitlines()
    n = int(size)
    prompt = list(map(int, prefix.split()))
    if not prompt or not lines or len(prompt) + len(lines) > 8192 or any(not 0 <= t < n for t in prompt):
        raise ValueError('invalid prompt or continuation')
    steps = []
    for line in lines:
        token, logit, peak, mass = line.split()
        logit, peak, mass = map(float, (logit, peak, mass))
        if not (0 <= int(token) < n and 1 <= mass <= n and logit <= peak and math.isfinite(logit - peak)):
            raise ValueError('invalid softmax evidence')
        steps.append(dict(token=int(token), logit=logit, peak=peak, mass=mass,
                          logp=logit - peak - math.log(mass)))
    return n, prompt, steps


def summarize(runs):
    scores = {}
    reference = None
    for mode in ('f16', 'q8_0'):
        values = {}
        for code in CODES:
            n, prefix, steps = parse(runs[mode][code]['stdout'])
            ids = [s['token'] for s in steps]
            if reference is None:
                reference = (n, prefix)
            if reference != (n, prefix) or len(ids) != len(code):
                raise ValueError('unexpected prefix or digit count')
            if mode == 'q8_0' and ids != [s['token'] for s in scores['f16']['answers'][code]['steps']]:
                raise ValueError('candidate token mismatch')
            total, bound = sequence_logprob([(s['logp'], 'exact') for s in steps])
            values[code] = dict(steps=steps, total=total)
        scores[mode] = dict(answers=values, **margin((values[CODES[0]]['total'], 'exact'),
                          {c: (values[c]['total'], 'exact') for c in CODES[1:]}))
    return scores


def collect(source, build, model, dest):
    guard()
    checked_source(source)
    if read('sysctl', '-n', 'hw.model') != 'Mac17,8' or checksum(model) != MODEL:
        raise ValueError('machine or model mismatch')
    cache = dict(line.split('=', 1) for line in (build / 'CMakeCache.txt').read_text().splitlines()
                 if '=' in line and not line.startswith(('#', '/')))
    if Path(cache['CMAKE_HOME_DIRECTORY:INTERNAL']).resolve() != source.resolve():
        raise ValueError('wrong build source')
    settings = {k.split(':')[0]: v for k, v in cache.items()}
    for option in OPTIONS:
        key, value = option[2:].split('=')
        if settings.get(key) != value:
            raise ValueError(option)
    if REVISION[:9] not in (build / 'src/llama-version.h').read_text():
        raise ValueError('wrong compiled revision')
    dest.mkdir()
    binary = dest / 'score'
    client = STOCK / 'margins/score.cpp'
    command = ['c++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
               '-I', source / 'include', '-I', source / 'ggml/include', client,
               *(build / name for name in LIBS), '-framework', 'Accelerate', '-o', binary]
    subprocess.run(command, check=True)
    prompt = render()
    runs = {}
    record = dict(revision=REVISION, options=OPTIONS, compiler=read('c++', '--version').splitlines()[0],
                  os=read('sw_vers'), cpu=read('sysctl', '-n', 'machdep.cpu.brand_string'),
                  memory=int(read('sysctl', '-n', 'hw.memsize')), model=MODEL,
                  archives={name: checksum(build / name) for name in LIBS},
                  binary=checksum(binary), client=checksum(client), python=sys.version,
                  prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), runs=runs,
                  utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    for mode in ('f16', 'q8_0'):
        runs[mode] = {}
        for code in CODES:
            result = measure([binary, model, mode, prompt, code])
            log = result.pop('stderr')
            (dest / f'{mode}-{code}.log').write_text(log)
            if f'K ({mode}):' not in log or 'V (f16):' not in log or 'CPU KV buffer size' not in log:
                raise ValueError('CPU KV assignment unverified')
            runs[mode][code] = result
            (dest / 'raw.json').write_text(json.dumps(record, indent=2) + '\n')
    (dest / 'scores.json').write_text(json.dumps(summarize(runs), indent=2) + '\n')


if __name__ == '__main__':
    collect(*map(Path, sys.argv[1:]))
