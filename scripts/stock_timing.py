"""Pinned macOS CPU timing. Run only on the designated idle Mac."""
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from build_pinned_llama import OPTIONS, REVISION, checked_source, checksum

MODEL = '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'
BENCH = '5392bd6a59a87358b1c7c1abf3097b5645ca22c4d132f36ad3769e5b2a4e21a5'
ORDER = ['f16', 'q8_0', 'q8_0', 'f16']
FLAGS = '-p 512 -n 64 -d 1024 -t 6 -b 512 -ub 512 -ngl 0 -fa on -ctv f16 -r 3 -o json'.split()


def read(*args):
    return subprocess.check_output(args, text=True).strip()


def guard():
    swaps = re.search(r'Swapouts:\s+(\d+)\.', read('vm_stat'))
    if not swaps or int(swaps[1]) or read('sysctl', '-n', 'kern.memorystatus_vm_pressure_level') != '1':
        raise RuntimeError('swapouts or memory pressure')


def measure(command):
    guard()
    start = time.monotonic()
    checks = 1
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        try:
            while True:
                try:
                    output, errors = proc.communicate(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    guard()
                    checks += 1
                    if time.monotonic() - start > 180:
                        raise TimeoutError('benchmark timeout')
            guard()
            if proc.returncode:
                raise RuntimeError(errors or proc.returncode)
            return dict(stdout=output, stderr=errors, checks=checks + 1)
        finally:
            if proc.poll() is None:
                proc.kill()


def parse(output, mode):
    rows = json.loads(output)
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError('expected two phases')
    rates = []
    for row, (prompt, gen) in zip(rows, [(512, 0), (0, 64)]):
        expected = dict(type_k=mode, type_v='f16', n_gpu_layers=0, n_threads=6,
                        n_batch=512, n_ubatch=512, n_depth=1024, n_prompt=prompt,
                        n_gen=gen, backends='BLAS', gpu_info='', build_commit=REVISION[:9], flash_attn=1)
        if any(row.get(k) != v for k, v in expected.items()):
            raise ValueError(row)
        ns = row['samples_ns']
        if len(ns) != 3 or any(type(n) is not int or n <= 0 for n in ns):
            raise ValueError('invalid samples')
        rates.append([(prompt + gen) * 1e9 / n for n in ns])
    return rates


def main(build, model, dest):
    guard()
    binary = build / 'bin/llama-bench'
    cache = dict(line.split('=', 1) for line in (build / 'CMakeCache.txt').read_text().splitlines()
                 if '=' in line and not line.startswith(('#', '/')))
    checked_source(Path(cache['CMAKE_HOME_DIRECTORY:INTERNAL']))
    settings = {k.split(':')[0]: v for k, v in cache.items()}
    for flag in OPTIONS:
        key, value = flag[2:].split('=')
        if settings[key] != value:
            raise ValueError(flag)
    if read('sysctl', '-n', 'hw.model') != 'Mac17,8' or checksum(binary) != BENCH or checksum(model) != MODEL:
        raise ValueError('machine or hash mismatch')
    dest.mkdir()
    for i, mode in enumerate(ORDER):
        result = measure([binary, '-m', model, *FLAGS, '-ctk', mode])
        (dest / f'{i}-{mode}.json').write_text(json.dumps(result, indent=2) + '\n')
        print(mode, parse(result['stdout'], mode), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
