#!/usr/bin/env python3
"""Build a local CPU-only llama.cpp toolchain from a clean, pinned checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

REVISION = '1579b02545274244eb159d204218d8dfab37baf0'
OPTIONS = ['-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=OFF', '-DGGML_METAL=OFF',
           '-DGGML_CUDA=OFF', '-DGGML_VULKAN=OFF', '-DGGML_OPENMP=OFF',
           '-DGGML_OPENMP_FETCH=OFF', '-DLLAMA_OPENSSL=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF',
           '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF',
           '-DLLAMA_CONNECT=OFF', '-DLLAMA_LLGUIDANCE=OFF']
TARGETS = ['llama-cli', 'llama-tokenize', 'llama-perplexity']


def checked_source(path):
    revision = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(path), 'status', '--porcelain', '--untracked-files=all'], text=True)
    if revision != REVISION or dirty:
        raise ValueError('source checkout must be clean and at the exact pinned revision')
    return revision


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='clean official llama.cpp checkout')
    parser.add_argument('build', type=Path, help='new build directory')
    args = parser.parse_args()
    source = args.source.resolve()
    build = args.build.resolve()
    if build.exists():
        parser.error('build directory already exists')
    if source == build or source in build.parents:
        parser.error('build directory must be outside the source checkout')
    try:
        checked_source(source)
    except (ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    configure = ['cmake', '-S', str(source), '-B', str(build), *OPTIONS]
    compile_cmd = ['cmake', '--build', str(build), '--target', *TARGETS, '-j', '2']
    subprocess.run(configure, check=True)
    subprocess.run(compile_cmd, check=True)
    binaries = {}
    for target in TARGETS:
        binary = build / 'bin' / target
        binaries[target] = {'sha256': checksum(binary),
                            'version': subprocess.check_output([str(binary), '--version'], text=True, stderr=subprocess.STDOUT).strip()}
    record = {'source_revision': REVISION, 'cmake_options': OPTIONS, 'targets': TARGETS,
              'compiler': subprocess.check_output(['cc', '--version'], text=True).splitlines()[0],
              'cmake_version': subprocess.check_output(['cmake', '--version'], text=True).splitlines()[0],
              'binaries': binaries,
              'note': 'Native CPU tuning and system frameworks are environment-dependent; preserve CMakeCache.txt and inspect linked libraries.'}
    (build / 'cachefit-build-provenance.json').write_text(json.dumps(record, indent=2) + '\n')
    print('Build provenance written to', build / 'cachefit-build-provenance.json')


if __name__ == '__main__':
    main()
