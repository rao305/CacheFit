#!/usr/bin/env python3
"""Count tokens in prompts captured by the pinned llama-cli's prompt logger."""
import argparse
import ast
import json
from pathlib import Path
import subprocess

from run import MODEL_SHA256, RUNTIME_COMMIT, sha256


def count_tokens(output):
    """Count the tokens in exactly one llama-tokenize --ids list."""
    return len(parse_token_ids(output))


def parse_token_ids(output):
    """Parse exactly one llama-tokenize --ids list, rejecting ambiguous output."""
    lists = []
    for line in output.splitlines():
        if line.startswith('[') and line.endswith(']'):
            try:
                ids = ast.literal_eval(line)
            except (SyntaxError, ValueError) as error:
                raise ValueError('invalid token ID list') from error
            if not isinstance(ids, list) or not all(type(i) is int and i >= 0 for i in ids):
                raise ValueError('invalid token IDs')
            lists.append(ids)
    if len(lists) != 1:
        raise ValueError('expected exactly one token ID list')
    return lists[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--tokenizer', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='new output JSON file')
    parser.add_argument('prompts', nargs='+', type=Path, help='one rendered prompt log per case')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    if sha256(args.model) != MODEL_SHA256:
        parser.error('model checksum mismatch')
    version = subprocess.check_output([str(args.tokenizer), '--version'], text=True, stderr=subprocess.STDOUT).strip()
    if f'commit {RUNTIME_COMMIT}' not in version:
        parser.error('tokenizer commit mismatch')
    if len({p.name for p in args.prompts}) != len(args.prompts):
        parser.error('prompt log filenames must be unique')
    rows = []
    for path in args.prompts:
        with path.open('rb') as prompt:
            result = subprocess.run([str(args.tokenizer), '-m', str(args.model), '--offline', '--stdin', '--ids'],
                                    stdin=prompt, capture_output=True, text=True, check=True, timeout=120)
        rows.append({'prompt_log': path.name, 'prompt_sha256': sha256(path),
                     'prompt_tokens': count_tokens(result.stdout)})
    result = {'model_sha256': MODEL_SHA256, 'tokenizer_sha256': sha256(args.tokenizer),
              'tokenizer_version': version, 'tokenizer_options': ['--offline', '--stdin', '--ids'],
              'note': 'Counts captured rendered prompts; associate log filenames with cases separately.',
              'prompts': rows}
    with args.output.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
