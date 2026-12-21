#!/usr/bin/env python3
"""Generate linked-fact cases whose fixed decoy block sits at measured distances from the question.

Each case asks for a project's storage code, which needs two facts: the project's registry key
(T1) and that key's storage code (T2). Two decoy chains (A, B) have keys of their own and codes
that swap two adjacent digits of the target code. Their six sentences always appear in the same
order ``BLOCK_ORDER`` (T1 A1 B1 A2 T2 B2 in calibration round 4), with ``GAP`` filler sentences
between neighbours. The whole block moves as a unit: only the number of filler sentences after its
last item changes, so a case's
distance from the question is the one variable. Distances are measured with the pinned
``llama-tokenize`` from the start of T2 (the answer-bearing fact) to the end of the raw prompt.
Every case has the same number of filler sentences.

Development and held-out cases come from disjoint seeds, names, keys and codes:

    python3 make_linked_distance_cases.py --tokenizer /path/to/llama-tokenize --model /path/to/qwen.gguf

writes ``linked-distance-dev-cases.json``, ``linked-distance-heldout-cases.json`` and
``linked-distance-provenance.json``. Tokenizing loads only the model vocabulary.
"""
import argparse
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

from make_distance_cases import MAX_ANSWER_TOKENS, TEMPLATE_PREFIX_MAX, TEMPLATE_SUFFIX_MAX, Tokenizer
from run import CONTEXT, MODEL_SHA256, RUNTIME_COMMIT, make_prompt, sha256

HERE = Path(__file__).resolve().parent
GAP = 12            # filler sentences between neighbouring block items (calibration knob)
# Round 4 changes the target's ordinal position between the two halves of the block.
BLOCK_ORDER = ("T1", "A1", "B1", "A2", "T2", "B2")
SENTENCES = 126
RENDERED_LIMIT = 2280
# Bin rules on the raw distance from the start of T2: "near" places the last block item directly before the
# question (tail 0); the others pick the smallest tail whose distance reaches the limit.
BINS = [("near", "zero", 0), ("mid", "min", 750), ("far", "min", 1250)]
SPLITS = {"dev": {"seed": 4001, "per_bin": 4}, "heldout": {"seed": 4002, "per_bin": 24}}
# Excluded from generated names: project names already used by earlier linked-fact case files.
SYLLABLES = ["bar", "cel", "dor", "fen", "gal", "hol", "kir", "lum", "mar", "nor", "pel", "quin",
             "ros", "sel", "tor", "val", "wen", "zan", "ber", "cor", "dal", "fir", "gor", "lin"]


def item_tails(tail):
    """Filler-sentence tails for every block item, given the tail of the block's last item."""
    last = len(BLOCK_ORDER) - 1
    return {role: tail + (last - i) * GAP for i, role in enumerate(BLOCK_ORDER)}


def place(case, tail):
    tails = item_tails(tail)
    out = dict(case, fact_tail_sentences=[tails["T1"], tails["T2"]])
    out["distractors"] = [dict(d, tail_sentences=tails[d["role"]]) for d in case["distractors"]]
    return out


def distance_to(case, text, tokenize):
    """(raw prompt tokens, tokens from the start of ``text`` to the end of the raw prompt)."""
    prompt = make_prompt(case)
    marker = "\n" + text + "\n"
    if prompt.count(marker) != 1:
        raise ValueError(f"{case['id']}: {text!r} must appear exactly once")
    full = tokenize(prompt)
    prefix = tokenize(prompt[:prompt.index(marker) + 1])
    if full[:len(prefix)] != prefix:
        raise ValueError(f"{case['id']}: prefix tokens differ inside the full prompt")
    return len(full), len(full) - len(prefix)


def choose_tail(case, rule, limit, tokenize):
    if rule == "zero":
        return 0
    if rule != "min":
        raise ValueError(f"unknown rule {rule!r}")
    target = case["facts"][1][0]
    lo, hi = 0, case["sentences"] - (len(BLOCK_ORDER) - 1) * GAP
    distance = lambda tail: distance_to(place(case, tail), target, tokenize)[1]
    if hi < 0 or distance(hi) < limit:
        raise ValueError(f"{case['id']}: document too short for distance {limit}")
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (mid + 1, hi) if distance(mid) < limit else (lo, mid)
    return lo


def _names(rng, count, taken):
    names = []
    while len(names) < count:
        name = (rng.choice(SYLLABLES) + rng.choice(SYLLABLES)).capitalize()
        if name not in taken:
            taken.add(name)
            names.append(name)
    return names


def base_cases(split, taken_names, taken_codes, taken_keys):
    """Generate one split, reserving names and keys for later splits."""
    config = SPLITS[split]
    rng = random.Random(config["seed"])
    key_range = range(10, 100)
    allowed_keys = set(key_range) - taken_keys
    replacement_rng = random.Random(f"{config['seed']}:registry-keys")
    count = config["per_bin"] * len(BINS)
    names = _names(rng, 3 * count, taken_names)
    cases = []
    for i in range(count):
        while True:
            digits = rng.sample("123456789", 4)
            code = "".join(digits)
            if code not in taken_codes:
                break
        swaps = []
        while len(swaps) < 2:
            d = digits[:]
            a = rng.randrange(3)
            d[a], d[a + 1] = d[a + 1], d[a]
            swap = "".join(d)
            if swap != code and swap not in swaps:
                swaps.append(swap)
        taken_codes.update([code, *swaps])
        target, decoy_a, decoy_b = names[3 * i:3 * i + 3]
        keys = rng.sample(key_range, 3)
        if not allowed_keys.issuperset(keys):
            # Keep the original draws so key replacement does not change names or codes.
            conflicts = sum(key not in allowed_keys for key in keys)
            replacements = iter(replacement_rng.sample(sorted(allowed_keys.difference(keys)), conflicts))
            keys = [key if key in allowed_keys else next(replacements) for key in keys]
        taken_keys.update(keys)
        key, key_a, key_b = keys
        cases.append({
            "id": f"linked-{split}-{target.lower()}", "split": split, "bin": BINS[i % len(BINS)][0],
            "sentences": SENTENCES,
            "facts": [[f"Project {target} uses registry key R{key}.", f"R{key}"],
                      [f"Registry key R{key} has storage code {code}.", code]],
            "answers": [code],
            "distractors": [
                {"role": "A1", "text": f"Project {decoy_a} uses registry key R{key_a}."},
                {"role": "B1", "text": f"Project {decoy_b} uses registry key R{key_b}."},
                {"role": "A2", "text": f"Registry key R{key_a} has storage code {swaps[0]}."},
                {"role": "B2", "text": f"Registry key R{key_b} has storage code {swaps[1]}."}],
            "question": f"What is the storage code for Project {target}? Return only the code."})
    return cases


def all_base_cases(existing_names=()):
    names, codes, keys = set(existing_names), set(), set()
    return {split: base_cases(split, names, codes, keys) for split in SPLITS}


def generate(tokenize, existing_names=()):
    rules = {name: (rule, limit) for name, rule, limit in BINS}
    out = {}
    for split, cases in all_base_cases(existing_names).items():
        out[split] = []
        for case in cases:
            rule, limit = rules[case["bin"]]
            placed = place(case, choose_tail(case, rule, limit, tokenize))
            total, t2 = distance_to(placed, case["facts"][1][0], tokenize)
            _, t1 = distance_to(placed, case["facts"][0][0], tokenize)
            upper_bound = total + TEMPLATE_PREFIX_MAX + TEMPLATE_SUFFIX_MAX
            if upper_bound > RENDERED_LIMIT:
                raise ValueError(f"{case['id']}: prompt may exceed {RENDERED_LIMIT} rendered tokens")
            if upper_bound + MAX_ANSWER_TOKENS > CONTEXT:
                raise ValueError(f"{case['id']}: prompt does not fit the {CONTEXT}-cell context")
            placed.update(raw_prompt_tokens=total, raw_t2_distance_tokens=t2, raw_t1_distance_tokens=t1)
            out[split].append(placed)
    return out


def existing_project_names():
    """Project names in earlier committed linked-fact case files, kept out of the new sets."""
    names = set()
    for path in HERE.glob("*cases.json"):
        if path.name.startswith("linked-distance"):
            continue
        for case in json.loads(path.read_text()):
            for text in [f[0] for f in case["facts"]] + [d["text"] for d in case.get("distractors", [])]:
                words = text.split()
                if words[0] == "Project":
                    names.add(words[1])
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    binary = shutil.which(args.tokenizer)
    if not binary:
        parser.error("llama-tokenize not found")
    version = subprocess.check_output([binary, "--version"], text=True, stderr=subprocess.STDOUT).strip()
    if f"commit {RUNTIME_COMMIT}" not in version:
        parser.error(f"llama-tokenize must report commit {RUNTIME_COMMIT}")
    if sha256(args.model) != MODEL_SHA256:
        parser.error("model checksum does not match the pinned Qwen GGUF")
    out = generate(Tokenizer(binary, args.model), existing_project_names())
    provenance = {"generator": "make_linked_distance_cases.py", "gap": GAP, "sentences": SENTENCES,
                  "rendered_prompt_limit": RENDERED_LIMIT,
                  "bins": [{"name": n, "rule": r, "raw_t2_distance_limit": l} for n, r, l in BINS],
                  "splits": SPLITS, "block_order": list(BLOCK_ORDER),
                  "distance_definition": "tokens from the first token of T2 (or T1) to the end of the raw prompt, "
                                         "by prefix differencing; rendered distances are measured after a run",
                  "tokenizer_version": version, "tokenizer_sha256": sha256(binary), "model_sha256": MODEL_SHA256}
    for split, cases in out.items():
        path = HERE / f"linked-distance-{split}-cases.json"
        path.write_text(json.dumps(cases, indent=1) + "\n")
        provenance[f"{split}_cases_sha256"] = sha256(path)
    (HERE / "linked-distance-provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    print({split: len(cases) for split, cases in out.items()})


if __name__ == "__main__":
    sys.exit(main())
