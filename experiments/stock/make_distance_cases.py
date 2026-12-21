#!/usr/bin/env python3
"""Generate fixed-length direct-retrieval cases at measured token distances from the question.

The planned CacheFit FP16 recent window is 64 tokens (decision 0001). Each case places one
target fact with exactly ``tail`` filler sentences after it, choosing ``tail`` with the pinned
``llama-tokenize`` so that the target's distance from the end of the raw prompt falls into a
bin inside the window, just outside it, or far from it. Every case has the same number of filler
sentences, so position varies while length stays nearly constant. Two near-miss decoys travel with
the target, two and four filler sentences earlier, so their layout relative to the target is
the same in every bin.

    python3 make_distance_cases.py --tokenizer /path/to/llama-tokenize --model /path/to/qwen.gguf

writes ``distance-cases.json`` and ``distance-cases-provenance.json``. Tokenizing loads only
the model vocabulary; it does not run inference.
"""
import argparse
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

from count_logged_prompts import parse_token_ids
from run import CONTEXT, MODEL_SHA256, RUNTIME_COMMIT, make_prompt, sha256

HERE = Path(__file__).resolve().parent
SEED = 20261221
WINDOW = 64
SENTENCES = 440
DECOY_GAPS = (2, 4)  # decoys sit this many filler sentences before the target
REPLICATES = 4
# Rendering appends the chat-template suffix after the raw prompt: 4 or 5 tokens with the pinned
# Qwen template, depending on whether the trailing newline survives. Bins leave room for it.
TEMPLATE_SUFFIX_MAX = 5
TEMPLATE_PREFIX_MAX = 32  # system and user headers before the raw prompt: 24 tokens in the 2026-12-21 probe
MAX_ANSWER_TOKENS = 32  # the runner's -n
# (name, rule, limit) on raw distance: "max" picks the largest tail with distance <= limit,
# "min" the smallest tail with distance >= limit. "inside" keeps the whole target fact within
# a 64-token window for the first 8 generated tokens even after the template suffix.
BINS = [
    ("inside", "max", WINDOW - 8 - TEMPLATE_SUFFIX_MAX),
    ("outside-1.5w", "min", 96),
    ("outside-4w", "min", 4 * WINDOW),
    ("far-1k", "min", 1024),
    ("far-4k", "min", 4096),
    ("far-6k", "min", 6144),
]
TARGETS = ["Abalone", "Basalt", "Cobalt", "Damask", "Egret", "Falcon", "Garnet", "Heron",
           "Indigo", "Jasper", "Kiwi", "Lotus", "Mango", "Nectar", "Oriole", "Pewter",
           "Quill", "Raven", "Sorrel", "Topaz", "Umber", "Violet", "Walnut", "Yarrow"]
DECOYS = ["Acorn", "Bramble", "Clover", "Daisy", "Ermine", "Fennel", "Gorse", "Holly",
          "Ibis", "Jackal", "Kumquat", "Lupin", "Myrtle", "Nutmeg", "Otter", "Poppy",
          "Quince", "Rush", "Sable", "Thistle", "Urchin", "Vetch", "Wombat", "Yew",
          "Alpaca", "Bison", "Coral", "Dahlia", "Emu", "Fig", "Gecko", "Hyacinth",
          "Iguana", "Jaguar", "Koala", "Lemur", "Marten", "Newt", "Ocelot", "Panda",
          "Quokka", "Robin", "Salmon", "Tapir", "Unicorn", "Vole", "Walrus", "Yak"]


class Tokenizer:
    """Token IDs from the pinned llama-tokenize (vocabulary only, no inference)."""

    def __init__(self, binary, model):
        self.binary, self.model = binary, str(model)

    def __call__(self, text):
        result = subprocess.run([self.binary, "-m", self.model, "--offline", "--stdin", "--ids",
                                 "--log-disable"], input=text, capture_output=True, text=True,
                                check=True, timeout=120)
        return parse_token_ids(result.stdout)


def measure(case, tokenize):
    """Return (raw prompt tokens, tokens from the target fact's start to the prompt's end)."""
    prompt = make_prompt(case)
    fact = case["facts"][0][0]
    marker = "\n" + fact + "\n"
    if prompt.count(marker) != 1:
        raise ValueError(f"{case['id']}: target fact must appear exactly once")
    full = tokenize(prompt)
    prefix = tokenize(prompt[:prompt.index(marker) + 1])
    # Differencing is only meaningful if the prefix tokenizes identically inside the prompt.
    if full[:len(prefix)] != prefix:
        raise ValueError(f"{case['id']}: prefix tokens differ inside the full prompt")
    return len(full), len(full) - len(prefix)


def with_tail(case, tail):
    out = dict(case, fact_tail_sentences=[tail])
    out["distractors"] = [dict(d, tail_sentences=tail + gap)
                          for d, gap in zip(case["distractors"], DECOY_GAPS)]
    return out


def choose_tail(case, rule, limit, tokenize):
    """Binary-search the tail sentence count meeting a bin rule; distance grows with tail."""
    lo, hi = 0, case["sentences"] - max(DECOY_GAPS)
    distance = lambda tail: measure(with_tail(case, tail), tokenize)[1]
    if rule == "min":
        if distance(hi) < limit:
            raise ValueError(f"{case['id']}: document too short for distance {limit}")
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (mid + 1, hi) if distance(mid) < limit else (lo, mid)
        return lo
    if rule == "max":
        if distance(0) > limit:
            raise ValueError(f"{case['id']}: target fact alone exceeds distance {limit}")
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if distance(mid) <= limit else (lo, mid - 1)
        return lo
    raise ValueError(f"unknown rule {rule!r}")


def base_cases(rng=None, sentences=SENTENCES):
    """Deterministic case content before tails are chosen: one per (bin, replicate)."""
    rng = rng or random.Random(SEED)
    cases = []
    for index, target in enumerate(TARGETS[:len(BINS) * REPLICATES]):
        bin_name = BINS[index % len(BINS)][0]
        digits = rng.sample("123456789", 4)
        code = "".join(digits)
        swaps = set()
        while len(swaps) < 2:
            d = digits[:]
            a = rng.randrange(3)
            d[a], d[a + 1] = d[a + 1], d[a]
            swaps.add("".join(d))
        decoys = [{"text": f"The {name} archive has reference code {value}."}
                  for name, value in zip(DECOYS[2 * index:2 * index + 2], sorted(swaps))]
        cases.append({"id": f"distance-{target.lower()}", "bin": bin_name, "sentences": sentences,
                      "facts": [[f"The {target} archive has reference code {code}.", code]],
                      "distractors": decoys,
                      "question": f"What is the reference code for the {target} archive? Return only the code."})
    return cases


def generate(tokenize, sentences=SENTENCES):
    rules = {name: (rule, limit) for name, rule, limit in BINS}
    out = []
    for case in base_cases(sentences=sentences):
        rule, limit = rules[case["bin"]]
        placed = with_tail(case, choose_tail(case, rule, limit, tokenize))
        total, distance = measure(placed, tokenize)
        if total + TEMPLATE_PREFIX_MAX + TEMPLATE_SUFFIX_MAX + MAX_ANSWER_TOKENS > CONTEXT:
            raise ValueError(f"{case['id']}: prompt does not fit the {CONTEXT}-cell context")
        placed.update(raw_prompt_tokens=total, raw_distance_tokens=distance)
        out.append(placed)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "distance-cases.json")
    args = parser.parse_args()
    binary = shutil.which(args.tokenizer)
    if not binary:
        parser.error("llama-tokenize not found")
    version = subprocess.check_output([binary, "--version"], text=True, stderr=subprocess.STDOUT).strip()
    if f"commit {RUNTIME_COMMIT}" not in version:
        parser.error(f"llama-tokenize must report commit {RUNTIME_COMMIT}")
    if sha256(args.model) != MODEL_SHA256:
        parser.error("model checksum does not match the pinned Qwen GGUF")
    cases = generate(Tokenizer(binary, args.model))
    args.output.write_text(json.dumps(cases, indent=1) + "\n")
    provenance = {
        "generator": "make_distance_cases.py", "seed": SEED, "window": WINDOW,
        "sentences": SENTENCES, "decoy_gaps": list(DECOY_GAPS), "replicates": REPLICATES,
        "bins": [{"name": n, "rule": r, "raw_distance_limit": l} for n, r, l in BINS],
        "template_prefix_max_tokens": TEMPLATE_PREFIX_MAX, "template_suffix_max_tokens": TEMPLATE_SUFFIX_MAX,
        "distance_definition": "tokens from the first token of the target fact to the end of the raw prompt "
                               "(make_prompt output, before chat templating), by prefix differencing",
        "tokenizer_version": version, "tokenizer_sha256": sha256(binary), "model_sha256": MODEL_SHA256,
        "cases_sha256": sha256(args.output),
    }
    args.output.with_name(args.output.stem + "-provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    print(f"Wrote {len(cases)} cases to {args.output}")


if __name__ == "__main__":
    sys.exit(main())
