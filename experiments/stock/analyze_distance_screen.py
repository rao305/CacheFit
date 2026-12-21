#!/usr/bin/env python3
"""Summarize a paired FP16/Q8 run on distance-cases.json against the frozen screening rules.

    python3 analyze_distance_screen.py RUN_DIR --tokenizer /path/to/llama-tokenize \
        --model /path/to/qwen.gguf --output results/NEW.json

RUN_DIR is a complete ``run.py --cases distance-cases.json --tokenizer ...`` output directory.
For every result, the tool measures the target fact's **rendered** distance: the tokens from the
fact's first token to the end of the captured chat-templated prompt, by prefix differencing with
the pinned tokenizer. It classifies answers with ``sensitivity.classify_answer`` and applies the
rules committed with the cases before any run. Tokenizing loads only the vocabulary.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from make_distance_cases import BINS, REPLICATES, WINDOW, Tokenizer
from run import MODEL_SHA256, RUNTIME_COMMIT, sha256
from sensitivity import ERROR_TYPES, classify_answer

HERE = Path(__file__).resolve().parent
MODES = ("f16", "q8_0")
GENERATED_MARGIN = 8  # the inside bin keeps the fact in the window for 8 generated tokens


def rendered_distance(text, fact, tokenize):
    """Return (rendered prompt tokens, tokens from the fact's start to the end)."""
    if text.count(fact) != 1:
        raise ValueError("target fact must appear exactly once in the rendered prompt")
    full = tokenize(text)
    prefix = tokenize(text[:text.index(fact)])
    if full[:len(prefix)] != prefix:
        raise ValueError("prefix tokens differ inside the rendered prompt")
    return len(full), len(full) - len(prefix)


def summarize(rows):
    """Per-bin counts, discordant pairs and the frozen-rule verdicts."""
    bins = {name: {mode: {"n": 0, "exact": 0, "contains": 0,
                          "error_types": {kind: 0 for kind in ERROR_TYPES}} for mode in MODES}
            for name, _, _ in BINS}
    pairs = {}
    for row in rows:
        cell = bins[row["bin"]][row["key_type"]]
        cell["n"] += 1
        cell["exact"] += row["correct"]
        cell["contains"] += row["contains_expected"]
        cell["error_types"][row["error_type"]] += 1
        pairs.setdefault(row["case"], {})[row["key_type"]] = row
    discordant = []
    for case, pair in pairs.items():
        if set(pair) != set(MODES):
            raise ValueError(f"{case}: expected one result per cache mode")
        if pair["f16"]["correct"] != pair["q8_0"]["correct"]:
            discordant.append({"case": case, "bin": pair["f16"]["bin"],
                               "direction": "fp16_only_correct" if pair["f16"]["correct"] else "q8_only_correct",
                               "f16_answer": pair["f16"]["answer"], "q8_0_answer": pair["q8_0"]["answer"]})
    totals = {mode: sum(bins[name][mode]["exact"] for name in bins) for mode in MODES}
    n = len(pairs)
    q8_failure_bins = sorted({d["bin"] for d in discordant if d["direction"] == "fp16_only_correct"})
    ceiling = all(totals[mode] >= n - 1 for mode in MODES)
    if ceiling:
        verdict = ("Both modes scored at least {}/{}: no distance-dependent Q8 error at this task difficulty. "
                   "This is not evidence for or against an FP16 window.").format(n - 1, n)
    elif not q8_failure_bins:
        verdict = "No FP16-correct, Q8-wrong pair; below ceiling, so failures are shared or favour Q8."
    else:
        verdict = ("Q8-only failures in bins {}. With four cases per bin no difference is established; "
                   "a concentrated pattern would justify only a larger held-out test.").format(", ".join(q8_failure_bins))
    return {"bins": bins, "totals": totals, "pairs": n, "discordant_pairs": discordant,
            "q8_only_failure_bins": q8_failure_bins, "ceiling_reached": ceiling, "verdict": verdict}


def analyze(run_dir, cases, tokenize):
    metadata = json.loads((run_dir / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError(f"run status is {metadata.get('status')!r}, not complete")
    results = json.loads((run_dir / "results.json").read_text())
    by_id = {case["id"]: case for case in cases}
    if len(results) != 2 * len(cases) or {r["case"] for r in results} != set(by_id):
        raise ValueError("results do not cover every case in both modes")
    rows = []
    for result in results:
        case = by_id[result["case"]]
        log = run_dir / result["rendered_prompt_log"]
        if sha256(log) != result["rendered_prompt_sha256"]:
            raise ValueError(f"{result['case']}: rendered prompt checksum mismatch")
        total, distance = rendered_distance(log.read_text(), case["facts"][0][0], tokenize)
        if total != result["prompt_tokens"]:
            raise ValueError(f"{result['case']}: rendered token count differs from the runner's")
        rows.append({
            "case": result["case"], "bin": case["bin"], "key_type": result["key_type"],
            "answer": result["answer"], "expected": result["expected"], "correct": result["correct"],
            "contains_expected": result["contains_expected"],
            "error_type": classify_answer(result["answer"], case)["error_type"],
            "raw_distance_tokens": case["raw_distance_tokens"], "rendered_distance_tokens": distance,
            "rendered_prompt_tokens": total, "rendered_prompt_sha256": result["rendered_prompt_sha256"],
            "inside_window_first_token": distance <= WINDOW,
            "inside_window_for_8_tokens": distance <= WINDOW - GENERATED_MARGIN,
            "prefill_tokens_per_second": result["prefill_tokens_per_second"],
            "decode_tokens_per_second": result["decode_tokens_per_second"],
            "peak_rss_bytes": result["peak_rss_bytes"],
        })
    return metadata, results, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cases", type=Path, default=HERE / "distance-cases.json")
    parser.add_argument("--output", required=True, type=Path, help="new JSON record")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    binary = shutil.which(args.tokenizer)
    if not binary:
        parser.error("llama-tokenize not found")
    version = subprocess.check_output([binary, "--version"], text=True, stderr=subprocess.STDOUT).strip()
    if f"commit {RUNTIME_COMMIT}" not in version or sha256(args.model) != MODEL_SHA256:
        parser.error("tokenizer commit or model checksum does not match the pins")
    cases = json.loads(args.cases.read_text())
    metadata, results, rows = analyze(args.run_dir, cases, Tokenizer(binary, args.model))
    if metadata["cases_sha256"] != sha256(args.cases):
        parser.error("case file checksum differs from the run metadata")
    raw = {}
    for path in sorted(args.run_dir.glob("*.std*")):
        text = path.read_text()
        # stdout repeats a prompt preview; keep stderr (timing, RSS) verbatim and checksum stdout.
        raw[path.name] = text if path.suffix == ".stderr" else {"sha256": hashlib.sha256(text.encode()).hexdigest(),
                                                               "answer_tail": text[-400:]}
    commands = {f"{r['case']}-{r['key_type']}": r["command"] for r in results}
    record = {"purpose": "Paired stock FP16/Q8 key-cache screen on window-distance development cases.",
              "note": args.note, "metadata": metadata, "tokenizer_version": version,
              "tokenizer_sha256": sha256(binary), "summary": summarize(rows), "results": rows,
              "commands": commands, "raw_files": raw}
    args.output.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    sys.exit(main())
