#!/usr/bin/env python3
"""Analyze linked-fact distance runs with the rules frozen before any model run.

    python3 analyze_linked_distance.py RUN_DIR --cases CASES.json --tokenizer ... --model ... --output NEW.json

Diagnostic mode checks matched development variants and cannot authorize a screen.
Pilot mode (FP16-only development runs) checks exact score, median wall time and sustained budget. Screen mode (paired
held-out runs) applies the FP16 reliability gate, exact two-sided sign tests on discordant pairs
per bin with a Bonferroni threshold, and the frozen verdict wording. Rendered distances to T2 and
T1 are measured from the captured chat-templated prompts with the pinned tokenizer.
``python3 analyze_linked_distance.py --power`` prints the design's power table.
"""
import argparse
from fractions import Fraction
import json
from math import comb, isfinite
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys

from analyze_distance_screen import rendered_distance
from linked_distance_diagnostic import diagnostic_cases, shortcut_check
from make_distance_cases import Tokenizer
from make_linked_distance_cases import BINS, RENDERED_LIMIT, SPLITS
from run import MODEL_SHA256, RUNTIME_COMMIT, make_prompt, sha256
from sensitivity import ERROR_TYPES, classify_answer

SCREEN_SECONDS = 9900
OFFLINE_MAX_TOKENS = 2251  # round-4 maximum across both splits with the captured chat template
ALPHA = 0.05
BIN_ALPHA = ALPHA / len(BINS)     # Bonferroni over the three bins
PILOT_RANGE = (3, 9)              # FP16 development pilot must score 3..9 of 12
GATE_TOTAL = (18, 54)             # held-out FP16 must score 18..54 of 72
GATE_PER_BIN = (3, 21)            # and 3..21 of 24 in every bin


def sign_test(worse, better):
    """Exact two-sided binomial sign test on discordant counts (p = 1 when there are none)."""
    n = worse + better
    if worse < 0 or better < 0:
        raise ValueError("counts must be non-negative")
    if n == 0:
        return 1.0
    k = min(worse, better)
    tail = sum(comb(n, i) for i in range(k + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2 ** n)))


def power(n_pairs, p_fp16, flip_down, flip_up, alpha=BIN_ALPHA):
    """Probability that one bin shows a significant Q8 deficit.

    Each pair is independently FP16-correct with probability ``p_fp16``. Q8 loses an FP16-correct
    answer with probability ``flip_down`` and gains an FP16-wrong one with ``flip_up``. The result
    is exact enumeration over the multinomial of (Q8-only failures, Q8-only wins, concordant).
    """
    if not all(0 <= value <= 1 for value in (p_fp16, flip_down, flip_up)) or n_pairs < 0:
        raise ValueError("probabilities must be in [0, 1] and n_pairs non-negative")
    down, up = p_fp16 * flip_down, (1 - p_fp16) * flip_up
    total = 0.0
    for worse in range(n_pairs + 1):
        for better in range(n_pairs - worse + 1):
            if worse > better and sign_test(worse, better) < alpha:
                rest = n_pairs - worse - better
                total += (comb(n_pairs, worse) * comb(n_pairs - worse, better) *
                          down ** worse * up ** better * (1 - down - up) ** rest)
    return total


def power_table():
    n = SPLITS["heldout"]["per_bin"]
    return {f"flip_down={d}": round(power(n, 0.5, d, 0.05), 3) for d in (0.25, 0.5, 0.75, 1.0)}


def collect(run_dir, cases, tokenize, key_types):
    metadata = json.loads((run_dir / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError(f"run status is {metadata.get('status')!r}, not complete")
    if metadata.get("key_types") != list(key_types):
        raise ValueError("run cache modes do not match the analysis mode")
    results = json.loads((run_dir / "results.json").read_text())
    by_id = {case["id"]: case for case in cases}
    if len(results) != len(key_types) * len(cases) or {r["case"] for r in results} != set(by_id):
        raise ValueError("results do not cover every case in every mode")
    rows = []
    for result in results:
        case = by_id[result["case"]]
        log = run_dir / result["rendered_prompt_log"]
        if sha256(log) != result["rendered_prompt_sha256"]:
            raise ValueError(f"{result['case']}: rendered prompt checksum mismatch")
        text = log.read_text()
        if case.get("split") == "diagnostic" and make_prompt(case).rstrip("\n") not in text:
            raise ValueError("diagnostic prompt does not match the frozen variant")
        total, t2 = rendered_distance(text, case["facts"][1][0], tokenize)
        _, t1 = rendered_distance(text, case["facts"][0][0], tokenize)
        if total != result["prompt_tokens"]:
            raise ValueError(f"{result['case']}: rendered token count differs from the runner's")
        rows.append({"case": result["case"], "bin": case["bin"], "key_type": result["key_type"],
                     "answer": result["answer"], "expected": result["expected"],
                     "correct": result["correct"], "contains_expected": result["contains_expected"],
                     "error_type": classify_answer(result["answer"], case)["error_type"],
                     "rendered_t2_distance_tokens": t2, "rendered_t1_distance_tokens": t1,
                     "rendered_prompt_tokens": total, "rendered_prompt_sha256": result["rendered_prompt_sha256"],
                     "prefill_tokens_per_second": result["prefill_tokens_per_second"],
                     "decode_tokens_per_second": result["decode_tokens_per_second"],
                     "peak_rss_bytes": result["peak_rss_bytes"]})
    return metadata, results, rows


def _cells(rows, modes):
    cells = {name: {m: {"n": 0, "exact": 0, "contains": 0, "error_types": {k: 0 for k in ERROR_TYPES}}
                    for m in modes} for name, _, _ in BINS}
    for row in rows:
        cell = cells[row["bin"]][row["key_type"]]
        cell["n"] += 1
        cell["exact"] += row["correct"]
        cell["contains"] += row["contains_expected"]
        cell["error_types"][row["error_type"]] += 1
    return cells


def pilot_budget(rows, raw):
    """Use runner execution order for the last five prefill rates. Never sort by filename."""
    if len(rows) != 12 or len({r["case"] for r in rows}) != 12 or any(
            sum(r["bin"] == name for r in rows) != 4 for name, _, _ in BINS):
        raise ValueError("expected 12 unique development cases, four per bin")
    for row in rows:
        rate = row["prefill_tokens_per_second"]
        if not isinstance(rate, (int, float)) or not isfinite(rate) or rate <= 0:
            raise ValueError("invalid prefill rate")
        stderr = raw.get(f"{row['case']}-f16.stderr", "")
        times = re.findall(r"^ *([0-9.]+) +real +([0-9.]+) +user +([0-9.]+) +sys *$", stderr, re.M)
        if len(times) != 1:
            raise ValueError("expected one /usr/bin/time line per case")
        wall, user, system = map(float, times[0])
        if not all(map(isfinite, (wall, user, system))) or wall <= 0:
            raise ValueError("invalid /usr/bin/time values")
        row.update(wall_seconds=wall, user_seconds=user, system_seconds=system)

    pairs = len(BINS) * SPLITS["heldout"]["per_bin"]
    wall = median(r["wall_seconds"] for r in rows)
    tail = median(r["prefill_tokens_per_second"] for r in rows[-5:])
    f16 = min(45, tail)
    q8 = f16 * 33 / 45
    observed = max(r["rendered_prompt_tokens"] for r in rows)
    tokens = max(observed, OFFLINE_MAX_TOKENS)
    projected = pairs * (tokens / f16 + tokens / q8 + 6)
    return {"median_wall_seconds": wall, "median_projection_seconds": wall * 2 * pairs,
            "median_passed": wall * 2 * pairs <= SCREEN_SECONDS,
            "last_five_median_tps": tail, "assumed_f16_tps": f16, "assumed_q8_tps": q8,
            "max_rendered_tokens": observed, "planning_tokens": tokens,
            "sustained_projection_seconds": projected,
            "sustained_passed": tokens <= RENDERED_LIMIT and projected <= SCREEN_SECONDS}


def summarize_pilot(rows, raw):
    cells = _cells(rows, ["f16"])
    total = sum(c["f16"]["exact"] for c in cells.values())
    n = sum(c["f16"]["n"] for c in cells.values())
    lo, hi = PILOT_RANGE
    passed = lo <= total <= hi
    budget = pilot_budget(rows, raw)
    all_passed = passed and budget["median_passed"] and budget["sustained_passed"]
    verdict = (f"FP16 {total}/{n} (score pass={passed}), median budget pass={budget['median_passed']}, "
               f"sustained budget pass={budget['sustained_passed']}. "
               + ("Report for review before any screen." if all_passed else "Stop and escalate."))
    return {"bins": cells, "fp16_exact": total, "n": n, "pilot_range": list(PILOT_RANGE),
            "gate_passed": passed, "budget": budget, "all_passed": all_passed, "verdict": verdict}


def summarize_diagnostic(rows, raw):
    check = shortcut_check(rows)
    summary = summarize_pilot(rows, raw)
    summary["shortcut_check"] = check
    summary["all_passed"] = summary["all_passed"] and check["passed"]
    summary["screen_authorized"] = False
    summary["verdict"] = (f"FP16 {summary['fp16_exact']}/12, score pass={summary['gate_passed']}, "
                          f"median budget pass={summary['budget']['median_passed']}, "
                          f"sustained budget pass={summary['budget']['sustained_passed']}, "
                          f"shortcut check pass={check['passed']}. Stop for review. No held-out run.")
    return summary


def summarize_screen(rows):
    cells = _cells(rows, ["f16", "q8_0"])
    pairs = {}
    for row in rows:
        pairs.setdefault(row["case"], {})[row["key_type"]] = row
    discordant, per_bin = [], {name: {"q8_only_wrong": 0, "q8_only_right": 0} for name, _, _ in BINS}
    for case, pair in sorted(pairs.items()):
        if set(pair) != {"f16", "q8_0"}:
            raise ValueError(f"{case}: expected one result per cache mode")
        f16, q8 = pair["f16"], pair["q8_0"]
        if f16["correct"] != q8["correct"]:
            key = "q8_only_wrong" if f16["correct"] else "q8_only_right"
            per_bin[f16["bin"]][key] += 1
            discordant.append({"case": case, "bin": f16["bin"], "direction": key,
                               "f16_answer": f16["answer"], "q8_0_answer": q8["answer"],
                               "f16_error_type": f16["error_type"], "q8_0_error_type": q8["error_type"]})
    for counts in per_bin.values():
        counts["sign_test_p"] = sign_test(counts["q8_only_wrong"], counts["q8_only_right"])
        counts["q8_deficit_significant"] = (counts["q8_only_wrong"] > counts["q8_only_right"] and
                                            counts["sign_test_p"] < BIN_ALPHA)
    worse = sum(c["q8_only_wrong"] for c in per_bin.values())
    better = sum(c["q8_only_right"] for c in per_bin.values())
    overall_p = sign_test(worse, better)
    fp16 = {name: cells[name]["f16"]["exact"] for name in cells}
    gate = (GATE_TOTAL[0] <= sum(fp16.values()) <= GATE_TOTAL[1] and
            all(GATE_PER_BIN[0] <= v <= GATE_PER_BIN[1] for v in fp16.values()))
    significant = [name for name, c in per_bin.items() if c["q8_deficit_significant"]]
    if not gate:
        verdict = "FP16 reliability gate failed: no conclusion about distance dependence is drawn."
    elif significant and len(significant) < len(per_bin):
        verdict = (f"Q8-only failures significantly exceed the reverse in {', '.join(significant)} but not in every bin: "
                   "screening signal for a distance-dependent Q8 deficit in stock llama.cpp. "
                   "This says nothing about an FP16 window.")
    elif significant:
        verdict = "A significant Q8 deficit appears in every bin. The tests do not establish equal effects."
    else:
        verdict = ("No bin shows a significant Q8 deficit; this design cannot rule out effects below its power "
                   "(see the power note).")
    return {"bins": cells, "pairs": len(pairs), "discordant_by_bin": per_bin, "discordant_pairs": discordant,
            "overall": {"q8_only_wrong": worse, "q8_only_right": better, "sign_test_p": overall_p},
            "fp16_exact_by_bin": fp16, "gate": {"total": list(GATE_TOTAL), "per_bin": list(GATE_PER_BIN),
                                                "passed": gate},
            "bin_alpha": BIN_ALPHA, "significant_bins": significant, "verdict": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--mode", choices=["pilot", "screen", "diagnostic"])
    parser.add_argument("--tokenizer")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--note", default="")
    parser.add_argument("--power", action="store_true", help="print the frozen design's power table")
    args = parser.parse_args()
    if args.power:
        print(json.dumps(power_table(), indent=1))
        return 0
    if not all([args.run_dir, args.cases, args.mode, args.tokenizer, args.model, args.output]):
        parser.error("run_dir, --cases, --mode, --tokenizer, --model and --output are required")
    if args.output.exists():
        parser.error("output already exists")
    binary = shutil.which(args.tokenizer)
    if not binary:
        parser.error("llama-tokenize not found")
    version = subprocess.check_output([binary, "--version"], text=True, stderr=subprocess.STDOUT).strip()
    if f"commit {RUNTIME_COMMIT}" not in version or sha256(args.model) != MODEL_SHA256:
        parser.error("tokenizer commit or model checksum does not match the pins")
    cases = json.loads(args.cases.read_text())
    expected_split = {"pilot": "dev", "screen": "heldout", "diagnostic": "diagnostic"}[args.mode]
    if args.mode == "diagnostic" and cases != diagnostic_cases():
        parser.error("diagnostic cases differ from the frozen round-5 variants")
    if {c["split"] for c in cases} != {expected_split}:
        parser.error(f"{args.mode} mode requires {expected_split} cases only")
    modes = ["f16", "q8_0"] if args.mode == "screen" else ["f16"]
    metadata, results, rows = collect(args.run_dir, cases, Tokenizer(binary, args.model), modes)
    if metadata["cases_sha256"] != sha256(args.cases):
        parser.error("case file checksum differs from the run metadata")
    raw = {}
    for path in sorted(args.run_dir.glob("*.std*")):
        text = path.read_text()
        raw[path.name] = text if path.suffix == ".stderr" else {"sha256": sha256(path), "answer_tail": text[-400:]}
    if args.mode == "diagnostic":
        summary = summarize_diagnostic(rows, raw)
    elif args.mode == "pilot":
        summary = summarize_pilot(rows, raw)
    else:
        summary = summarize_screen(rows)
    record = {"purpose": f"Linked-fact distance {args.mode} (stock llama.cpp, no FP16 window).", "note": args.note,
              "metadata": metadata, "tokenizer_version": version, "tokenizer_sha256": sha256(binary),
              "summary": summary, "results": rows,
              "commands": {f"{r['case']}-{r['key_type']}": r["command"] for r in results}, "raw_files": raw}
    args.output.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(summary["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
