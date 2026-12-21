#!/usr/bin/env python3
"""Continuous and categorical sensitivity metrics for stock cache screens.

Two pieces, neither of which runs a model:

* ``classify_answer`` assigns a recorded answer one error type using the case's target,
  intermediate (bridge) and distractor values. ``python3 sensitivity.py`` applies it to the
  archived screens and writes ``results/2026-12-21-error-types.json``; ``--check`` verifies
  that file is current.
* ``token_logprob``, ``sequence_logprob`` and ``margin`` combine teacher-forced token
  log-probabilities into ``logP(target) - max logP(distractor)``, with explicit bounds when
  top-N truncation hides a token. No collector feeds them yet, and no margin has been measured.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from run import _tokens, contains_expected, matches

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "2026-12-21-error-types.json"
# Archived screens and the case files they used; case checksums are verified against metadata.
SCREENS = [
    ("exploratory", "2026-12-20-exploratory.json", "cases.json"),
    ("repeat", "2026-12-20-repeat.json", "cases.json"),
    ("direct-distractors", "2026-12-20-direct-distractors.json", "direct-distractor-cases.json"),
    ("linked-facts", "2026-12-20-linked-facts.json", "challenging-cases.json"),
    ("balanced-linked", "2026-12-20-balanced-linked.json", "balanced-linked-cases.json"),
    ("heldout-linked", "2026-12-20-heldout-linked.json", "heldout-linked-cases.json"),
]
# Ordered from best to worst; summaries list every type even when its count is zero.
ERROR_TYPES = ("exact", "verbose_correct", "partial", "mixed", "distractor", "intermediate",
               "transposed_target", "other", "empty")
IDENTIFIER = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


def expected_answers(case):
    return case.get("answers", [fact[1] for fact in case["facts"]])


def candidate_values(case):
    """Return target, intermediate and distractor values for one case.

    Intermediate values are fact values that are not final answers (the bridge in a linked
    chain). A distractor may list ``values`` explicitly; otherwise every identifier in its
    text that contains a digit is a candidate, so a linked decoy contributes its bridge and
    its code. Natural-language distractors without such identifiers need explicit values.
    """
    target = expected_answers(case)
    targets = {tuple(_tokens(value)) for value in target}
    intermediate = [fact[1] for fact in case["facts"]
                    if tuple(_tokens(fact[1])) not in targets]
    distractors = []
    for distractor in case.get("distractors", []):
        values = distractor.get("values")
        if values is None:
            values = [token for token in IDENTIFIER.findall(distractor["text"])
                      if any(ch.isdigit() for ch in token)]
        if not isinstance(values, list) or not all(isinstance(v, str) and _tokens(v) for v in values):
            raise ValueError(f"{case['id']}: distractor values must be non-empty strings")
        distractors += [v for v in values if v not in distractors]
    for value in intermediate + distractors:
        if tuple(_tokens(value)) in targets:
            raise ValueError(f"{case['id']}: candidate {value!r} duplicates a target answer")
    return {"target": target, "intermediate": intermediate, "distractor": distractors}


def _compact(text):
    return "".join(_tokens(text))


def classify_answer(answer, case):
    """Classify one answer; return its type and which candidate values it contains.

    Types: ``exact`` (strict normalized match), ``verbose_correct`` (contains every target and
    nothing else listed), ``partial`` (some but not all of several targets, no other value),
    ``mixed`` (a target alongside an intermediate or distractor value), ``distractor``,
    ``intermediate``, ``transposed_target`` (same characters as a single target in a different
    order, not a listed value), ``other`` and ``empty``. Matching is whole normalized tokens,
    as in ``run.contains_expected``; it is not a semantic judge.
    """
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")
    values = candidate_values(case)
    hits = {role: [v for v in values[role] if contains_expected(answer, [v])]
            for role in ("target", "intermediate", "distractor")}
    wrong = hits["intermediate"] or hits["distractor"]
    if not _tokens(answer):
        kind = "empty"
    elif matches(answer, values["target"]):
        kind = "exact"
    elif contains_expected(answer, values["target"]):
        kind = "mixed" if wrong else "verbose_correct"
    elif hits["target"]:
        kind = "mixed" if wrong else "partial"
    elif hits["distractor"]:
        kind = "distractor"
    elif hits["intermediate"]:
        kind = "intermediate"
    elif (len(values["target"]) == 1 and len(_tokens(answer)) == len(_tokens(values["target"][0]))
          and sorted(_compact(answer)) == sorted(_compact(values["target"][0]))):
        kind = "transposed_target"
    else:
        kind = "other"
    return {"error_type": kind, "hits": hits}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify_screen(record, cases, cases_sha256=None):
    """Classify every result in one archived screen record and summarize paired transitions."""
    expected_hash = record["metadata"].get("cases_sha256")
    if cases_sha256 is not None and expected_hash != cases_sha256:
        raise ValueError("case file checksum does not match the archived run")
    by_id = {case["id"]: case for case in cases}
    rows = []
    for result in record["results"]:
        case = by_id.get(result["case"])
        if case is None:
            raise ValueError(f"unknown case {result['case']!r}")
        if result["expected"] != expected_answers(case):
            raise ValueError(f"{result['case']}: recorded expected answers differ from the case")
        rows.append({"case": result["case"], "key_type": result["key_type"],
                     "answer": result["answer"], **classify_answer(result["answer"], case)})
    modes = sorted({row["key_type"] for row in rows})
    counts = {mode: {kind: 0 for kind in ERROR_TYPES} for mode in modes}
    for row in rows:
        counts[row["key_type"]][row["error_type"]] += 1
    pairs = {}
    for row in rows:
        pairs.setdefault(row["case"], {})[row["key_type"]] = row
    changed = []
    for case_id, pair in pairs.items():
        if set(pair) != {"f16", "q8_0"}:
            raise ValueError(f"{case_id}: expected one f16 and one q8_0 result")
        f16, q8 = pair["f16"], pair["q8_0"]
        if f16["error_type"] != q8["error_type"] or _tokens(f16["answer"]) != _tokens(q8["answer"]):
            changed.append({"case": case_id, "f16": f16["error_type"], "q8_0": q8["error_type"],
                            "f16_answer": f16["answer"], "q8_0_answer": q8["answer"]})
    return {"counts": counts, "pairs": len(pairs), "changed_pairs": changed, "results": rows}


def build_report(root=HERE):
    screens = {}
    for name, results_file, cases_file in SCREENS:
        record = json.loads((root / "results" / results_file).read_text())
        cases_path = root / cases_file
        screens[name] = {"results_file": f"results/{results_file}", "cases_file": cases_file,
                         "cases_sha256": _sha256(cases_path),
                         **classify_screen(record, json.loads(cases_path.read_text()), _sha256(cases_path))}
    return {
        "purpose": "Offline error-type classification of archived stock FP16/Q8 key-cache answers.",
        "method": "sensitivity.classify_answer: normalized whole-token matching against case target, "
                  "intermediate and distractor values. Deterministic; no model was run.",
        "error_types": list(ERROR_TYPES),
        "limitations": [
            "Reclassifies existing single-run answers; it adds no new observations or statistical power.",
            "All screens use synthetic, repetitive filler. Only heldout-linked is held out; the rest are development data.",
            "Token matching is not a semantic judge; verbose answers are judged only by the values they contain.",
            "transposed_target means an unlisted character permutation of the target, not an identified cause.",
        ],
        "screens": screens,
    }


def render(report):
    return json.dumps(report, indent=1, ensure_ascii=False) + "\n"


# --- Log-probability margins -------------------------------------------------------------
# A value with bound "exact" is a measured log-probability. "upper" means the true value is at
# most the given number: the token was absent from a top-N list, so it is no more likely than
# the least likely listed token.


def token_logprob(top_logprobs, token_id):
    """Return (logprob, bound) for ``token_id`` from one ``top_logprobs`` list.

    The list shape follows the pinned llama-server README (entries with ``id`` and
    ``logprob``); it has not yet been checked against a captured response.
    """
    if not top_logprobs:
        raise ValueError("top_logprobs must be a non-empty list")
    values = []
    for entry in top_logprobs:
        logprob = entry.get("logprob")
        if not isinstance(entry.get("id"), int) or not isinstance(logprob, (int, float)) or logprob > 0:
            raise ValueError("each entry needs an integer id and a non-positive logprob")
        if entry["id"] == token_id:
            return float(logprob), "exact"
        values.append(float(logprob))
    return min(values), "upper"


def sequence_logprob(steps):
    """Sum teacher-forced token log-probabilities; any censored step makes the sum an upper bound."""
    if not steps:
        raise ValueError("a candidate needs at least one token")
    total, bound = 0.0, "exact"
    for value, step_bound in steps:
        if step_bound not in ("exact", "upper"):
            raise ValueError(f"unknown bound {step_bound!r}")
        if value > 0:
            raise ValueError("log-probabilities must be non-positive")
        total += value
        if step_bound == "upper":
            bound = "upper"
    return total, bound


def margin(target, distractors):
    """Return logP(target) - max logP(distractor) with its bound.

    ``target`` is a (logprob, bound) pair; ``distractors`` maps names to such pairs. The result's
    ``bound`` is ``exact``, ``lower`` (true margin is at least ``margin``), ``upper`` (at most) or
    ``unknown`` (``margin`` is None). Positive margins favour the target. ``competitor`` names the
    distractor with the highest listed value, which is the true maximum only when all are exact.
    """
    if not distractors:
        raise ValueError("at least one distractor is required")
    t_value, t_bound = target
    pairs = list(distractors.items())
    for _, (value, bound) in [("target", target)] + pairs:
        if bound not in ("exact", "upper") or value > 0:
            raise ValueError("candidates need a non-positive logprob and an exact or upper bound")
    competitor, (d_value, _) = max(pairs, key=lambda item: item[1][0])
    exact = [value for _, (value, bound) in pairs if bound == "exact"]
    all_exact = len(exact) == len(pairs)
    if t_bound == "exact" and all_exact:
        return {"margin": t_value - d_value, "bound": "exact", "competitor": competitor}
    if t_bound == "exact":
        # max distractor <= d_value, so the margin is at least t_value - d_value.
        return {"margin": t_value - d_value, "bound": "lower", "competitor": competitor}
    if exact:
        # target <= t_value and max distractor >= the best exact value.
        return {"margin": t_value - max(exact), "bound": "upper", "competitor": competitor}
    return {"margin": None, "bound": "unknown", "competitor": competitor}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Classify archived stock-screen answers by error type.")
    parser.add_argument("--check", action="store_true", help="fail if the committed record is stale")
    args = parser.parse_args(argv)
    text = render(build_report())
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != text:
            print(f"{OUTPUT.name} is stale; run python3 experiments/stock/sensitivity.py", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(text)
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
