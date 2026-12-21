"""Build the round-5 FP16 development diagnostic from frozen round-4 inputs.

Run this file to print the JSON fixture. No tokenizer or model is needed to
permute the existing facts. Validate distances separately with the pinned vocabulary.
"""
import json
from pathlib import Path

from run import FILLER, matches, sha256

SOURCE = Path(__file__).with_name("linked-distance-dev-cases.json")
SOURCE_SHA256 = "5f1a519f79f1be25d063781d1d0f01bd1341a53c161d8f6563bebf14fc6d3227"


def variant(base, project, code):
    """Zero-based position of the queried project and its code in the first two slots."""
    a1, b1, a2, b2 = base["distractors"]
    t1, t2 = base["facts"]
    keys = [t1[1], a1["text"].split()[-1].rstrip(".")]
    codes = [a2["text"].split()[-1].rstrip("."), t2[1], b2["text"].split()[-1].rstrip(".")]
    target, decoy = keys[project], keys[1 - project]
    project_tails = [base["fact_tail_sentences"][0], a1["tail_sentences"]]
    code_tails = [a2["tail_sentences"], base["fact_tail_sentences"][1]]
    # run.make_prompt rotates filler using the case ID. Undo the new suffix's rotation.
    suffix = f"-p{project + 1}c{code + 1}"
    shift = sum(suffix.encode()) % len(FILLER)
    return {
        "id": base["id"] + suffix, "split": "diagnostic", "bin": base["bin"],
        "sentences": base["sentences"], "filler": FILLER[-shift:] + FILLER[:-shift],
        "project_slot": project + 1, "code_slot": code + 1, "codes": codes,
        "facts": [[t1[0].replace(keys[0], target), target],
                  [f"Registry key {target} has storage code {codes[code]}.", codes[code]]],
        "fact_tail_sentences": [project_tails[project], code_tails[code]],
        "answers": [codes[code]], "question": base["question"],
        "distractors": [
            dict(a1, text=a1["text"].replace(keys[1], decoy), tail_sentences=project_tails[1 - project]),
            b1,
            dict(a2, text=f"Registry key {decoy} has storage code {codes[1 - code]}.",
                 tail_sentences=code_tails[1 - code]),
            b2],
    }


def diagnostic_cases():
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("round-4 development fixture changed")
    bases = json.loads(SOURCE.read_text())[:3]  # first source in each bin, no outcome selection
    cells = [(0, 0), (0, 1), (1, 1), (1, 0)]
    return [variant(base, *cells[(turn + index) % 4])
            for turn in range(4) for index, base in enumerate(bases)]


def shortcut_check(rows):
    cases = diagnostic_cases()
    if [r["case"] for r in rows] != [c["id"] for c in cases]:
        raise ValueError("expected the 12 diagnostic cases in frozen order")
    counts = {}
    for row, case in zip(rows, cases):
        correct = matches(row["answer"], case["answers"])
        if (row["key_type"] != "f16" or row["bin"] != case["bin"] or row["expected"] != case["answers"]
                or correct != row["correct"]):
            raise ValueError("diagnostic result differs from the frozen case or exact score")
        slot = next((i for i, code in enumerate(case["codes"], 1) if matches(row["answer"], [code])), None)
        row.update(project_slot=case["project_slot"], code_slot=case["code_slot"], selected_slot=slot)
        counts[case["bin"]] = counts.get(case["bin"], 0) + correct
    complete = [name for name, n in counts.items() if n == 4]
    agreement = {rule: sum(r["selected_slot"] == predict(r) for r in rows)
                 for rule, predict in (("first", lambda r: 1), ("middle", lambda r: 2),
                                       ("last", lambda r: 3), ("ordinal", lambda r: r["project_slot"]))}
    return {"position_only_max": 6, "answer_agreement": agreement, "complete_bins": complete,
            "passed": len(complete) >= 2}


if __name__ == "__main__":
    print(json.dumps(diagnostic_cases(), indent=1))
