import itertools
import json
from pathlib import Path
import re
import tempfile
import unittest

from analyze_linked_distance import collect, summarize_diagnostic
from linked_distance_diagnostic import SOURCE, diagnostic_cases
from run import make_prompt, sha256


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.cases = diagnostic_cases()

    def test_frozen_cases_and_rendered_links(self):
        frozen = Path(__file__).with_name("linked-distance-diagnostic-cases.json")
        self.assertEqual(frozen.read_text(), json.dumps(self.cases, indent=1) + "\n")
        self.assertEqual(len({c["id"] for c in self.cases}), 12)
        for base in json.loads(SOURCE.read_text())[:3]:
            group = [c for c in self.cases if c["bin"] == base["bin"]]
            self.assertEqual({(c["project_slot"], c["code_slot"]) for c in group},
                             set(itertools.product((1, 2), repeat=2)))
            original = make_prompt(base)
            # Mask just the two interventions. Everything else, including filler, must match.
            def mask(text):
                text = re.sub(r"^Project \w+ uses", "Project X uses", text, count=2, flags=re.M)
                return re.sub(r"^Registry key R\d+", "Registry key X", text, count=2, flags=re.M)

            for case in group:
                text = make_prompt(case)
                self.assertEqual(mask(text), mask(original))
                projects = re.findall(r"^Project (\w+) uses registry key (R\d+)", text, re.M)
                codes = re.findall(r"^Registry key (R\d+) has storage code (\d+)", text, re.M)
                self.assertEqual(len(set(dict(projects).values())), 3)
                self.assertEqual(set(dict(projects).values()), set(dict(codes)))
                self.assertEqual([v for k, v in codes], case["codes"])
                name = case["question"].split()[-5].rstrip("?")
                key = dict(projects)[name]
                self.assertEqual(projects[case["project_slot"] - 1], (name, key))
                self.assertEqual(codes[case["code_slot"] - 1], (key, case["answers"][0]))
                self.assertEqual(case["facts"][0][1], key)
                for fact, _ in case["facts"]:
                    self.assertIn(fact, text)

    def observations(self, predict):
        rows, raw = [], {}
        for c in self.cases:
            slot = predict(c)
            ok = slot == c["code_slot"]
            rows.append(dict(case=c["id"], bin=c["bin"], key_type="f16", answer=c["codes"][slot - 1],
                             correct=ok, expected=c["answers"], contains_expected=ok,
                             error_type="exact" if ok else "distractor",
                             prefill_tokens_per_second=60, rendered_prompt_tokens=2248))
            raw[c["id"] + "-f16.stderr"] = " 25.79 real 100.00 user 1.00 sys"
        return rows, raw

    def test_every_fixed_position_mapping_fails(self):
        for mapping in itertools.product((1, 2, 3), repeat=2):
            s = summarize_diagnostic(*self.observations(lambda c: mapping[c["project_slot"] - 1]))
            self.assertLessEqual(s["fp16_exact"], 6)
            self.assertFalse(s["shortcut_check"]["passed"])
            self.assertFalse(s["all_passed"])
            if mapping == (1, 2):
                self.assertTrue(s["gate_passed"])
                self.assertEqual(s["shortcut_check"]["answer_agreement"]["ordinal"], 12)

    def test_full_quartets_and_original_gates_are_required(self):
        for counts, passed in [([4, 3, 2], False), ([4, 4, 0], True), ([4, 4, 1], True), ([4, 4, 4], False)]:
            correct = iter(turn < n for turn in range(4) for n in counts)
            rows, raw = self.observations(lambda c: c["code_slot"] if next(correct) else 3)
            result = summarize_diagnostic(rows, raw)
            self.assertEqual(result["all_passed"], passed)
            self.assertFalse(result["screen_authorized"])
            for row in rows:
                row["prefill_tokens_per_second"] = 30
            self.assertFalse(summarize_diagnostic(rows, raw)["all_passed"])

    def test_captured_prompt_must_match_the_intervention(self):
        case = self.cases[0]
        row = self.observations(lambda c: c["code_slot"])[0][0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata.json").write_text(json.dumps({"status": "complete", "key_types": ["f16"]}))
            log = root / "log.txt"
            for variant in (case, self.cases[3]):
                text = make_prompt(variant)
                log.write_text(text)
                row.update(rendered_prompt_log=log.name, rendered_prompt_sha256=sha256(log),
                           prompt_tokens=len(text), decode_tokens_per_second=20, peak_rss_bytes=1)
                (root / "results.json").write_text(json.dumps([row]))
                if variant == case:
                    self.assertEqual(collect(root, [case], list, ["f16"])[2][0]["rendered_prompt_tokens"], len(text))
                else:
                    with self.assertRaisesRegex(ValueError, "frozen variant"):
                        collect(root, [case], list, ["f16"])

    def test_bad_records_fail_closed(self):
        rows, raw = self.observations(lambda c: c["code_slot"])
        with self.assertRaises(ValueError):
            summarize_diagnostic(rows[::-1], raw)
        rows[0]["answer"] = "wrong"
        with self.assertRaises(ValueError):
            summarize_diagnostic(rows, raw)
