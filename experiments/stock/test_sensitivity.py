import copy
import json
import math
import unittest
from pathlib import Path

import sensitivity
from sensitivity import (candidate_values, classify_answer, classify_screen, margin,
                         sequence_logprob, token_logprob)

LINKED = {"id": "linked", "facts": [["Project Orchid uses registry key R38.", "R38"],
                                    ["Registry key R38 has storage code 2934.", "2934"]],
          "answers": ["2934"],
          "distractors": [{"position": 0.2, "text": "Project Ivy uses registry key R82."},
                          {"position": 0.7, "text": "Registry key R82 has storage code 2394."}]}
MULTI = {"id": "multi", "facts": [["Iona Reed leads.", "Iona Reed"], ["Ship is Blue Kestrel.", "Blue Kestrel"]]}


class CandidateTests(unittest.TestCase):
    def test_linked_case_roles(self):
        self.assertEqual(candidate_values(LINKED),
                         {"target": ["2934"], "intermediate": ["R38"], "distractor": ["R82", "2394"]})

    def test_explicit_distractor_values_and_no_distractors(self):
        case = {"id": "c", "facts": [["Ship is Silver Heron.", "Silver Heron"]],
                "distractors": [{"text": "Ship is Grey Heron.", "values": ["Grey Heron"]}]}
        self.assertEqual(candidate_values(case)["distractor"], ["Grey Heron"])
        self.assertEqual(candidate_values(MULTI),
                         {"target": ["Iona Reed", "Blue Kestrel"], "intermediate": [], "distractor": []})

    def test_rejects_bad_or_colliding_values(self):
        bad = copy.deepcopy(LINKED)
        bad["distractors"][0]["values"] = ["!!"]
        with self.assertRaises(ValueError):
            candidate_values(bad)
        clash = copy.deepcopy(LINKED)
        clash["distractors"].append({"text": "Another code 2934."})
        with self.assertRaises(ValueError):
            candidate_values(clash)

    def test_all_committed_case_files_have_valid_candidates(self):
        for path in Path(__file__).parent.glob("*cases.json"):
            for case in json.loads(path.read_text()):
                values = candidate_values(case)
                if case.get("distractors"):
                    self.assertTrue(values["distractor"], f"{path.name}:{case['id']}")


class ClassifyTests(unittest.TestCase):
    def kind(self, answer, case=LINKED):
        return classify_answer(answer, case)["error_type"]

    def test_every_category(self):
        self.assertEqual(self.kind("2934."), "exact")
        self.assertEqual(self.kind("The storage code is 2934"), "verbose_correct")
        self.assertEqual(self.kind("2934 or 2394"), "mixed")
        self.assertEqual(self.kind("R38 then 2934"), "mixed")
        self.assertEqual(self.kind("2394"), "distractor")
        self.assertEqual(self.kind("R82"), "distractor")
        self.assertEqual(self.kind("R38"), "intermediate")
        self.assertEqual(self.kind("9432"), "transposed_target")
        self.assertEqual(self.kind("1403"), "other")
        self.assertEqual(self.kind("  ...  "), "empty")
        self.assertEqual(self.kind("Iona Reed", MULTI), "partial")
        self.assertEqual(self.kind("Iona Reed, Blue Kestrel", MULTI), "exact")

    def test_whole_token_matching(self):
        # 29345 contains 2934 as a substring but not as a token.
        self.assertEqual(self.kind("29345"), "other")
        self.assertEqual(classify_answer("2394", LINKED)["hits"],
                         {"target": [], "intermediate": [], "distractor": ["2394"]})

    def test_transposition_requires_single_target_and_same_length(self):
        self.assertEqual(self.kind("9 4 3 2"), "other")
        self.assertEqual(self.kind("Kestrel Blue Reed Iona", MULTI), "other")  # never transposed_target

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            classify_answer(None, LINKED)


class ScreenTests(unittest.TestCase):
    def record(self, answers):
        return {"metadata": {"cases_sha256": "abc"},
                "results": [{"case": "linked", "key_type": mode, "answer": answer, "expected": ["2934"]}
                            for mode, answer in answers]}

    def test_counts_and_changed_pairs(self):
        out = classify_screen(self.record([("f16", "2394"), ("q8_0", "2934")]), [LINKED], "abc")
        self.assertEqual(out["counts"]["f16"]["distractor"], 1)
        self.assertEqual(out["counts"]["q8_0"]["exact"], 1)
        self.assertEqual(out["changed_pairs"][0]["f16"], "distractor")
        same = classify_screen(self.record([("f16", "R38"), ("q8_0", "R38")]), [LINKED])
        self.assertEqual(same["changed_pairs"], [])

    def test_same_type_different_answer_is_reported(self):
        out = classify_screen(self.record([("f16", "R82"), ("q8_0", "2394")]), [LINKED])
        self.assertEqual(len(out["changed_pairs"]), 1)

    def test_rejects_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            classify_screen(self.record([("f16", "1"), ("q8_0", "1")]), [LINKED], "other")
        with self.assertRaises(ValueError):
            classify_screen(self.record([("f16", "1")]), [LINKED])
        with self.assertRaises(ValueError):
            classify_screen(self.record([("f16", "1"), ("q8_0", "1")]), [dict(LINKED, id="x")])
        wrong = self.record([("f16", "1"), ("q8_0", "1")])
        wrong["results"][0]["expected"] = ["0000"]
        with self.assertRaises(ValueError):
            classify_screen(wrong, [LINKED])

    def test_committed_record_is_current(self):
        self.assertEqual(sensitivity.main(["--check"]), 0)

    def test_archived_balanced_failures(self):
        counts = sensitivity.build_report()["screens"]["balanced-linked"]["counts"]["f16"]
        self.assertEqual((counts["exact"], counts["distractor"], counts["intermediate"], counts["other"]),
                         (7, 6, 2, 1))


class MarginTests(unittest.TestCase):
    TOP = [{"id": 10, "logprob": -0.1}, {"id": 11, "logprob": -2.5}, {"id": 12, "logprob": -4.0}]

    def test_token_logprob_exact_and_censored(self):
        self.assertEqual(token_logprob(self.TOP, 11), (-2.5, "exact"))
        self.assertEqual(token_logprob(self.TOP, 99), (-4.0, "upper"))

    def test_token_logprob_rejects_bad_lists(self):
        for top in ([], [{"id": 1}], [{"id": "1", "logprob": -1}], [{"id": 1, "logprob": 0.5}]):
            with self.assertRaises(ValueError):
                token_logprob(top, 1)

    def test_sequence_logprob(self):
        self.assertEqual(sequence_logprob([(-0.1, "exact"), (-2.0, "exact")]), (-2.1, "exact"))
        total, bound = sequence_logprob([(-0.1, "exact"), (-4.0, "upper")])
        self.assertTrue(math.isclose(total, -4.1))
        self.assertEqual(bound, "upper")
        for steps in ([], [(-1.0, "lower")], [(0.2, "exact")]):
            with self.assertRaises(ValueError):
                sequence_logprob(steps)

    def test_margin_bounds(self):
        exact = margin((-0.5, "exact"), {"a": (-2.0, "exact"), "b": (-1.5, "exact")})
        self.assertEqual(exact, {"margin": 1.0, "bound": "exact", "competitor": "b"})
        lower = margin((-0.5, "exact"), {"a": (-6.0, "upper")})
        self.assertEqual((lower["margin"], lower["bound"]), (5.5, "lower"))
        upper = margin((-6.0, "upper"), {"a": (-1.0, "exact"), "b": (-7.0, "upper")})
        self.assertEqual((upper["margin"], upper["bound"]), (-5.0, "upper"))
        unknown = margin((-6.0, "upper"), {"a": (-7.0, "upper")})
        self.assertEqual((unknown["margin"], unknown["bound"]), (None, "unknown"))
        negative = margin((-3.0, "exact"), {"a": (-0.2, "exact")})
        self.assertTrue(math.isclose(negative["margin"], -2.8))

    def test_margin_rejects_invalid(self):
        with self.assertRaises(ValueError):
            margin((-1.0, "exact"), {})
        with self.assertRaises(ValueError):
            margin((-1.0, "lower"), {"a": (-1.0, "exact")})
        with self.assertRaises(ValueError):
            margin((-1.0, "exact"), {"a": (1.0, "exact")})


if __name__ == "__main__":
    unittest.main()
