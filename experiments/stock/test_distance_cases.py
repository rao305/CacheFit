import hashlib
import json
import unittest
from pathlib import Path

import make_distance_cases as mdc
from run import make_prompt

HERE = Path(__file__).parent


def words(text):
    """Fake tokenizer: one token per whitespace-separated word."""
    return [sum(word.encode()) for word in text.split()]


def tail_case(**extra):
    case = {"id": "tail", "sentences": 6, "facts": [["TARGET.", "x"]], "fact_tail_sentences": [2],
            "distractors": [{"text": "DECOY.", "tail_sentences": 4}], "question": "Which?"}
    case.update(extra)
    return case


class TailPlacementTests(unittest.TestCase):
    def body(self, case):
        return make_prompt(case).split("DOCUMENT:\n")[1].split("\nQUESTION:")[0].split("\n")

    def test_exact_filler_count_after_items(self):
        lines = self.body(tail_case())
        self.assertEqual(len(lines), 8)
        self.assertEqual(len(lines) - 1 - lines.index("TARGET."), 2)
        self.assertEqual(len(lines) - 1 - lines.index("DECOY."), 4 + 1)  # target sits between

    def test_zero_and_full_tails(self):
        lines = self.body(tail_case(fact_tail_sentences=[0], distractors=[{"text": "DECOY.", "tail_sentences": 6}]))
        self.assertEqual(lines[-1], "TARGET.")
        self.assertEqual(lines[0], "DECOY.")

    def test_equal_tails_keep_fact_first(self):
        lines = self.body(tail_case(distractors=[{"text": "DECOY.", "tail_sentences": 2}]))
        self.assertEqual(lines.index("TARGET.") + 1, lines.index("DECOY."))

    def test_validation(self):
        bad = [tail_case(fact_tail_sentences=[7]), tail_case(fact_tail_sentences=[-1]),
               tail_case(fact_tail_sentences=[1.0]), tail_case(fact_tail_sentences=[1, 2]),
               tail_case(position=0.5), tail_case(fact_positions=[0.5]),
               tail_case(distractors=[{"text": "DECOY.", "position": 0.5}]),
               tail_case(distractors=[{"text": "DECOY.", "position": 0.5, "tail_sentences": 1}])]
        for case in bad:
            with self.assertRaises(ValueError):
                make_prompt(case)
        legacy = {"id": "x", "sentences": 4, "position": 0.5, "facts": [["F", "f"]], "question": "Q",
                  "distractors": [{"text": "D", "tail_sentences": 1}]}
        with self.assertRaises(ValueError):
            make_prompt(legacy)


    def test_legacy_prompts_unchanged(self):
        # Digest of every committed fractional-position prompt, computed with the runner before tail placement existed.
        digest = hashlib.sha256()
        for name in ("cases.json", "challenging-cases.json", "direct-distractor-cases.json",
                     "balanced-linked-cases.json", "heldout-linked-cases.json"):
            for case in json.loads((HERE / name).read_text()):
                digest.update(make_prompt(case).encode())
        self.assertEqual(digest.hexdigest(), "e6b5a0aa1893fac8afb032c1a56c2a3aad80d7c22bc58c986f092da923ccaeae")


class GeneratorTests(unittest.TestCase):
    def test_measure_uses_prefix_difference(self):
        case = mdc.with_tail(mdc.base_cases(sentences=20)[0], 3)
        total, distance = mdc.measure(case, words)
        prompt = make_prompt(case)
        self.assertEqual(total, len(prompt.split()))
        tail = prompt[prompt.index(case["facts"][0][0]):]
        self.assertEqual(distance, len(tail.split()))

    def test_measure_rejects_inconsistent_prefix(self):
        case = mdc.with_tail(mdc.base_cases(sentences=20)[0], 3)
        calls = []

        def unstable(text):
            calls.append(text)
            return [len(calls)] + words(text)

        with self.assertRaises(ValueError):
            mdc.measure(case, unstable)

    def test_choose_tail_bounds(self):
        case = mdc.base_cases(sentences=60)[0]
        dist = lambda tail: mdc.measure(mdc.with_tail(case, tail), words)[1]
        low = mdc.choose_tail(case, "min", 100, words)
        self.assertGreaterEqual(dist(low), 100)
        self.assertLess(dist(low - 1), 100)
        high = mdc.choose_tail(case, "max", 60, words)
        self.assertLessEqual(dist(high), 60)
        self.assertGreater(dist(high + 1), 60)
        with self.assertRaises(ValueError):
            mdc.choose_tail(case, "min", 10 ** 6, words)
        with self.assertRaises(ValueError):
            mdc.choose_tail(case, "max", 1, words)
        with self.assertRaises(ValueError):
            mdc.choose_tail(case, "mean", 1, words)

    def test_generate_is_deterministic_and_fixed_length(self):
        first = mdc.generate(words, sentences=500)
        self.assertEqual(first, mdc.generate(words, sentences=500))
        self.assertEqual(len(first), len(mdc.BINS) * mdc.REPLICATES)
        self.assertEqual({c["sentences"] for c in first}, {500})
        rules = {name: (rule, limit) for name, rule, limit in mdc.BINS}
        for case in first:
            rule, limit = rules[case["bin"]]
            ok = case["raw_distance_tokens"] <= limit if rule == "max" else case["raw_distance_tokens"] >= limit
            self.assertTrue(ok, case["id"])

    def test_generate_rejects_context_overflow(self):
        with self.assertRaises(ValueError):
            mdc.generate(lambda text: [t for t in words(text) for _ in (0, 1)], sentences=500)


class CommittedCasesTests(unittest.TestCase):
    def setUp(self):
        self.cases = json.loads((HERE / "distance-cases.json").read_text())
        self.provenance = json.loads((HERE / "distance-cases-provenance.json").read_text())

    def test_matches_generator_content_and_provenance(self):
        base = mdc.base_cases()
        strip = ("fact_tail_sentences", "raw_prompt_tokens", "raw_distance_tokens")
        self.assertEqual([{k: v for k, v in c.items() if k not in strip} | {"distractors": [
            {"text": d["text"]} for d in c["distractors"]]} for c in self.cases], base)
        from run import sha256
        self.assertEqual(self.provenance["cases_sha256"], sha256(HERE / "distance-cases.json"))
        self.assertEqual(self.provenance["window"], mdc.WINDOW)

    def test_recorded_distances_meet_bins_and_fit_context(self):
        rules = {name: (rule, limit) for name, rule, limit in mdc.BINS}
        seen = {}
        for case in self.cases:
            rule, limit = rules[case["bin"]]
            d = case["raw_distance_tokens"]
            self.assertTrue(d <= limit if rule == "max" else d >= limit, case["id"])
            self.assertLessEqual(case["raw_prompt_tokens"] + mdc.TEMPLATE_PREFIX_MAX + mdc.TEMPLATE_SUFFIX_MAX
                                 + mdc.MAX_ANSWER_TOKENS, 8192)
            tail = case["fact_tail_sentences"][0]
            self.assertEqual([d["tail_sentences"] for d in case["distractors"]],
                             [tail + gap for gap in mdc.DECOY_GAPS])
            make_prompt(case)
            seen[case["bin"]] = seen.get(case["bin"], 0) + 1
        self.assertEqual(seen, {name: mdc.REPLICATES for name, _, _ in mdc.BINS})
        inside = [c["raw_distance_tokens"] for c in self.cases if c["bin"] == "inside"]
        self.assertLessEqual(max(inside) + mdc.TEMPLATE_SUFFIX_MAX, mdc.WINDOW - 8)


if __name__ == "__main__":
    unittest.main()
