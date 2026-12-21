import json
import tempfile
import unittest
from pathlib import Path

import analyze_linked_distance as ald
import make_linked_distance_cases as mld
from run import case_modes, make_prompt, sha256

HERE = Path(__file__).parent


def words(text):
    return [sum(w.encode()) for w in text.split()]


def body(case):
    return make_prompt(case).split("DOCUMENT:\n")[1].split("\nQUESTION:")[0].split("\n")


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.bases = mld.all_base_cases()

    def test_block_order_and_gaps_are_fixed(self):
        case = self.bases["dev"][0]
        for tail in (0, 50):
            lines = body(mld.place(case, tail))
            texts = {"T1": case["facts"][0][0], "T2": case["facts"][1][0],
                     **{d["role"]: d["text"] for d in case["distractors"]}}
            index = {role: lines.index(text) for role, text in texts.items()}
            order = sorted(index, key=index.get)
            self.assertEqual(order, list(mld.BLOCK_ORDER))
            for a, b in zip(order, order[1:]):
                self.assertEqual(index[b] - index[a] - 1, mld.GAP)
            self.assertEqual(len(lines) - 1 - index[mld.BLOCK_ORDER[-1]], tail)

    def test_splits_are_disjoint_and_deterministic(self):
        self.assertEqual(self.bases, mld.all_base_cases())
        names, keys, codes = {}, {}, {}
        for split, cases in self.bases.items():
            names[split], keys[split], codes[split] = set(), set(), set()
            self.assertEqual(len(cases), mld.SPLITS[split]["per_bin"] * len(mld.BINS))
            for name, _, _ in mld.BINS:
                self.assertEqual(sum(c["bin"] == name for c in cases), mld.SPLITS[split]["per_bin"])
            for case in cases:
                code, decoys = case["answers"][0], [d["text"].split()[-1].rstrip(".") for d in case["distractors"][2:]]
                self.assertTrue(all(sorted(d) == sorted(code) and d != code for d in decoys))
                projects = [case["facts"][0][0], *(d["text"] for d in case["distractors"][:2])]
                names[split].update(text.split()[1] for text in projects)
                case_keys = [text.split()[-1].rstrip(".") for text in projects]
                self.assertEqual(len(set(case_keys)), 3)
                code_facts = [case["facts"][1][0], *(d["text"] for d in case["distractors"][2:])]
                self.assertEqual(case_keys, [text.split()[2] for text in code_facts])
                keys[split].update(case_keys)
                codes[split].update([code, *decoys])
        for values in (names, keys, codes):
            self.assertTrue(values["dev"].isdisjoint(values["heldout"]))
        self.assertNotEqual(mld.SPLITS["dev"]["seed"], mld.SPLITS["heldout"]["seed"])

    def test_existing_names_are_excluded(self):
        existing = mld.existing_project_names()
        self.assertIn("Orchid", existing)
        bases = mld.all_base_cases(existing)
        used = {c["facts"][0][0].split()[1] for cases in bases.values() for c in cases}
        self.assertFalse(used & existing)

    def test_choose_tail_and_distance(self):
        case = dict(self.bases["dev"][1], sentences=120)
        target = case["facts"][1][0]
        dist = lambda tail: mld.distance_to(mld.place(case, tail), target, words)[1]
        tail = mld.choose_tail(case, "min", 1000, words)
        self.assertGreater(tail, 0)
        self.assertGreaterEqual(dist(tail), 1000)
        self.assertLess(dist(tail - 1), 1000)
        self.assertEqual(mld.choose_tail(case, "zero", 0, words), 0)
        with self.assertRaises(ValueError):
            mld.choose_tail(case, "min", 10 ** 6, words)
        with self.assertRaises(ValueError):
            mld.choose_tail(case, "max", 1, words)


class CommittedCaseTests(unittest.TestCase):
    def test_committed_cases_match_generator_and_provenance(self):
        provenance = json.loads((HERE / "linked-distance-provenance.json").read_text())
        bases = mld.all_base_cases(mld.existing_project_names())
        rules = {n: (r, l) for n, r, l in mld.BINS}
        self.assertEqual(mld.BLOCK_ORDER, ("T1", "A1", "B1", "A2", "T2", "B2"))
        self.assertEqual((mld.GAP, mld.SENTENCES, mld.RENDERED_LIMIT), (12, 126, 2280))
        self.assertEqual(mld.BINS, [("near", "zero", 0), ("mid", "min", 750), ("far", "min", 1250)])
        self.assertEqual(provenance["rendered_prompt_limit"], mld.RENDERED_LIMIT)
        self.assertEqual([(b["name"], b["rule"], b["raw_t2_distance_limit"]) for b in provenance["bins"]],
                         mld.BINS)
        self.assertEqual(provenance["gap"], mld.GAP)
        self.assertEqual(provenance["sentences"], mld.SENTENCES)
        self.assertEqual(provenance["block_order"], list(mld.BLOCK_ORDER))
        self.assertEqual(provenance["splits"], mld.SPLITS)
        max_raw = 0
        for split in mld.SPLITS:
            path = HERE / f"linked-distance-{split}-cases.json"
            self.assertEqual(provenance[f"{split}_cases_sha256"], sha256(path))
            cases = json.loads(path.read_text())
            placed_keys = ("fact_tail_sentences", "raw_prompt_tokens", "raw_t2_distance_tokens", "raw_t1_distance_tokens")
            stripped = [{k: v for k, v in c.items() if k not in placed_keys} |
                        {"distractors": [{k: v for k, v in d.items() if k != "tail_sentences"} for d in c["distractors"]]}
                        for c in cases]
            self.assertEqual(stripped, bases[split])
            for name in rules:
                self.assertEqual(sum(c["bin"] == name for c in cases), 4 if split == "dev" else 24)
            for case, base in zip(cases, bases[split]):
                max_raw = max(max_raw, case["raw_prompt_tokens"])
                tail = case["fact_tail_sentences"][1] - mld.GAP
                self.assertGreaterEqual(tail, 0)
                expected = mld.place(base, tail)
                self.assertEqual(case["distractors"], expected["distractors"])
                self.assertEqual(case["fact_tail_sentences"], expected["fact_tail_sentences"])
                self.assertLessEqual(case["raw_prompt_tokens"] + mld.TEMPLATE_PREFIX_MAX + mld.TEMPLATE_SUFFIX_MAX,
                                     mld.RENDERED_LIMIT)
                rule, limit = rules[case["bin"]]
                if rule == "min":
                    self.assertGreaterEqual(case["raw_t2_distance_tokens"], limit)
                else:
                    self.assertEqual(case["fact_tail_sentences"][1],
                                     (len(mld.BLOCK_ORDER) - 1 - mld.BLOCK_ORDER.index("T2")) * mld.GAP)
                self.assertLess(case["raw_prompt_tokens"] + 69, 8192)
                make_prompt(case)
        self.assertEqual(max_raw + 29, ald.OFFLINE_MAX_TOKENS)


class StatsTests(unittest.TestCase):
    def test_sign_test(self):
        self.assertEqual(ald.sign_test(0, 0), 1.0)
        self.assertAlmostEqual(ald.sign_test(7, 0), 0.015625)
        self.assertAlmostEqual(ald.sign_test(8, 1), 0.0390625)
        self.assertAlmostEqual(ald.sign_test(1, 8), 0.0390625)
        self.assertEqual(ald.sign_test(3, 3), 1.0)
        with self.assertRaises(ValueError):
            ald.sign_test(-1, 2)

    def test_power(self):
        self.assertEqual(ald.power(24, 0.5, 0.0, 0.05), 0.0)
        values = [ald.power(24, 0.5, d, 0.05) for d in (0.25, 0.5, 0.75, 1.0)]
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(values[-1], 0.867, places=3)
        with self.assertRaises(ValueError):
            ald.power(10, 1.5, 0.5, 0.0)

    def test_case_modes(self):
        self.assertEqual(case_modes(0), ["f16", "q8_0"])
        self.assertEqual(case_modes(1), ["q8_0", "f16"])
        self.assertEqual(case_modes(1, ["f16"]), ["f16"])
        for bad in (["f16", "f16"], ["q4_0"]):
            with self.assertRaises(ValueError):
                case_modes(0, bad)


def rows_for(outcomes):
    """outcomes: {bin: [(f16_correct, q8_correct), ...]}"""
    rows = []
    for name, pairs in outcomes.items():
        for i, (f, q) in enumerate(pairs):
            for mode, ok in (("f16", f), ("q8_0", q)):
                rows.append({"case": f"{name}-{i}", "bin": name, "key_type": mode, "answer": "1" if ok else "2",
                             "correct": ok, "contains_expected": ok, "error_type": "exact" if ok else "distractor"})
    return rows


class SummaryTests(unittest.TestCase):
    def pilot(self, score=6, wall=60):
        rows = [{"case": f"c{i}", "bin": b, "key_type": "f16", "correct": i < score,
                 "contains_expected": i < score, "error_type": "exact" if i < score else "other",
                 "prefill_tokens_per_second": 70, "rendered_prompt_tokens": 2280}
                for i, b in enumerate(["near", "mid", "far"] * 4)]
        raw = {f"c{i}-f16.stderr": f"  {wall} real  222.08 user   1.11 sys\n   999 maximum resident set size"
               for i in range(12)}
        return rows, raw

    def test_pilot_gates(self):
        for score in (2, 3, 9, 10):
            summary = ald.summarize_pilot(*self.pilot(score, 68.75))
            self.assertEqual(summary["gate_passed"], score in (3, 9))
            self.assertEqual(summary["all_passed"], score in (3, 9))
            self.assertTrue(summary["budget"]["median_passed"])
            self.assertAlmostEqual(summary["budget"]["sustained_projection_seconds"], 9054.54545, places=4)
        slow = ald.summarize_pilot(*self.pilot(wall=68.76))
        self.assertTrue(slow["gate_passed"])
        self.assertFalse(slow["budget"]["median_passed"])
        self.assertFalse(slow["all_passed"])

    def test_late_slowdown_and_token_limit(self):
        rows, raw = self.pilot()
        for r in rows[-3:]:
            r["prefill_tokens_per_second"] = 39
        summary = ald.summarize_pilot(rows, raw)
        self.assertTrue(summary["budget"]["median_passed"])
        self.assertEqual(summary["budget"]["assumed_f16_tps"], 39)
        self.assertFalse(summary["budget"]["sustained_passed"])
        self.assertFalse(summary["all_passed"])
        self.assertEqual(rows[0]["user_seconds"], 222.08)
        rows, raw = self.pilot()
        for row in rows:
            row["rendered_prompt_tokens"] = 2249
        self.assertEqual(ald.summarize_pilot(rows, raw)["budget"]["planning_tokens"], 2251)
        rows[0]["rendered_prompt_tokens"] = 2281
        self.assertFalse(ald.summarize_pilot(rows, raw)["all_passed"])

    def test_invalid_pilot_evidence(self):
        rows, raw = self.pilot()
        with self.assertRaises(ValueError):
            ald.summarize_pilot(rows[:-1], raw)
        for bad in (0, None, float("nan")):
            rows[0]["prefill_tokens_per_second"] = bad
            with self.assertRaises(ValueError):
                ald.summarize_pilot(rows, raw)
        rows, raw = self.pilot()
        raw["c0-f16.stderr"] = "missing timing"
        with self.assertRaises(ValueError):
            ald.summarize_pilot(rows, raw)

    def base(self):
        half = [(True, True)] * 12 + [(False, False)] * 12
        return {"near": list(half), "mid": list(half), "far": list(half)}

    def test_no_effect(self):
        s = ald.summarize_screen(rows_for(self.base()))
        self.assertTrue(s["gate"]["passed"])
        self.assertEqual(s["significant_bins"], [])
        self.assertIn("cannot rule out", s["verdict"])

    def test_distance_dependent(self):
        o = self.base()
        o["far"] = [(True, False)] * 8 + [(True, True)] * 4 + [(False, False)] * 12
        s = ald.summarize_screen(rows_for(o))
        self.assertEqual(s["significant_bins"], ["far"])
        self.assertEqual(s["discordant_by_bin"]["far"]["q8_only_wrong"], 8)
        self.assertIn("distance-dependent", s["verdict"])
        self.assertIn("nothing about an FP16 window", s["verdict"])

    def test_uniform_deficit_and_gate_failure(self):
        o = {b: [(True, False)] * 8 + [(True, True)] * 4 + [(False, False)] * 12 for b in ("near", "mid", "far")}
        self.assertIn("every bin", ald.summarize_screen(rows_for(o))["verdict"])
        o = {b: [(True, True)] * 23 + [(False, False)] for b in ("near", "mid", "far")}
        s = ald.summarize_screen(rows_for(o))
        self.assertFalse(s["gate"]["passed"])
        self.assertIn("gate failed", s["verdict"])

    def test_collect_rejects_mode_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata.json").write_text(json.dumps({"status": "complete", "key_types": ["f16", "q8_0"]}))
            (root / "results.json").write_text("[]")
            with self.assertRaises(ValueError):
                ald.collect(root, [], words, ["f16"])
            (root / "metadata.json").write_text(json.dumps({"status": "aborted", "key_types": ["f16"]}))
            with self.assertRaises(ValueError):
                ald.collect(root, [], words, ["f16"])


if __name__ == "__main__":
    unittest.main()
