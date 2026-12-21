import json
import tempfile
import unittest
from pathlib import Path

import analyze_distance_screen as ads
from make_distance_cases import BINS
from run import sha256

TEMPLATE = "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"


def words(text):
    return [sum(w.encode()) for w in text.split()]


def make_cases():
    cases = []
    for i, (name, _, _) in enumerate(BINS):
        for r in range(2):
            cases.append({"id": f"c{i}{r}", "bin": name, "raw_distance_tokens": 10 * (i + 1),
                          "facts": [[f"Archive C{i}{r} has reference code {1234 + i}.", str(1234 + i)]],
                          "distractors": [{"text": f"Archive D{i}{r} has reference code {2134 + i}."}],
                          "question": "Which code?"})
    return cases


def write_run(root, cases, answers, status="complete"):
    results = []
    for case in cases:
        for mode in ads.MODES:
            log = root / "prompt-logs" / f"{case['id']}-{mode}" / "p.txt"
            log.parent.mkdir(parents=True)
            log.write_text(TEMPLATE.format("Doc\n" + case["facts"][0][0] + "\nfiller words here\nQ"))
            answer = answers.get((case["id"], mode), case["facts"][0][1])
            expected = [case["facts"][0][1]]
            results.append({"case": case["id"], "key_type": mode, "answer": answer, "expected": expected,
                            "correct": answer == expected[0], "contains_expected": expected[0] in answer,
                            "prefill_tokens_per_second": 1.0, "decode_tokens_per_second": 1.0,
                            "peak_rss_bytes": 1, "command": ["x"],
                            "prompt_tokens": len(words(log.read_text())),
                            "rendered_prompt_sha256": sha256(log),
                            "rendered_prompt_log": str(log.relative_to(root))})
    (root / "results.json").write_text(json.dumps(results))
    (root / "metadata.json").write_text(json.dumps({"status": status, "cases_sha256": "x"}))


class DistanceScreenTests(unittest.TestCase):
    def test_rendered_distance(self):
        text = TEMPLATE.format("a b\nFACT here.\nc d")
        total, distance = ads.rendered_distance(text, "FACT here.", words)
        self.assertEqual(total, len(text.split()))
        self.assertEqual(distance, len(text[text.index("FACT"):].split()))
        with self.assertRaises(ValueError):
            ads.rendered_distance(text + "FACT here.", "FACT here.", words)
        calls = []
        with self.assertRaises(ValueError):
            ads.rendered_distance(text, "FACT here.", lambda t: calls.append(t) or [len(calls)] + words(t))

    def analyze(self, answers, status="complete"):
        cases = make_cases()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_run(root, cases, answers, status)
            _, _, rows = ads.analyze(root, cases, words)
        return rows, ads.summarize(rows)

    def test_ceiling_verdict(self):
        rows, summary = self.analyze({})
        self.assertTrue(summary["ceiling_reached"])
        self.assertEqual(summary["totals"], {"f16": 12, "q8_0": 12})
        self.assertIn("not evidence for or against", summary["verdict"])
        self.assertTrue(all(r["rendered_distance_tokens"] == 11 for r in rows))
        self.assertTrue(all(r["inside_window_for_8_tokens"] for r in rows))

    def test_q8_only_failures_and_error_types(self):
        rows, summary = self.analyze({("c00", "q8_0"): "2134", ("c01", "q8_0"): "9999",
                                      ("c10", "f16"): "2135"})
        self.assertFalse(summary["ceiling_reached"])
        self.assertEqual(summary["q8_only_failure_bins"], ["inside"])
        directions = sorted(d["direction"] for d in summary["discordant_pairs"])
        self.assertEqual(directions, ["fp16_only_correct", "fp16_only_correct", "q8_only_correct"])
        inside = summary["bins"]["inside"]["q8_0"]
        self.assertEqual((inside["exact"], inside["error_types"]["distractor"], inside["error_types"]["other"]),
                         (0, 1, 1))
        self.assertIn("larger held-out test", summary["verdict"])

    def test_shared_failures_verdict(self):
        _, summary = self.analyze({(c, m): "2134" for c in ("c00", "c01") for m in ads.MODES})
        self.assertEqual(summary["discordant_pairs"], [])
        self.assertIn("No FP16-correct, Q8-wrong pair", summary["verdict"])

    def test_rejects_incomplete_or_tampered_runs(self):
        with self.assertRaises(ValueError):
            self.analyze({}, status="aborted")
        cases = make_cases()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_run(root, cases, {})
            (root / "prompt-logs" / "c00-f16" / "p.txt").write_text("changed")
            with self.assertRaises(ValueError):
                ads.analyze(root, cases, words)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_run(root, cases[:-1], {})
            with self.assertRaises(ValueError):
                ads.analyze(root, cases, words)


if __name__ == "__main__":
    unittest.main()
