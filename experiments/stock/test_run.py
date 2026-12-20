import json
from pathlib import Path
import unittest

from run import extract_answer, make_prompt, matches, parse_probe


class StockEvaluationTests(unittest.TestCase):
    def test_extract_answer_and_timings(self):
        self.assertEqual(extract_answer("prompt ... (truncated)\nSilver Heron\n\n[ Prompt: 71.4 t/s | Generation: 33.0 t/s ]\n"),
                         ("Silver Heron", 71.4, 33.0))

    def test_multiline_answer_is_not_silently_reduced(self):
        output = "prompt ... (truncated)\nNot certain.\nSilver Heron\n\n[ Prompt: 1.0 t/s | Generation: 2.0 t/s ]"
        answer, _, _ = extract_answer(output)
        self.assertFalse(matches(answer, ["Silver Heron"]))

    def test_reject_missing_timings(self):
        with self.assertRaises(ValueError):
            extract_answer("Silver Heron")

    def test_exact_scoring(self):
        self.assertTrue(matches("Iona Reed, Blue Kestrel.", ["Iona Reed", "Blue Kestrel"]))
        self.assertFalse(matches("Not Silver Heron", ["Silver Heron"]))
        self.assertFalse(matches("Blue Kestrel", ["Iona Reed", "Blue Kestrel"]))

    def test_prompt_includes_question_and_facts(self):
        case = {"id": "case", "sentences": 10, "position": 0.5,
                "facts": [["A fact", "A"]], "question": "Which?"}
        prompt = make_prompt(case)
        self.assertIn("A fact", prompt)
        self.assertTrue(prompt.endswith("QUESTION: Which?\n"))
        self.assertEqual(prompt, make_prompt(case))

    def test_distractors_and_linked_facts_are_included(self):
        case = {"id": "linked", "sentences": 20, "position": 0.1,
                "facts": [["First link", "unused"], ["Second link", "unused"]],
                "distractors": [{"position": 0.5, "text": "Decoy"}], "question": "Which?"}
        prompt = make_prompt(case)
        self.assertLess(prompt.index("First link"), prompt.index("Decoy"))
        self.assertLess(prompt.index("Decoy"), prompt.index("Second link"))

    def test_direct_distractor_cases_have_unique_targets_and_codes(self):
        path = Path(__file__).with_name("direct-distractor-cases.json")
        cases = json.loads(path.read_text())
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        for case in cases:
            answer = case["facts"][0][1]
            self.assertIn(answer, case["facts"][0][0])
            self.assertTrue(all(answer not in d["text"] for d in case["distractors"]))

    def test_probe_requires_cpu_and_requested_formats(self):
        output = ("load_tensors: offloaded 0/29 layers to GPU\n"
                  "llama_context: flash_attn = disabled\n"
                  "llama_kv_cache: CPU KV buffer size = 171.50 MiB\n"
                  "llama_kv_cache: size = 171.50 MiB, K (q8_0): 59.50 MiB, V (f16): 112.00 MiB\n")
        self.assertEqual(parse_probe(output, "q8_0")["kv_mib"], 171.5)
        with self.assertRaises(ValueError):
            parse_probe(output, "f16")
        with self.assertRaises(ValueError):
            parse_probe(output.replace("offloaded 0/29", "offloaded 1/29"), "q8_0")


if __name__ == "__main__":
    unittest.main()
