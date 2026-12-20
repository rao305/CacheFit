import unittest

from run import extract_answer, make_prompt, matches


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


if __name__ == "__main__":
    unittest.main()
