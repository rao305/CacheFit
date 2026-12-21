import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run

from run import (FILLER, contains_expected, extract_answer, make_prompt, matches, parse_probe,
                 parse_swap_used_mib, parse_swapouts)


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

    def test_fact_positions_override_and_are_validated(self):
        case = {"id": "pos", "sentences": 20, "fact_positions": [0.9, 0.1],
                "facts": [["First link", "x"], ["Second link", "y"]], "question": "Which?"}
        prompt = make_prompt(case)
        self.assertLess(prompt.index("Second link"), prompt.index("First link"))
        with self.assertRaises(ValueError):
            make_prompt({**case, "fact_positions": [0.5]})
        with self.assertRaises(ValueError):
            make_prompt({**case, "fact_positions": [0.5, 1.5]})

    def test_balanced_cases_split_every_chain(self):
        path = Path(__file__).with_name("balanced-linked-cases.json")
        cases = json.loads(path.read_text())
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        for case in cases:
            answer = case["answers"][0]
            self.assertEqual(len(case["facts"]), 2)
            self.assertEqual(len(case["fact_positions"]), 2)
            self.assertTrue(all(answer not in d["text"] for d in case["distractors"]))
            # Each decoy is a key sentence plus a code sentence, mirroring the target's two links.
            self.assertTrue(all(";" not in d["text"] for d in case["distractors"]))
            keys = [re.search(r"R\d+", d["text"]).group() for d in case["distractors"]]
            self.assertEqual(len(keys), 2 * len(set(keys)))
            self.assertNotIn(case["facts"][0][1], keys)

    def test_case_filler_override_is_used_and_validated(self):
        case = {"id": "f", "sentences": 3, "position": 0.5, "facts": [["Fact", "x"]],
                "filler": ["Custom filler."], "question": "Which?"}
        self.assertIn("Custom filler.", make_prompt(case))
        self.assertNotIn(FILLER[0], make_prompt(case))
        with self.assertRaises(ValueError):
            make_prompt({**case, "filler": []})

    def test_heldout_cases_are_disjoint_from_development_cases(self):
        here = Path(__file__).parent
        heldout = json.loads((here / "heldout-linked-cases.json").read_text())
        dev_text = " ".join((here / name).read_text() for name in
                            ["cases.json", "challenging-cases.json", "direct-distractor-cases.json",
                             "balanced-linked-cases.json"])
        self.assertEqual(len(heldout), 16)
        for case in heldout:
            answer = case["answers"][0]
            self.assertTrue(all(answer not in d["text"] for d in case["distractors"]))
            self.assertNotIn(answer, dev_text)
            self.assertTrue(all(line not in FILLER for line in case["filler"]))
            self.assertNotIn(case["facts"][0][0].split(" was ")[0], dev_text)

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

    def test_probe_accepts_only_complete_cpu_layer_assignments(self):
        output = ("print_info: n_layer = 2\n"
                  "load_tensors: layer 0 assigned to device CPU, is_swa = 0\n"
                  "load_tensors: layer 1 assigned to device CPU, is_swa = 0\n"
                  "load_tensors: layer 2 assigned to device CPU, is_swa = 0\n"
                  "llama_context: flash_attn = disabled\n"
                  "llama_kv_cache: CPU KV buffer size = 224.00 MiB\n"
                  "llama_kv_cache: K (f16): 112.00 MiB, V (f16): 112.00 MiB\n")
        self.assertEqual(parse_probe(output, "f16")["gpu_layers"], 0)
        for bad in (output.replace("layer 2 assigned", "layer 1 assigned"),
                    output.replace("layer 2 assigned to device CPU", "layer 2 assigned to device GPU"),
                    output.replace("layer 2 assigned to device CPU", "layer 2 assigned to device GPU") +
                    "offloaded 0/3 layers to GPU\n",
                    output + "offloaded 1/3 layers to GPU\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_probe(bad, "f16")

    def test_contains_expected_tolerates_explanatory_wording(self):
        # Answer wording taken from the archived exploratory run.
        self.assertTrue(contains_expected("Niko Hale assembled the harbor history collection.", ["Niko Hale"]))
        self.assertTrue(contains_expected("Iona Reed, Blue Kestrel", ["Iona Reed", "Blue Kestrel"]))
        self.assertFalse(matches("Niko Hale assembled the harbor history collection.", ["Niko Hale"]))

    def test_contains_expected_requires_whole_tokens_order_and_all_answers(self):
        self.assertFalse(contains_expected("Code 73180", ["7318"]))
        self.assertFalse(contains_expected("Niko", ["Niko Hale"]))
        self.assertFalse(contains_expected("Blue Kestrel, Iona Reed", ["Iona Reed", "Blue Kestrel"]))
        self.assertFalse(contains_expected("Iona Reed", ["Iona Reed", "Blue Kestrel"]))
        with self.assertRaises(ValueError):
            contains_expected("anything", ["..."])

    def test_swap_parsers(self):
        self.assertEqual(parse_swap_used_mib("total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)"), 0.0)
        self.assertEqual(parse_swap_used_mib("total = 2048.00M  used = 1.50G  free = 512.00M"), 1536.0)
        vm_stat = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                   "Swapins:                                           3.\n"
                   "Swapouts:                                         42.\n")
        self.assertEqual(parse_swapouts(vm_stat), 42)
        with self.assertRaises(RuntimeError):
            parse_swapouts("Swapins: 3.\n")
        with self.assertRaises(RuntimeError):
            parse_swap_used_mib("unavailable")

    def test_fact_positions_follow_case_order(self):
        case = {"id": "pos", "sentences": 100, "position": 0.05,
                "facts": [["FIRST FACT", "a"], ["SECOND FACT", "b"]], "question": "Which?"}
        lines = make_prompt(case).split("\n")
        first, second = lines.index("FIRST FACT"), lines.index("SECOND FACT")
        self.assertLess(first, 10)
        self.assertGreater(second, 75)

    def test_interrupted_run_is_marked_aborted(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            model = Path(tmp) / "model.gguf"
            model.write_bytes(b"")
            argv = ["run.py", "--model", str(model), "--output", str(output)]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(run.sys, "platform", "darwin"), \
                 mock.patch.object(run, "free_memory_percent", return_value=50), \
                 mock.patch.object(run, "sha256", return_value=run.MODEL_SHA256), \
                 mock.patch.object(run.shutil, "which", return_value="/bin/llama-cli"), \
                 mock.patch.object(run.subprocess, "check_output",
                                   side_effect=lambda cmd, **_: f"commit {run.RUNTIME_COMMIT}" if "--version" in cmd else "0"), \
                 mock.patch.object(run, "inspect_runtime", return_value={}), \
                 mock.patch.object(run, "swapouts", return_value=0), \
                 mock.patch.object(run, "swap_used_mib", return_value=0.0), \
                 mock.patch.object(run, "run_cases", side_effect=RuntimeError("swapping began; stopping")):
                with self.assertRaises(RuntimeError):
                    run.main()
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["status"], "aborted")
            self.assertIn("swapping began", metadata["abort_reason"])


if __name__ == "__main__":
    unittest.main()
