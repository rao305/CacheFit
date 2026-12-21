import unittest
from pathlib import Path
import tempfile
from unittest import mock
from count_logged_prompts import count_tokens
from run import count_logged_prompt


class TokenCountTests(unittest.TestCase):
    def test_ids_with_diagnostics(self):
        self.assertEqual(count_tokens('diagnostic\n[151644, 8948, 198]\n'), 3)
        self.assertEqual(count_tokens('[]\n'), 0)

    def test_reject_missing_malformed_or_ambiguous_ids(self):
        for text in ('no IDs', '[1, -2]', '[True]', '[1, bad]', '[1]\n[2]'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                count_tokens(text)

    def test_case_log_mapping_and_ambiguous_log_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = mock.Mock()
            log_dir = Path(tmp) / 'prompt-logs' / 'case-f16'
            log_dir.mkdir(parents=True)
            with self.assertRaises(ValueError):
                count_logged_prompt(log_dir, 'tokenizer', 'model', guard)
            (log_dir / 'one.txt').write_text('rendered')
            guard.run.return_value = '[1, 2, 3]\n'
            result = count_logged_prompt(log_dir, 'tokenizer', 'model', guard)
            guard.run.assert_called_once()
            self.assertEqual(result['prompt_tokens'], 3)
            self.assertEqual(result['rendered_prompt_log'], 'prompt-logs/case-f16/one.txt')
            (log_dir / 'two.txt').write_text('extra')
            with self.assertRaises(ValueError):
                count_logged_prompt(log_dir, 'tokenizer', 'model', guard)


if __name__ == '__main__':
    unittest.main()
