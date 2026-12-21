import unittest
from count_logged_prompts import count_tokens


class TokenCountTests(unittest.TestCase):
    def test_ids_with_diagnostics(self):
        self.assertEqual(count_tokens('diagnostic\n[151644, 8948, 198]\n'), 3)
        self.assertEqual(count_tokens('[]\n'), 0)

    def test_reject_missing_malformed_or_ambiguous_ids(self):
        for text in ('no IDs', '[1, -2]', '[True]', '[1, bad]', '[1]\n[2]'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                count_tokens(text)


if __name__ == '__main__':
    unittest.main()
