import unittest
from unittest import mock
from pathlib import Path

import build_pinned_llama as build


class BuildTests(unittest.TestCase):
    @mock.patch('build_pinned_llama.subprocess.check_output')
    def test_clean_exact_revision_only(self, output):
        output.side_effect = [build.REVISION + '\n', '']
        self.assertEqual(build.checked_source(Path('/source')), build.REVISION)
        output.side_effect = ['a' * 40, '']
        with self.assertRaises(ValueError):
            build.checked_source(Path('/source'))
        output.side_effect = [build.REVISION, '?? modified']
        with self.assertRaises(ValueError):
            build.checked_source(Path('/source'))

    def test_accelerators_and_download_features_disabled(self):
        for option in ('-DGGML_METAL=OFF', '-DGGML_CUDA=OFF', '-DGGML_VULKAN=OFF',
                       '-DGGML_OPENMP_FETCH=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF',
                       '-DLLAMA_CONNECT=OFF', '-DLLAMA_LLGUIDANCE=OFF'):
            self.assertIn(option, build.OPTIONS)


if __name__ == '__main__':
    unittest.main()
