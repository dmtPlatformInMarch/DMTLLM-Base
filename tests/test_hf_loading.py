"""Keep arbitrary Hub Python opt-in and bound to the reviewed revision."""

from tempfile import TemporaryDirectory
import unittest

from hf_export.loading import loading_options


class LoadingTests(unittest.TestCase):
    def test_hub_trust_requires_commit(self):
        model = "DMTLabs-AI/DMTLLM"
        self.assertEqual(loading_options(model, None, False), {"trust_remote_code": False})
        for revision in (None, "main", "1234567"):
            with self.assertRaises(ValueError):
                loading_options(model, revision, True)
        self.assertEqual(loading_options(model, "a" * 40, True),
                         {"trust_remote_code": True, "revision": "a" * 40})

    def test_local_revision_cannot_be_claimed(self):
        with TemporaryDirectory() as directory:
            self.assertEqual(loading_options(directory, None, True), {"trust_remote_code": True})
            with self.assertRaises(ValueError):
                loading_options(directory, "a" * 40, True)
