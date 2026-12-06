import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from training.evaluate_speech_candidates import build_parser
from training.whisper_suppression import (SOURCE_FILE_SHA256, apply_suppression_policy,
                                          load_standard_policy)

try:
    import torch
    from transformers.generation.logits_process import SuppressTokensLogitsProcessor
except ImportError:
    torch = None


class WhisperSuppressionPolicyTests(unittest.TestCase):
    def test_default_cli_policy_keeps_checkpoint_behavior(self):
        args = build_parser().parse_args([
            "--manifest", "validation.jsonl", "--model-name", "local-model", "--output-dir", "new-report"])
        self.assertEqual(args.suppression_policy, "checkpoint")
        for original in (None, [], [42]):
            with self.subTest(original=original):
                generation = SimpleNamespace(suppress_tokens=original, begin_suppress_tokens=[220, 50257],
                                             unrelated_setting="unchanged")
                before = copy.deepcopy(vars(generation))
                receipt = apply_suppression_policy(generation, None, None)
                self.assertEqual(vars(generation), before)
                self.assertIs(generation.suppress_tokens, original)
                self.assertFalse(receipt["applied"])
                self.assertIsNone(receipt["policy_file_sha256"])
                self.assertEqual(receipt["effective_suppress_tokens"], original)

    def test_pinned_policy_contains_the_upstream_equals_tokens(self):
        policy, digest = load_standard_policy()
        self.assertEqual(digest, SOURCE_FILE_SHA256)
        self.assertEqual(len(policy["suppress_tokens"]), 88)
        self.assertIn(28, policy["suppress_tokens"])     # '='
        self.assertIn(6585, policy["suppress_tokens"])   # ' ='
        self.assertNotIn(2945, policy["suppress_tokens"])  # '==' is not an invented blanket filter.

    def test_opt_in_changes_only_suppress_tokens_and_records_source(self):
        generation = SimpleNamespace(suppress_tokens=[], begin_suppress_tokens=[220, 50257],
                                     unrelated_setting="unchanged")
        # Isolate policy application from the separately exercised full-vocab
        # compatibility check; no model/tokenizer assets are needed for this test.
        with patch("training.whisper_suppression.assert_compatible_tokenizer", return_value={"verified": True}):
            receipt = apply_suppression_policy(generation, None, None, "whisper-standard-v1")
        policy, _ = load_standard_policy()
        self.assertEqual(generation.suppress_tokens, policy["suppress_tokens"])
        self.assertEqual(generation.begin_suppress_tokens, [220, 50257])
        self.assertEqual(generation.unrelated_setting, "unchanged")
        self.assertEqual(receipt["checkpoint_suppress_tokens"], [])
        self.assertEqual(receipt["effective_suppress_tokens"], policy["suppress_tokens"])
        self.assertEqual(receipt["policy_file_sha256"], SOURCE_FILE_SHA256)
        self.assertEqual(receipt["source_revision"], "e37978b90ca9030d5170a5c07aadb050351a65bb")

    def test_incompatible_vocabulary_is_rejected_before_changing_settings(self):
        class WrongVocabulary:
            def __len__(self):
                return 51864
        generation = SimpleNamespace(suppress_tokens=[], begin_suppress_tokens=[220, 50257])
        with self.assertRaisesRegex(ValueError, "compatible multilingual"):
            apply_suppression_policy(generation, WrongVocabulary(),
                SimpleNamespace(model_type="whisper", vocab_size=51865), "whisper-standard-v1")
        self.assertEqual(generation.suppress_tokens, [])

    @unittest.skipIf(torch is None, "optional training dependencies are absent")
    def test_real_logits_processor_masks_exactly_the_pinned_ids(self):
        policy, _ = load_standard_policy()
        processor = SuppressTokensLogitsProcessor(policy["suppress_tokens"], device="cpu")
        scores = torch.zeros((1, 51865))
        scores[0, 28] = 10
        scores[0, 6585] = 20
        output = processor(torch.tensor([[50258, 50276, 50359, 50363]]), scores)
        self.assertTrue(torch.isneginf(output[0, 28]).item())
        self.assertTrue(torch.isneginf(output[0, 6585]).item())
        self.assertTrue(torch.isfinite(output[0, 2945]).item())
        self.assertEqual(torch.isneginf(output).sum().item(), 88)


if __name__ == "__main__":
    unittest.main()
