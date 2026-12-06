"""Offline regression coverage for the Whisper label-prefix training defect."""
import tempfile
import unittest
from types import SimpleNamespace

from training.train_whisper_lora import (configure_whisper_tokenizer,
                                        filter_label_lengths, validate_label_prefix)

try:
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import WhisperTokenizerFast
    from transformers.models.whisper.tokenization_whisper import LANGUAGES
except ImportError:
    WhisperTokenizerFast = None


def tiny_whisper_tokenizer():
    """Use a real Rust post-processor with a tiny vocabulary and no model files."""
    # Whisper computes language IDs from their position after startoftranscript.
    tokens = (["<|endoftext|>", "<|startoftranscript|>"] +
              [f"<|{language}|>" for language in LANGUAGES] +
              ["<|translate|>", "<|transcribe|>", "<|notimestamps|>", "hello", "world"])
    vocab = {token: index for index, token in enumerate(tokens)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    old_template = processors.TemplateProcessing(
        single="<|startoftranscript|> <|notimestamps|> $A <|endoftext|>",
        special_tokens=[(token, vocab[token]) for token in
                        ("<|startoftranscript|>", "<|notimestamps|>", "<|endoftext|>")])
    backend.post_processor = old_template
    tokenizer = WhisperTokenizerFast(tokenizer_object=backend, language="hi", task="transcribe")
    # Reproduce the v1 serialized backend even if a future constructor fixes it.
    tokenizer.backend_tokenizer.post_processor = old_template
    return tokenizer


class LabelPrefixValidationTests(unittest.TestCase):
    prefix = [50258, 50276, 50359, 50363]

    def test_rejects_real_v1_cache_prefix(self):
        # The first 100 inspected v1 feature caches began with [50258, 50363].
        with self.assertRaisesRegex(ValueError, "Rebuild stale feature caches"):
            validate_label_prefix([50258, 50363, 35082, 50257], self.prefix, 50257,
                                  "Cached labels in example.pt")

    def test_valid_prefix_still_requires_eos(self):
        with self.assertRaisesRegex(ValueError, "EOS"):
            validate_label_prefix(self.prefix + [35082], self.prefix, 50257)
        validate_label_prefix(self.prefix + [35082, 50257], self.prefix, 50257)

    def test_assertion_checks_encoding_instead_of_advertised_prefix(self):
        class BrokenTokenizer:
            prefix_tokens = self.prefix
            eos_token_id = 50257

            def set_prefix_tokens(self, **kwargs):
                pass  # Attribute-only changes do not repair the Rust backend.

            def convert_ids_to_tokens(self, token_ids):
                return ["<|transcribe|>", "<|notimestamps|>"]

            def __call__(self, text, **kwargs):
                return SimpleNamespace(input_ids=[50258, 50363, 50257])

        with self.assertRaisesRegex(ValueError, "Tokenizer encoding check"):
            configure_whisper_tokenizer(BrokenTokenizer(), "hi", 50258)


@unittest.skipIf(WhisperTokenizerFast is None, "optional training tokenizer dependencies are absent")
class FastTokenizerRegressionTests(unittest.TestCase):
    def test_repairs_backend_and_preserves_prefix_in_saved_tokenizer(self):
        tokenizer = tiny_whisper_tokenizer()
        expected = [tokenizer.convert_tokens_to_ids(token) for token in
                    ("<|startoftranscript|>", "<|hi|>", "<|transcribe|>", "<|notimestamps|>")]
        self.assertEqual(tokenizer.prefix_tokens, expected)
        # This is the observed bug: advertised prefix and actual encoding differ.
        self.assertNotEqual(tokenizer("hello").input_ids[:4], expected)

        prefix = configure_whisper_tokenizer(tokenizer, "hi", expected[0])
        self.assertEqual(prefix, expected)
        encoded = tokenizer("hello").input_ids
        self.assertEqual(encoded, expected + [tokenizer.convert_tokens_to_ids("hello"),
                                              tokenizer.eos_token_id])
        with tempfile.TemporaryDirectory() as directory:
            tokenizer.save_pretrained(directory)
            reloaded = WhisperTokenizerFast.from_pretrained(directory, local_files_only=True,
                                                            language="hi", task="transcribe")
            self.assertEqual(reloaded("hello").input_ids, encoded)

    def test_corrected_prefix_counts_toward_decoder_limit(self):
        tokenizer = tiny_whisper_tokenizer()
        rows = [{"id": "boundary", "text": "hello world"}]
        # Old labels fit a four-token decoder label budget only by omitting
        # language/task. Correct labels must be rejected whole, not truncated.
        old, _ = filter_label_lengths(rows, tokenizer, 1, 4, True)
        self.assertEqual(len(old), 1)
        configure_whisper_tokenizer(tokenizer, "hi", 1)
        accepted, rejected = filter_label_lengths(rows, tokenizer, 1, 4, True)
        self.assertEqual(accepted, [])
        self.assertEqual(rejected[0]["text"], "hello world")
        self.assertEqual(rejected[0]["decoder_label_tokens"], 6)


if __name__ == "__main__":
    unittest.main()
