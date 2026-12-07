import unittest

from training.evaluate_speech_candidates import (
    generation_diagnostics, repetition_diagnostics, summarize_predictions,
    validate_evaluation_scope,
)


class CandidateEvaluationTests(unittest.TestCase):
    def test_held_out_provenance_cannot_be_relabelled_for_selection(self):
        rows = [{"id": "clip", "split": "validation",
                 "dataset": "dianavdavidson/mucs-hinglish-blindtest"}]
        with self.assertRaisesRegex(ValueError, "held-out"):
            validate_evaluation_scope(rows, "checkpoint-selection", "validation")
        rows[0] = {"id": "clip", "split": "test", "original_public_split": "blindtest"}
        with self.assertRaisesRegex(ValueError, "requires the validation"):
            validate_evaluation_scope(rows, "checkpoint-selection", "test")
        validate_evaluation_scope(rows, "final-evaluation", "test")

    def test_training_source_validation_is_valid(self):
        validate_evaluation_scope([{"id": "clip", "split": "validation",
                                    "original_public_split": "train"}],
                                  "checkpoint-selection", "validation")

    def test_eos_at_last_budget_token_is_completed(self):
        prefix = [50258, 50276, 50359, 50363]
        result = generation_diagnostics(prefix + [12, 13, 50257], prefix, 50257, 3)
        self.assertTrue(result["ended_with_eos"])
        self.assertTrue(result["generation_budget_exhausted"])
        self.assertFalse(result["hit_generation_limit"])
        self.assertEqual(result["generated_content_tokens"], 2)

    def test_cap_without_eos_and_unexpected_prefix_are_distinguished(self):
        prefix = [50258, 50276, 50359, 50363]
        result = generation_diagnostics(prefix + [12, 13, 14], prefix, 50257, 3)
        self.assertEqual(result["termination"], "token_budget")
        self.assertTrue(result["hit_generation_limit"])
        with self.assertRaisesRegex(ValueError, "prefix differs"):
            generation_diagnostics([12, 13, 14], prefix, 50257, 3)

    def test_reference_repetition_is_not_alone_a_model_loop(self):
        repeated = "यह ठीक है " * 8
        self.assertFalse(repetition_diagnostics(repeated, repeated)["repetition_flag"])
        self.assertTrue(repetition_diagnostics("अगली file खोलें", repeated)["repetition_flag"])

    def test_corpus_wer_uses_edit_counts_not_mean_clip_wer(self):
        predictions = []
        for reference, hypothesis in [("a b c d", "a b c d"), ("a", "x y")]:
            predictions.append({"reference": reference, "prediction": hypothesis,
                                "generation": {"hit_generation_limit": False,
                                               "stopped_without_eos": False,
                                               "generated_tokens_including_eos": 3},
                                "repetition": repetition_diagnostics(reference, hypothesis)})
        result = summarize_predictions(predictions)
        self.assertEqual(result["normalized"]["word_edits"], 2)
        self.assertEqual(result["normalized"]["reference_words"], 5)
        self.assertEqual(result["normalized"]["wer_percent"], 40.0)


if __name__ == "__main__":
    unittest.main()
