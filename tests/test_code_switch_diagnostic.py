import unittest

from training.analyze_code_switch import ascii_reference_retention, script_statistics


class CodeSwitchDiagnosticTests(unittest.TestCase):
    def test_letter_and_mark_script_counts_ignore_numbers_and_punctuation(self):
        result = script_statistics("किताबें AI اردو 2!")
        self.assertEqual(result["characters"], {"devanagari": 7, "latin": 2,
                                                "arabic_script": 4, "other": 0})
        self.assertFalse(result["latin_only"])
        self.assertTrue(script_statistics("AI 20!")["latin_only"])

    def test_repeated_reference_tokens_require_repeated_exact_matches(self):
        result = ascii_reference_retention("Open file file। 20", "open फाइल file")
        self.assertEqual(result["reference_token_count"], 3)
        self.assertEqual(result["matched_token_count"], 2)
        self.assertAlmostEqual(result["bag_token_recall"], 2 / 3)
        self.assertEqual(result["missing_reference_tokens"], {"file": 1})

    def test_no_ascii_reference_is_undefined_not_zero_recall(self):
        self.assertIsNone(ascii_reference_retention("किताबें हैं", "किताबें हैं")["bag_token_recall"])


if __name__ == "__main__":
    unittest.main()
