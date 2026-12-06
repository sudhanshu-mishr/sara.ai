"""Focused transcript-preservation tests; no ASR model or network calls."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from stt.romanize import RomanizationError, _parse_phrase_rules, romanize_text


ROOT = Path(__file__).resolve().parents[1]


class RomanHinglishTests(unittest.TestCase):
    def test_requested_casual_spelling_examples(self):
        self.assertEqual(romanize_text("कोई बात नहीं भाई, होता रहता है"),
                         "koi baat nahi bhai, hota rehta hai")
        self.assertEqual(romanize_text("दुनिया ऐसी चलती है, दुनिया में डिक्टेशन पर रखा है"),
                         "duniya aisi chalti hai, duniya mei dictation par rakha hai")

    def test_new_sentence_and_mixed_brand_text(self):
        self.assertEqual(romanize_text("कल सुबह बैठक १० बजे है, WhatsApp पर message कर देना।"),
                         "kal subah baithak 10 baje hai, WhatsApp par message kar dena.")
        self.assertEqual(romanize_text("Instagram पर फ़ैज़ का नाम है।"),
                         "Instagram par faiz ka naam hai.")

    def test_unseen_fallback_nukta_and_vowel_length(self):
        self.assertEqual(romanize_text("सूक्ष्मदर्शी क़िला क़िला फ़ैज़"),
                         "suukssmadarshii qilaa qilaa faiz")
        self.assertEqual(romanize_text("बात तालाब saal QA"), "baat taalaab saal QA")
        self.assertEqual(romanize_text("क्\u200dषेत्र"), romanize_text("क्षेत्र"))

    def test_fallback_ch_chh_profile_preserves_latin_and_preferred_loanword(self):
        self.assertEqual(romanize_text("चमकदार छतरी c ch CH cello ChatGPT डिक्टेशन"),
                         "chamakadaar chhatarii c ch CH cello ChatGPT dictation")

    def test_additional_common_word_style_preferences(self):
        self.assertEqual(romanize_text("बताओ बढ़िया चल बोलना जैसा आजकल इतना ज़्यादा ज्यादा बढ़ गया खत्म होने वाली चीजें बोलें जिंदगी जिन्दगी तुझे वैसा चीज लगेगा थोड़ा पक्का बेस्ट"),
                         "batao badhiya chal bolna jaisa aajkal itna zyada zyada badh gaya khatam hone wali cheezen bolein zindagi zindagi tujhe waisa cheez lagega thoda pakka best")

    def test_technical_and_native_word_preferences(self):
        self.assertEqual(romanize_text("सॉफ्टवेयर डाउनलोड करके सिस्टम रीस्टार्ट करो।"),
                         "software download karke system restart karo.")
        self.assertEqual(romanize_text("दोस्तों खिड़की बंद करो, आवाज थोड़ी कम रखो।"),
                         "doston khidki band karo, awaaz thodi kam rakho.")

    def test_source_phrase_preferences_keep_each_whitespace_separator(self):
        self.assertEqual(romanize_text("डे\tटू  डे; थैंक\r\nयू; यू आर; फॉर मी; फ़ाइल\t सेव करो; फाइल सेव करो"),
                         "day\tto  day; thank\r\nyou; you are; for me; file\t save karo; file save karo")

    def test_source_phrase_nukta_and_joiner_equivalence(self):
        self.assertEqual(romanize_text("फ़ाइल   सेव करो"), "file   save karo")
        self.assertEqual(romanize_text("थै\u200dंक\tयू"), "thank\tyou")
        self.assertEqual(romanize_text("थै\u200d\u200cंक\tयू"), "thank\tyou")

    def test_phrase_does_not_match_inside_latin_or_identifier_token(self):
        self.assertEqual(romanize_text("abcथैंक यू | थैंक यूxyz | _यू आर | यू आर_2 | 123यू आर"),
                         "abcthaimk yuu | thaimk yuuxyz | _yuu aar | yuu aar_2 | 123yuu aar")

    def test_phrase_does_not_cross_punctuation_or_rewrite_isolated_ambiguous_words(self):
        self.assertEqual(romanize_text("थैंक, यू; यू-आर; फाइल सेव, करो; यू टू सेव माइक"),
                         "thaimk, yuu; yuu-aar; file sev, karo; yuu ttuu sev maaik")

    def test_phrase_keeps_urls_emails_and_existing_latin_exact(self):
        text = "https://Example.COM/थैंक%20यू नाम@example.com THANK YOU For Me सेव थैंक यू"
        self.assertEqual(romanize_text(text),
                         "https://Example.COM/थैंक%20यू नाम@example.com THANK YOU For Me sev thank you")

    def test_longest_source_phrase_wins(self):
        rules = _parse_phrase_rules(json.dumps({"थैंक यू": "thank you", "थैंक यू भाई": "thank you BHAI"}, ensure_ascii=False))
        with patch("stt.romanize._phrase_rules", return_value=rules):
            self.assertEqual(romanize_text("थैंक  यू\tभाई"), "thank  you\tBHAI")

    def test_phrase_configuration_rejects_unsafe_or_ambiguous_entries(self):
        invalid = [
            '[]', '{"थैंक यू": "thank"}', '{"थैंक यू": "thank you!"}',
            '{"THANK यू": "thank you"}', '{"थैंक": "thank"}',
            '{"थैंक  यू": "thank you"}', '{"थैंक यू": ["thank", "you"]}',
            '{"थैंक यू": "thank you", "थैंक यू": "thank U"}',
            '{"फ़ाइल सेव करो": "file save karo", "फ़ाइल सेव करो": "phail save karo"}'
        ]
        for source in invalid:
            with self.subTest(source=source), self.assertRaises(RomanizationError):
                _parse_phrase_rules(source)

    def test_word_callback_scope_protection_and_preference_precedence(self):
        seen = []
        def fallback(word):
            seen.append(word)
            return "CustomCH"
        source = "थैंक यू; दुनिया WhatsApp https://e.test/क़िला नाम@example.com १२। क़ि\u200dला"
        with patch("stt.romanize._engine", side_effect=AssertionError("Callback mode must not load uroman")):
            self.assertEqual(romanize_text(source, word_fallback=fallback),
                             "thank you; duniya WhatsApp https://e.test/क़िला नाम@example.com 12. CustomCH")
        self.assertEqual(seen, ["क़िला"])

    def test_word_callback_rejects_invalid_values_and_noncallable_argument(self):
        for value in [None, "", "two words", "word!", "किला", 42, "word\n"]:
            with self.subTest(value=value), self.assertRaises(RomanizationError):
                romanize_text("क़िला", word_fallback=lambda word, result=value: result)
        with self.assertRaises(TypeError):
            romanize_text("Already Latin", word_fallback=42)

    def test_word_callback_default_none_keeps_existing_output(self):
        source = "थैंक यू। दुनिया WhatsApp फ़ैज़ क़िला १२"
        expected = "thank you. duniya WhatsApp faiz qilaa 12"
        self.assertEqual(romanize_text(source), expected)
        self.assertEqual(romanize_text(source, word_fallback=None), expected)

    def test_latin_and_other_scripts_are_exactly_preserved_without_engine(self):
        original = "WhatsApp Instagram eBay Main KYA? cafe\u0301 naïve 007 12.50%\r\nمرحبا 中文 🙂\tEND"
        with patch("stt.romanize._engine", side_effect=AssertionError("Engine must not see Latin text")):
            self.assertEqual(romanize_text(original), original)
            self.assertEqual(romanize_text(""), "")

    def test_urls_and_emails_preserved_including_unicode_content(self):
        original = "मैं https://Example.COM/दुनिया?q=मैं&n=१२ और User+Tag@Example.COM में नहीं; नाम@example.com"
        expected = "main https://Example.COM/दुनिया?q=मैं&n=१२ aur User+Tag@Example.COM mei nahi; नाम@example.com"
        self.assertEqual(romanize_text(original), expected)

    def test_numbers_punctuation_and_whitespace_are_not_rewritten(self):
        self.assertEqual(romanize_text("\t१२३.४५% नहीं।\r\n००७॥ ₹50.00 (OK!)  "),
                         "\t123.45% nahi.\r\n007. ₹50.00 (OK!)  ")

    def test_profanity_is_not_censored_or_removed(self):
        self.assertEqual(romanize_text("चूतिया नहीं"), "chutiya nahi")

    def test_unsupported_conversion_fails_instead_of_dropping_characters(self):
        class BrokenEngine:
            def romanize_string(self, text, lcode):
                return ""
        with patch("stt.romanize._engine", return_value=BrokenEngine()):
            with self.assertRaises(RomanizationError):
                romanize_text("ऴऴऴऴ")

    def test_cli_stdin_and_files_preserve_original_and_line_endings(self):
        original = "WhatsApp पर\r\n१२ नहीं।\n".encode("utf-8")
        expected = b"WhatsApp par\r\n12 nahi.\n"
        completed = subprocess.run([sys.executable, "-m", "stt.romanize"], cwd=ROOT,
                                   input=original, capture_output=True, check=True)
        self.assertEqual(completed.stdout, expected)
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/"source.txt", Path(directory)/"roman.txt"
            source.write_bytes(original)
            subprocess.run([sys.executable, "-m", "stt.romanize", "--input", str(source),
                            "--output", str(output)], cwd=ROOT, check=True, capture_output=True)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(output.read_bytes(), expected)
            invalid = subprocess.run([sys.executable, "-m", "stt.romanize", "--input", str(source),
                                      "--output", str(source)], cwd=ROOT, capture_output=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertEqual(source.read_bytes(), original)

    def test_cli_text(self):
        completed = subprocess.run([sys.executable, "-m", "stt.romanize", "--text", "कोई बात नहीं"],
                                   cwd=ROOT, capture_output=True, check=True)
        self.assertEqual(completed.stdout, b"koi baat nahi")


if __name__ == "__main__":
    unittest.main()
