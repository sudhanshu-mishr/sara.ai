"""Focused transcript-preservation tests; no ASR model or network calls."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from stt.romanize import RomanizationError, romanize_text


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
