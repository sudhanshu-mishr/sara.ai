"""Formatting integration only: these checks do not load or evaluate an ASR model."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from stt import transcribe as baseline
from training import transcribe as adapter


class OutputScriptIntegrationTests(unittest.TestCase):
    def test_format_helpers_default_to_native(self):
        text = " नहीं OpenAI 12.5% / USB-C "
        self.assertEqual(adapter.format_transcript(text), text)
        self.assertEqual(baseline.format_transcript(text), text)

    def test_format_copy_preserves_raw_segments_and_diagnostics(self):
        raw = {"text": "नहीं OpenAI 12.5%", "raw_text": "नहीं OpenAI 12.5%",
               "segments": [{"text": " नहीं OpenAI 12.5%", "start": 0.0,
                             "end": 1.0, "avg_logprob": -0.2}],
               "generation_limit_reached": True}
        before = deepcopy(raw)
        with patch("stt.romanize.romanize_text", side_effect=lambda s: s.replace("नहीं", "nahi")):
            formatted = baseline.format_result(raw, "roman_hinglish")
            self.assertEqual(adapter.format_transcript(raw["text"], "roman_hinglish"), "nahi OpenAI 12.5%")
        self.assertEqual(raw, before)
        self.assertEqual(formatted["text"], "nahi OpenAI 12.5%")
        self.assertEqual(formatted["raw_text"], before["text"])
        self.assertEqual(formatted["segments"][0]["raw_text"], before["segments"][0]["text"])
        self.assertEqual(formatted["segments"][0]["text"], " nahi OpenAI 12.5%")
        self.assertEqual(formatted["segments"][0]["avg_logprob"], -0.2)
        self.assertTrue(formatted["generation_limit_reached"])
        self.assertEqual(formatted["output_script"], "roman_hinglish")

    def test_native_asr_api_stays_native_with_stubbed_model(self):
        segments = [SimpleNamespace(text=" नहीं OpenAI", start=0.0, end=1.0,
                                   avg_logprob=-0.2, compression_ratio=1.1, no_speech_prob=0.1)]
        calls = []
        def transcribe(samples, **kwargs):
            calls.append(kwargs)
            return iter(segments), SimpleNamespace(language="hi")
        model = SimpleNamespace(transcribe=transcribe)
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "stub.wav"
            audio.write_bytes(b"formatting test only; no real audio inference")
            with patch.object(baseline, "decode_short_audio", return_value=[0.0] * 16000):
                result = baseline.transcribe_audio(model, audio)
        self.assertEqual(result["text"], "नहीं OpenAI")
        self.assertEqual(result["raw_text"], "नहीं OpenAI")
        self.assertEqual(result["segments"][0]["raw_text"], " नहीं OpenAI")
        self.assertEqual(result["output_script"], "native")
        self.assertEqual(calls, [baseline.DECODE_OPTIONS])

    def test_adapter_parser_defaults_to_roman_display(self):
        args = adapter.build_parser().parse_args(["--model-dir", "model", "--audio", "clip.wav"])
        self.assertEqual(args.output_script, "roman_hinglish")


if __name__ == "__main__":
    unittest.main()
