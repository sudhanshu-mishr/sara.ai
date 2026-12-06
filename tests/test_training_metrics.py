import tempfile
import unittest
import json
from pathlib import Path
from types import SimpleNamespace

from training.asr_metrics import normalize_text, edit_distance, score_predictions
from training.train_whisper_lora import (load_manifest, validate_split_separation,
                                        balanced_subset, filter_label_lengths)


class MetricsTests(unittest.TestCase):
    def test_indic_marks_and_mixed_script_survive(self):
        self.assertEqual(normalize_text("  हिंदी, में AI है।  "), "हिंदी में ai है")
        self.assertEqual(normalize_text("किताबें"), "किताबें")

    def test_known_edit_and_empty_reference(self):
        scores = score_predictions(["hello world"], ["hello there"])
        self.assertEqual(scores["normalized"]["word_edits"], 1)
        self.assertEqual(scores["normalized"]["wer_percent"], 50.0)
        self.assertEqual(edit_distance("किताब", "किताब"), 0)
        self.assertIsNone(score_predictions([""], ["inserted"])["normalized"]["wer_percent"])
        with self.assertRaises(ValueError):
            score_predictions(["one"], [])

    def test_source_leakage_is_rejected(self):
        row = {"source_id": "same_recording", "id": "a"}
        with self.assertRaisesRegex(ValueError, "Split leakage"):
            validate_split_separation({"train": [row], "validation": [dict(row, id="b")]})

    def test_balanced_selection_is_reproducible(self):
        rows = [{"id": str(i), "source_id": "a" if i < 8 else "b"} for i in range(10)]
        result = balanced_subset(rows, 4, 42)
        self.assertEqual(result, balanced_subset(rows, 4, 42))
        self.assertEqual(sum(r["source_id"] == "b" for r in result), 2)

    def test_permission_and_weak_labels_are_separate_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "clip.wav").write_bytes(b"placeholder")
            row = {"id": "a", "audio_path": "clip.wav", "text": "हिंदी AI", "split": "train",
                   "source_id": "source", "source_sha256": "digest", "start_seconds": 0,
                   "end_seconds": 2, "duration_seconds": 2, "label_status": "unreviewed_auto_caption",
                   "audio_alignment_status": "not_checked", "stt_allowed": True,
                   "rights_reference": "private declaration", "rights_evidence_status": "user_attestation_document_pending"}
            path = root / "train.jsonl"
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "allow-weak-labels"):
                load_manifest(path, "train")
            self.assertEqual(len(load_manifest(path, "train", True)), 1)
            row["stt_allowed"] = False
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "authorization"):
                load_manifest(path, "train", True)

    def test_oversized_labels_are_rejected_without_truncation(self):
        def tokenizer(text):
            return SimpleNamespace(input_ids=[99] + list(range(int(text))))
        rows = [{"id": "at_limit", "text": "448", "label_status": "unreviewed_auto_caption"},
                {"id": "over_limit", "text": "449", "label_status": "unreviewed_auto_caption"}]
        with self.assertRaisesRegex(ValueError, "skip-oversized-labels"):
            filter_label_lengths(rows, tokenizer, 99, 448)
        accepted, rejected = filter_label_lengths(rows, tokenizer, 99, 448, True)
        self.assertEqual([row["id"] for row in accepted], ["at_limit"])
        self.assertEqual(rejected[0]["text"], "449")
        self.assertEqual(rejected[0]["decoder_label_tokens"], 449)
        self.assertEqual(rejected[0]["tokenizer_tokens"], 450)
        self.assertEqual(rejected[0]["label_status"], "unreviewed_auto_caption")


if __name__ == "__main__":
    unittest.main()
