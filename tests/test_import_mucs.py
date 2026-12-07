import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from training.import_mucs import (
    SOURCES, DownloadBudget, check_separation, make_plan, manifest_row, normalized_reference,
    parse_row, script_statistics, validate_audio_url,
)
from training.train_whisper_lora import load_manifest, validate_split_separation


def wrapped_row(source_key, index, tutorial, text):
    source = SOURCES[source_key]
    segment_id = f"{tutorial}_recording_{index:04d}"
    url = (f"https://datasets-server.huggingface.co/cached-assets/{source['dataset']}"
           f"/--/{source['revision']}/--/default/{source['split']}/{index}/audio/audio.wav?expires=1")
    return {"row_idx": index, "row": {"segment_id": segment_id,
            "speaker_id": str(tutorial), "transcript": text, "audio": [{"src": url}]}}


class MucsImportTests(unittest.TestCase):
    def test_resuming_budget_counts_rejected_downloads_and_orphan_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "prepared").mkdir()
            (root / "audio").mkdir()
            (root / "audio/accepted.wav").write_bytes(b"accepted")
            (root / "audio/orphan.wav").write_bytes(b"orphan")
            (root / "prepared/accepted.json").write_text(json.dumps({
                "downloaded_bytes": 8, "row": {"audio_path": "audio/accepted.wav"}}))
            (root / "prepared/rejected.json").write_text(json.dumps({
                "downloaded_bytes": 10, "rejection_reason": "duration"}))
            budget = DownloadBudget(root, 30)
            self.assertEqual(budget.used, 24)
            budget.charge(6)
            with self.assertRaisesRegex(ValueError, "budget exceeded"):
                budget.charge(1)

    def test_source_revision_and_row_are_pinned(self):
        wrapped = wrapped_row("train", 1, 123, "हिंदी और English")
        row = parse_row(wrapped, "train")
        self.assertEqual(row["recording_id"], "123_recording")
        url = wrapped["row"]["audio"][0]["src"]
        for bad_url in (url.replace(SOURCES["train"]["revision"], "different_revision"),
                        url.replace("/train/1/", "/train/2/"),
                        url.replace("datasets-server.huggingface.co", "example.com")):
            with self.assertRaisesRegex(ValueError, "pinned dataset"):
                validate_audio_url(bad_url, "train", 1)

    def test_recording_grouping_fails_closed_when_metadata_disagrees(self):
        wrapped = wrapped_row("train", 1, 123, "परीक्षा")
        wrapped["row"]["speaker_id"] = "456"
        with self.assertRaisesRegex(ValueError, "does not match"):
            parse_row(wrapped, "train")

    def test_group_holdout_and_text_dedup_are_input_order_independent(self):
        train = [parse_row(wrapped_row("train", i, 100 + i // 4,
                    f"हिंदी English sentence {i}"), "train") for i in range(160)]
        blind = [parse_row(wrapped_row("blindtest", i, 1000 + i,
                    f"हिंदी English sentence {i}"), "blindtest") for i in range(10)]
        # A tutorial appearing in the blind pool must not enter either fit split,
        # even when its segment text differs from the final evaluation reference.
        train.append(parse_row(wrapped_row("train", 200, 1000, "दूसरा पाठ"), "train"))
        selected, rejections = make_plan(train, blind)
        reordered, _ = make_plan(list(reversed(train)), list(reversed(blind)))
        self.assertEqual(selected, reordered)
        self.assertTrue(selected["validation"])
        self.assertTrue(selected["train"])
        self.assertTrue(any(row["reason"] == "tutorial_also_in_blind_pool" for row in rejections))
        keys = ("recording_id", "publisher_speaker_id", "normalized_text")
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            for key in keys:
                self.assertFalse({row[key] for row in selected[left]} & {row[key] for row in selected[right]})

    def test_normalization_preserves_indic_marks_and_catches_prompt_variants(self):
        self.assertEqual(normalized_reference(" हिंदी, में AI है। "), "हिंदी में ai है")
        self.assertEqual(normalized_reference("किताबें"), "किताबें")
        self.assertEqual(normalized_reference("Open FILE!"), normalized_reference(" open file "))
        stats = script_statistics("हिंदी में English 123")
        self.assertEqual(stats["tokens_with_devanagari"], 2)
        self.assertEqual(stats["tokens_with_latin"], 1)
        self.assertTrue(stats["contains_both_scripts"])

    def test_publisher_provenance_retains_explicit_weak_label_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "clip.wav"
            audio.write_bytes(b"fixture-for-manifest-validation")
            candidate = dict(parse_row(wrapped_row("train", 1, 123, "हिंदी English"), "train"), split="train")
            row = manifest_row(candidate, "clip.wav", hashlib.sha256(audio.read_bytes()).hexdigest(), 32000, 16000)
            path = root / "train.jsonl"
            path.write_text(json.dumps(row), encoding="utf-8")
            self.assertEqual(row["reference_type"], "publisher_narrator_script")
            self.assertEqual(row["local_listening_review_status"], "not_reviewed")
            self.assertEqual(row["source_hash_scope"], "downloaded_publisher_segment_wav")
            self.assertEqual(row["license"], "CC-BY-SA-4.0")
            with self.assertRaisesRegex(ValueError, "allow-weak-labels"):
                load_manifest(path, "train")
            loaded = load_manifest(path, "train", allow_weak_labels=True)
            self.assertEqual(len(loaded), 1)
            validate_split_separation({"train": loaded})

    def test_cross_split_normalized_text_hash_is_checked(self):
        candidate = dict(parse_row(wrapped_row("train", 1, 123, "test text"), "train"), split="train")
        row = manifest_row(candidate, "a.wav", "hash_a", 32000, 16000)
        other = dict(row, id="other", source_id="other_source", publisher_speaker_id="456",
                     source_sha256="hash_b", audio_path="b.wav", split="validation")
        with self.assertRaisesRegex(ValueError, "normalized_text_sha256"):
            check_separation({"train": [row], "validation": [other]})


if __name__ == "__main__":
    unittest.main()
