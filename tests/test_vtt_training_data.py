"""Data-boundary and checkpoint tests for the weak-label STT preparer."""
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
import wave

from training.prepare_vtt_dataset import (
    ChunkConfig, Cue, assert_export_allowed, build_parser, candidate_chunks,
    parse_vtt, prepare, resolve_splits, select_candidates, sha256_file,
)


class CaptionBoundaryTests(unittest.TestCase):
    def test_vtt_preserves_script_words_and_raw_markup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "captions.vtt"
            path.write_text("\ufeffWEBVTT\nKind: captions\n\nNOTE ignored metadata\ncomment\n\n"
                            "cue-a\n00:01.000 --> 00:03.000 align:start position:0%\n"
                            "कि दुनिया &amp; <c.green>English</c>\nअभी चल रही है\n\n"
                            "00:00:03.000 --> 00:00:05.000\nदूसरे शब्द वही रहेंगे\n", encoding="utf-8")
            cues = parse_vtt(path)
        self.assertEqual((cues[0].start_ms, cues[0].end_ms), (1000, 3000))
        self.assertEqual(cues[0].identifier, "cue-a")
        self.assertEqual(cues[0].text, "कि दुनिया & English अभी चल रही है")
        self.assertIn("<c.green>", cues[0].text_raw)
        self.assertEqual(cues[1].text, "दूसरे शब्द वही रहेंगे")

    def test_malformed_or_reversed_cues_are_not_silently_accepted(self):
        for timing in ("00:99.000 --> 01:00.000", "00:03.000 --> 00:02.000", "00:01 --> 00:02"):
            with self.subTest(timing=timing), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad.vtt"
                path.write_text(f"WEBVTT\n\n{timing}\nspeech\n")
                with self.assertRaises(ValueError): parse_vtt(path)

    @staticmethod
    def source(duration=20):
        return {"source_id": "yt_example", "video_id": "example", "sha256": "a"*64,
                "vtt_sha256": "b"*64, "duration_seconds": duration}

    @staticmethod
    def cues(count=10):
        return [Cue(i+1, i*2000, (i+1)*2000, f"शब्द{i+1} अब यह वाक्य है", f"शब्द{i+1} अब यह वाक्य है")
                for i in range(count)]

    @staticmethod
    def config():
        return ChunkConfig(intro_ms=0, outro_ms=0, min_clip_ms=4000,
                           min_preferred_ms=4000, preferred_limit_ms=6000, max_clip_ms=8000)

    def test_annotation_and_neighbors_never_get_merged_across(self):
        cues = self.cues()
        cues[4] = replace(cues[4], text="[संगीत]", text_raw="[संगीत]")
        rows, summary = candidate_chunks(self.source(), cues, self.config(), "train")
        self.assertEqual(summary["excluded_cues_including_neighbors"], 3)
        forbidden = {"example_000004", "example_000005", "example_000006"}
        self.assertTrue(rows)
        self.assertTrue(all(not forbidden.intersection(row["cue_ids"]) for row in rows))
        self.assertTrue(all(row["end_ms"] <= 6000 or row["start_ms"] >= 12000 for row in rows))
        self.assertTrue(all(row["reviewed"] is False and row["audio_alignment_status"] == "not_checked" for row in rows))

    def test_endpoint_overrun_is_excluded_whole_not_clamped(self):
        cues = self.cues(6)
        cues[-1] = replace(cues[-1], end_ms=13000, text="यह शब्द कभी काटना नहीं", text_raw="यह शब्द कभी काटना नहीं")
        rows, summary = candidate_chunks(self.source(duration=12), cues, self.config(), "test")
        self.assertEqual(summary["direct_rejected_cue_reasons"]["past_audio_endpoint"], 1)
        self.assertTrue(rows)
        self.assertTrue(all("example_000006" not in row["cue_ids"] and row["end_ms"] <= 12000 for row in rows))
        self.assertEqual(cues[-1].end_ms, 13000)
        self.assertNotIn("काटना", " ".join(row["text"] for row in rows))

    def test_overlapping_cues_are_not_used_as_independent_training_spans(self):
        cues = self.cues()
        cues[4] = replace(cues[4], start_ms=7500)
        rows, summary = candidate_chunks(self.source(), cues, self.config(), "train")
        self.assertEqual(summary["direct_rejected_cue_reasons"]["overlapping_cue"], 2)
        self.assertTrue(all("example_000004" not in r["cue_ids"] and "example_000005" not in r["cue_ids"] for r in rows))


class SplitAndPermissionTests(unittest.TestCase):
    def test_source_aliases_cannot_leak_between_splits(self):
        sources = [{"video_id": "a", "source_id": "yt_a", "sha256": "a"*64}]
        with self.assertRaisesRegex(ValueError, "split leakage"):
            resolve_splits(sources, {"train": ["a"], "test": ["yt_a"]})

    def test_same_audio_under_two_ids_cannot_cross_splits(self):
        sources = [{"video_id": vid, "source_id": "yt_"+vid, "sha256": "a"*64} for vid in ("a", "b")]
        with self.assertRaisesRegex(ValueError, "Identical source audio"):
            resolve_splits(sources, {"a": "train", "b": "validation"})

    def test_explicit_weak_label_flag_and_permission_are_both_required(self):
        row = {"source_id": "yt_a", "stt_allowed": True, "rights_reference": "user-declaration:example"}
        with self.assertRaisesRegex(ValueError, "allow-weak-labels"):
            assert_export_allowed([row], False)
        with self.assertRaisesRegex(ValueError, "Missing explicit STT permission"):
            assert_export_allowed([{**row, "stt_allowed": False}], True)
        with self.assertRaisesRegex(ValueError, "Missing explicit STT permission"):
            assert_export_allowed([{**row, "rights_reference": ""}], True)
        assert_export_allowed([row], True)

    def test_seeded_selection_is_balanced_and_independent_of_input_order(self):
        rows = [{"id": f"{source}_{i:03d}", "video_id": source, "source_id": "yt_"+source,
                 "split": "train", "start_ms": i*1000} for source in ("a", "b") for i in range(10)]
        first = select_candidates(rows, 42, train_per_source=3)
        second = select_candidates(list(reversed(rows)), 42, train_per_source=3)
        self.assertEqual(first, second)
        self.assertEqual([sum(r["video_id"] == source for r in first) for source in ("a", "b")], [3, 3])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required for real PCM export")
class WavCheckpointTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        source = root / "source.wav"
        # A generated 44.1 kHz stereo signal exercises resampling and downmixing.
        with wave.open(str(source), "wb") as handle:
            handle.setnchannels(2); handle.setsampwidth(2); handle.setframerate(44100)
            frames = bytearray()
            for i in range(8 * 44100):
                value = int(1000*math.sin(2*math.pi*440*i/44100))
                frames.extend(struct.pack("<hh", value, value))
            handle.writeframes(frames)
        vtt = root / "source.vtt"
        vtt.write_text("WEBVTT\n\n" + "\n\n".join(
            f"00:00:{i:02d}.000 --> 00:00:{i+2:02d}.000\nयह मूल वाक्य अपनी जगह पर है"
            for i in range(0, 8, 2)), encoding="utf-8")
        manifest = root / "sources.jsonl"
        manifest.write_text(json.dumps({"source_id": "yt_example", "video_id": "example",
            "audio_path": "source.wav", "vtt_path": "source.vtt", "sha256": sha256_file(source),
            "vtt_sha256": sha256_file(vtt)}) + "\n")
        splits = root / "splits.json"; splits.write_text(json.dumps({"example": "train"}))
        permissions = root / "permissions.json"
        permissions.write_text(json.dumps({"evidence_text": "Test fixture permission", "documentary_evidence_verified": False,
            "sources": [{"source_id": "yt_example", "video_id": "example", "stt_allowed": True,
                         "rights_reference": "generated-test-fixture", "rights_evidence_status": "test_fixture"}]}))
        argv = ["--source-manifest", str(manifest), "--splits", str(splits), "--output-dir", str(root/"prepared"),
                "--intro-seconds", "0", "--outro-seconds", "0", "--workers", "1", "--allow-weak-labels"]
        return root, source, vtt, permissions, argv

    def test_missing_permission_does_not_export_training_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _, _, _, argv = self.fixture(directory)
            with self.assertRaisesRegex(ValueError, "Missing explicit STT permission"):
                prepare(build_parser().parse_args(argv))
            self.assertFalse((root/"prepared/train.jsonl").exists())
            self.assertEqual(list((root/"prepared").rglob("*.wav")), [])

    def test_exact_frames_resume_and_changed_source_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source, vtt, permission, argv = self.fixture(directory)
            argv += ["--permissions", str(permission)]
            original_audio, original_vtt = sha256_file(source), sha256_file(vtt)
            first = prepare(build_parser().parse_args(argv))
            self.assertEqual(first["exported_count"], 1)
            row = json.loads((root/"prepared/train.jsonl").read_text().strip())
            wav = root/"prepared"/row["audio_path"]
            with wave.open(str(wav), "rb") as handle:
                self.assertEqual((handle.getframerate(), handle.getnchannels(), handle.getnframes()), (16000, 1, 128000))
            self.assertEqual(row["dataset_status"], "experimental_weak_labels")
            self.assertFalse(row["reviewed"])
            self.assertFalse(row["documentary_evidence_verified"])
            before = wav.stat().st_mtime_ns
            second = prepare(build_parser().parse_args(argv))
            self.assertEqual(second["reused_wav_count"], 1)
            self.assertEqual(wav.stat().st_mtime_ns, before)
            self.assertEqual((sha256_file(source), sha256_file(vtt)), (original_audio, original_vtt))
            with source.open("r+b") as handle:
                handle.seek(-2, 2); handle.write(b"\x01\x01")
            with self.assertRaisesRegex(ValueError, "checksum changed"):
                prepare(build_parser().parse_args(argv))
            self.assertEqual(wav.stat().st_mtime_ns, before)


if __name__ == "__main__":
    unittest.main()
