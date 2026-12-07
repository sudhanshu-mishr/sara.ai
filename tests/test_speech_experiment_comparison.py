import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from training.compare_speech_experiment import (
    canonical_prediction, decide, gate_against, main, validate_membership,
)


def score(wer, cer=20.0, repetition=0, caps=0):
    return {"normalized": {"wer_percent": wer, "cer_percent": cer},
            "repetition_flags": repetition, "generation_limit_flags": caps}


def scores(generic=(100.0, 100.0), hindi=(90.0, 90.0), trained=(85.0, 88.0)):
    return {name: {split: score(value) for split, value in zip(("validation", "blind"), values)}
            for name, values in (("generic", generic), ("hindi", hindi), ("trained", trained))}


def prediction(clip_id, source, reference, hypothesis, audio_hash=None, evaluator=False):
    row = {"id": clip_id, "source_id": source, "reference": reference,
           "prediction": hypothesis, "label_status": "publisher_reference"}
    if evaluator:
        row["generation"] = {"hit_generation_limit": False}
    else:
        row["hit_generation_limit"] = False
    if audio_hash:
        row["audio_sha256"] = audio_hash
    return row


def cohorts():
    result = {}
    for model in ("generic", "hindi", "trained"):
        result[model] = {}
        for split in ("validation", "blind"):
            row = canonical_prediction(prediction(split, split + "_recording", split + " reference",
                                                   "output", audio_hash=split + "_hash"))
            result[model][split] = {row["id"]: row}
    return result


class ComparisonGateTests(unittest.TestCase):
    def test_exact_relative_and_absolute_boundaries(self):
        candidate = {"validation": score(95), "blind": score(98)}
        reference = {"validation": score(100), "blind": score(100)}
        self.assertTrue(gate_against(candidate, reference, blind_absolute=True)["passed"])
        candidate["blind"] = score(98.001)
        self.assertFalse(gate_against(candidate, reference, blind_absolute=True)["passed"])
        candidate["blind"] = score(95)
        self.assertTrue(gate_against(candidate, reference)["passed"])
        candidate["validation"] = score(95.001)
        self.assertFalse(gate_against(candidate, reference)["passed"])

    def test_zero_error_comparator_cannot_claim_relative_improvement(self):
        values = {"validation": score(0, 0), "blind": score(0, 0)}
        gate = gate_against(values, values)
        self.assertFalse(gate["passed"])
        self.assertIsNone(gate["splits"]["validation"]["wer"]["achieved"])

    def test_training_must_pass_both_gates(self):
        self.assertEqual(decide(scores(), "hindi")["candidate"], "trained")
        fallback = decide(scores(hindi=(80, 80), trained=(79, 78)), "hindi")
        self.assertEqual(fallback["candidate"], "hindi")
        self.assertTrue(fallback["gates"]["trained_vs_generic"]["passed"])
        self.assertFalse(fallback["gates"]["trained_vs_selected_start"]["passed"])

    def test_blind_failure_retains_generic(self):
        decision = decide(scores(hindi=(90, 96), trained=(85, 95)), "hindi")
        self.assertEqual(decision["candidate"], "generic")
        self.assertEqual(decision["action"], "retain_current_model")

    def test_cer_repetition_or_cap_regression_blocks_training(self):
        for split, key, value in (("validation", "repetition_flags", 1),
                                   ("blind", "generation_limit_flags", 1),
                                   ("blind", "cer_percent", 20.01)):
            with self.subTest(split=split, metric=key):
                data = scores()
                target = data["trained"][split]["normalized"] if key == "cer_percent" else data["trained"][split]
                target[key] = value
                self.assertEqual(decide(data, "hindi")["candidate"], "hindi")

    def test_start_selection_never_uses_blind_scores(self):
        data = scores(generic=(100, 10), hindi=(90, 100), trained=(85, 90))
        with self.assertRaisesRegex(ValueError, "validation-only"):
            decide(data, "generic")
        self.assertEqual(decide(data, "hindi")["selected_start"], "hindi")


class ComparisonIntegrityTests(unittest.TestCase):
    def test_missing_clip_and_changed_reference_or_audio_are_rejected(self):
        for alteration in ("missing", "reference", "audio"):
            with self.subTest(alteration=alteration):
                data = cohorts()
                row = data["trained"]["validation"]["validation"]
                if alteration == "missing":
                    data["trained"]["validation"] = {}
                elif alteration == "reference":
                    row["reference"] += " "  # Even normalization-equivalent edits are not accepted.
                else:
                    row["audio_sha256"] = "different_audio"
                with self.assertRaises(ValueError):
                    validate_membership(data, expected_count=1)

    def test_hash_absence_is_reported_without_inventing_verification(self):
        data = cohorts()
        data["trained"]["validation"]["validation"]["audio_sha256"] = None
        report = validate_membership(data, expected_count=1)
        self.assertEqual(report["validation"]["audio_hash_coverage"]["trained"], 0)
        with self.assertRaisesRegex(ValueError, "expected 2"):
            validate_membership(data, expected_count=2)

    def test_stored_metrics_are_ignored_and_cap_evidence_is_required(self):
        raw = prediction("a", "recording", "a b", "a c")
        raw["metrics"] = {"normalized": {"wer_percent": 0}}
        row = canonical_prediction(raw)
        self.assertEqual(row["metrics"]["normalized"]["wer_percent"], 50)
        del raw["hit_generation_limit"]
        with self.assertRaisesRegex(ValueError, "telemetry"):
            canonical_prediction(raw)

    def test_full_cli_accepts_both_schemas_and_writes_reviewable_decision(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = ["--selected-start", "hindi", "--expected-count", "2", "--output-dir", str(root / "report")]
            for model in ("generic", "hindi", "trained"):
                for split in ("validation", "blind"):
                    rows = []
                    for index in range(2):
                        ref = f"{split} reference {index}"
                        hypothesis = "wrong words" if model == "generic" else ref
                        rows.append(prediction(f"{split}_{index}", f"{split}_recording", ref, hypothesis,
                                               audio_hash=f"{split}_hash_{index}", evaluator=model != "trained"))
                    path = root / f"{model}_{split}.jsonl"
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                    args.extend([f"--{model}-{split}", str(path)])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
            result = json.loads((root / "report/comparison.json").read_text())
            self.assertEqual(result["decision"]["candidate"], "hindi")
            self.assertFalse(result["decision"]["publication_performed"])
            self.assertEqual(result["clip_changes"]["hindi_vs_generic"]["blind"]["counts"]["word"]["improved"], 2)
            self.assertIn("## Cohort integrity", (root / "report/comparison.md").read_text())


if __name__ == "__main__":
    unittest.main()
