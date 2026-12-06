#!/usr/bin/env python3
"""Compare completed, fixed MUCS prediction files without loading any model.

The starting checkpoint is supplied explicitly and checked against validation
WER/CER only. The six cohorts must contain exactly the same examples within
each split. Passing the metric gates makes a candidate eligible for the
separate browser-export parity check; this command does not deploy anything.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

try:
    from .asr_metrics import normalize_text, score_predictions
    from .evaluate_speech_candidates import generation_diagnostics, repetition_diagnostics, REPETITION_POLICY
    from .train_whisper_lora import file_digest, json_digest, utc_now, write_json
except ImportError:
    from asr_metrics import normalize_text, score_predictions
    from evaluate_speech_candidates import generation_diagnostics, repetition_diagnostics, REPETITION_POLICY
    from train_whisper_lora import file_digest, json_digest, utc_now, write_json


SCHEMA = "sara.mucs_experiment_comparison.v1"
MODELS = ("generic", "hindi", "trained")
SPLITS = ("validation", "blind")
PREFIX = [50258, 50276, 50359, 50363]
EOS = 50257
GENERATION_LIMIT = 256
GATES = {"generic_comparator_relative_wer_reduction": 0.05,
         "trained_vs_start_validation_relative_wer_reduction": 0.05,
         "trained_vs_start_blind_wer_reduction_percentage_points": 2.0,
         "cer_may_increase": False, "repetition_flags_may_increase": False,
         "generation_limit_flags_may_increase": False}
LIMITATIONS = [
    "Scores measure transcript agreement/error rates, not an accuracy percentage; WER can exceed 100%.",
    "The fixed sample is technical-tutorial Hindi-English speech and cannot establish conversational, accent, noisy-microphone, or user-voice robustness.",
    "Validation references are publisher narrator scripts with known possible timing and verbatim-transcription errors; no new human review is claimed.",
    "The publisher manually validated the blind references; the Hugging Face mirror was not independently audited against the original archive.",
    "Tutorial-recording groups are not verified physical speaker identities; recording separation does not prove speaker separation.",
    "The starting checkpoint is checked using validation only; this report cannot independently prove when every prior experiment or prediction occurred.",
    "Passing these model gates still requires the frozen browser-export transcript parity check before release.",
]


def read_jsonl(path):
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(value)
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def canonical_prediction(raw, sidecar_hash=None):
    for field in ("id", "source_id", "reference", "prediction"):
        if not isinstance(raw.get(field), str) or (field != "prediction" and not raw[field].strip()):
            raise ValueError(f"Prediction requires a string {field}")
    if not normalize_text(raw["reference"]):
        raise ValueError(f"{raw['id']}: empty normalized reference cannot support these gates")
    row_hash = raw.get("audio_sha256")
    if row_hash and sidecar_hash and row_hash != sidecar_hash:
        raise ValueError(f"{raw['id']}: row and sidecar audio hashes differ")
    nested = raw.get("generation", {})
    if not isinstance(nested, dict):
        raise ValueError(f"{raw['id']}: generation telemetry must be an object")
    supplied_cap = nested.get("hit_generation_limit", raw.get("hit_generation_limit"))
    if not isinstance(supplied_cap, bool):
        raise ValueError(f"{raw['id']}: missing boolean generation-limit telemetry")
    if "generated_token_ids" in raw:
        tokens = raw["generated_token_ids"]
        if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
            raise ValueError(f"{raw['id']}: invalid generated token IDs")
        generated = generation_diagnostics(tokens, PREFIX, EOS, GENERATION_LIMIT)
        if generated["hit_generation_limit"] != supplied_cap:
            raise ValueError(f"{raw['id']}: generation-limit flag disagrees with generated tokens")
        cap_evidence = "recomputed_from_full_decoder_tokens"
    else:
        # Trainer v2 supplies a missing-EOS flag, without the generated token IDs.
        # Under its fixed short-form decoding this is the available cap proxy.
        cap_evidence = "reported_missing_eos_proxy" if not nested else "reported_generation_telemetry"
    return {"id": raw["id"], "source_id": raw["source_id"],
            "reference": raw["reference"], "prediction": raw["prediction"],
            "audio_sha256": row_hash or sidecar_hash,
            "label_status": raw.get("label_status", "unspecified"),
            "cap_evidence": cap_evidence, "hit_generation_limit": supplied_cap,
            "metrics": score_predictions([raw["reference"]], [raw["prediction"]]),
            "repetition": repetition_diagnostics(raw["reference"], raw["prediction"])}


def load_predictions(path, split):
    path = Path(path).resolve()
    raw = read_jsonl(path)
    hashes = {}
    provenance = {"path": str(path), "sha256": file_digest(path), "sidecars": {}}
    run_path = path.parent / "run.json"
    if run_path.is_file():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if run.get("status") != "completed":
            raise ValueError(f"{path}: evaluator run is not completed")
        expected_split = "validation" if split == "validation" else "test"
        if run.get("data", {}).get("split") != expected_split:
            raise ValueError(f"{path}: evaluator split metadata differs")
        if split == "blind" and run.get("purpose") != "final-evaluation":
            raise ValueError(f"{path}: blind predictions lack final-evaluation purpose")
        decoding = run.get("decoding", {})
        for key, expected in {"num_beams": 1, "do_sample": False, "return_timestamps": False,
                              "max_new_tokens": GENERATION_LIMIT, "task": "transcribe"}.items():
            if decoding.get(key) != expected:
                raise ValueError(f"{path}: decoding {key} differs from frozen protocol")
        if decoding.get("language") not in {"hi", "hindi"} or run.get("prefix_token_ids") != PREFIX:
            raise ValueError(f"{path}: Hindi/transcribe decoder prefix differs")
        hashes = run.get("data", {}).get("audio_sha256", {})
        provenance.update(evaluation_purpose=run.get("purpose"), model=run.get("model"),
                          manifest_sha256=run.get("data", {}).get("manifest_sha256"))
        provenance["sidecars"]["run.json"] = file_digest(run_path)
    trainer_hashes = path.parent / "selected_audio_hashes.json"
    if trainer_hashes.is_file():
        trainer = json.loads(trainer_hashes.read_text(encoding="utf-8"))
        trainer = trainer.get("validation" if split == "validation" else "test", {})
        for key, value in trainer.items():
            if key in hashes and hashes[key] != value:
                raise ValueError(f"{path}: inconsistent audio-hash sidecars")
            hashes[key] = value
        provenance["sidecars"]["selected_audio_hashes.json"] = file_digest(trainer_hashes)
    trainer_config = path.parent / "run_config.json"
    if trainer_config.is_file():
        config = json.loads(trainer_config.read_text(encoding="utf-8"))
        if (config.get("language") not in {"hi", "hindi"}
                or config.get("generation_max_new_tokens") != GENERATION_LIMIT):
            raise ValueError(f"{path}: trainer decoding differs from frozen protocol")
        provenance["sidecars"]["run_config.json"] = file_digest(trainer_config)
        provenance["trainer_model"] = {key: config.get(key) for key in (
            "model_name", "resolved_model_revision", "max_steps", "label_prefix_policy")}
    metrics_path = path.with_name(path.name.replace("predictions.jsonl", "metrics.json"))
    if metrics_path != path and metrics_path.is_file():
        prior = json.loads(metrics_path.read_text(encoding="utf-8"))
        if prior.get("prediction_file_sha256") and prior["prediction_file_sha256"] != provenance["sha256"]:
            raise ValueError(f"{path}: predictions changed after their metrics were written")
        provenance["sidecars"][metrics_path.name] = file_digest(metrics_path)
    rows = [canonical_prediction(row, hashes.get(row.get("id"))) for row in raw]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate prediction IDs")
    return {row["id"]: row for row in rows}, provenance


def manifest_membership(path, split):
    if path is None:
        return None
    rows = read_jsonl(path)
    expected_split = "validation" if split == "validation" else "test"
    result = {}
    for row in rows:
        if row.get("split") != expected_split or row.get("id") in result:
            raise ValueError(f"{path}: unexpected split or duplicate manifest IDs")
        for field in ("id", "source_id", "text"):
            if not isinstance(row.get(field), str):
                raise ValueError(f"{path}: missing manifest {field}")
        result[row["id"]] = {"id": row["id"], "source_id": row["source_id"],
                             "reference": row["text"], "audio_sha256": row.get("audio_sha256")}
    return result


def validate_membership(cohorts, expected_count=32, manifests=None):
    report = {}
    for split in SPLITS:
        candidates = {name: cohorts[name][split] for name in MODELS}
        anchor = (manifests or {}).get(split) or candidates["generic"]
        if len(anchor) != expected_count:
            raise ValueError(f"{split}: expected {expected_count} frozen examples, found {len(anchor)}")
        for name, rows in candidates.items():
            if rows.keys() != anchor.keys():
                missing, extra = sorted(anchor.keys() - rows.keys()), sorted(rows.keys() - anchor.keys())
                raise ValueError(f"{name}/{split}: cohort membership differs; missing={missing[:3]}, extra={extra[:3]}")
        hash_coverage = {name: sum(bool(row.get("audio_sha256")) for row in rows.values())
                         for name, rows in candidates.items()}
        for clip_id, reference in anchor.items():
            group = [reference] + [rows[clip_id] for rows in candidates.values()]
            for field in ("reference", "source_id"):
                if len({row[field] for row in group}) != 1:
                    raise ValueError(f"{split}/{clip_id}: {field} differs between models or manifest")
            if len({row["audio_sha256"] for row in group if row.get("audio_sha256")}) > 1:
                raise ValueError(f"{split}/{clip_id}: audio hashes differ")
        report[split] = {"samples": len(anchor), "sample_ids": sorted(anchor),
                         "frozen_manifest_checked": bool((manifests or {}).get(split)),
                         "audio_hash_coverage": hash_coverage,
                         "recording_groups": len({row["source_id"] for row in anchor.values()}),
                         "membership_sha256": json_digest([
                             {key: row.get(key) for key in ("id", "source_id", "reference", "audio_sha256")}
                             for _, row in sorted(anchor.items())])}
    left, right = cohorts["generic"]["validation"], cohorts["generic"]["blind"]
    for field in ("id", "source_id", "audio_sha256"):
        if {row[field] for row in left.values() if row.get(field)} & {row[field] for row in right.values() if row.get(field)}:
            raise ValueError(f"Validation/blind overlap in {field}")
    if {normalize_text(row["reference"]) for row in left.values()} & {normalize_text(row["reference"]) for row in right.values()}:
        raise ValueError("Validation/blind normalized reference overlap")
    return report


def score_cohort(rows):
    ordered = [row for _, row in sorted(rows.items())]
    result = score_predictions([row["reference"] for row in ordered], [row["prediction"] for row in ordered])
    if any(result["normalized"][key] is None for key in ("wer_percent", "cer_percent")):
        raise ValueError("Undefined corpus error rates cannot support a release decision")
    result.update(repetition_flags=sum(row["repetition"]["repetition_flag"] for row in ordered),
                  generation_limit_flags=sum(row["hit_generation_limit"] for row in ordered),
                  cap_evidence_counts=dict(Counter(row["cap_evidence"] for row in ordered)),
                  label_status_counts=dict(Counter(row["label_status"] for row in ordered)),
                  repetition_policy=REPETITION_POLICY,
                  aggregation="total edits / total reference units, not mean per-clip error rate")
    return result


def gate_against(candidate, comparator, *, blind_absolute=False):
    checks = {}
    for split in SPLITS:
        cand, base = candidate[split], comparator[split]
        cw, bw = cand["normalized"]["wer_percent"], base["normalized"]["wer_percent"]
        if blind_absolute and split == "blind":
            required = GATES["trained_vs_start_blind_wer_reduction_percentage_points"]
            achieved = bw - cw
            wer_pass = achieved >= required - 1e-10
            method = "absolute_percentage_point_reduction"
        else:
            required = GATES["trained_vs_start_validation_relative_wer_reduction"] if blind_absolute else GATES["generic_comparator_relative_wer_reduction"]
            achieved = (bw - cw) / bw if bw > 0 else None
            wer_pass = achieved is not None and achieved >= required - 1e-10
            method = "relative_reduction"
        split_checks = {
            "wer": {"passed": wer_pass, "method": method, "required": required, "achieved": achieved,
                    "comparator_wer_percent": bw, "candidate_wer_percent": cw},
            "cer_nonworse": cand["normalized"]["cer_percent"] <= base["normalized"]["cer_percent"] + 1e-10,
            "repetition_flags_nonworse": cand["repetition_flags"] <= base["repetition_flags"],
            "generation_limit_flags_nonworse": cand["generation_limit_flags"] <= base["generation_limit_flags"],
        }
        split_checks["passed"] = (wer_pass and split_checks["cer_nonworse"] and
                                  split_checks["repetition_flags_nonworse"] and split_checks["generation_limit_flags_nonworse"])
        checks[split] = split_checks
    return {"passed": all(checks[split]["passed"] for split in SPLITS), "splits": checks}


def select_start_from_validation(scores):
    keys = {name: (scores[name]["validation"]["normalized"]["wer_percent"],
                   scores[name]["validation"]["normalized"]["cer_percent"]) for name in ("generic", "hindi")}
    return [name for name, key in keys.items() if key == min(keys.values())]


def decide(scores, selected_start):
    if selected_start not in select_start_from_validation(scores):
        raise ValueError("Recorded starting checkpoint disagrees with validation-only WER/CER selection")
    checks = {"hindi_vs_generic": gate_against(scores["hindi"], scores["generic"]),
              "trained_vs_generic": gate_against(scores["trained"], scores["generic"]),
              "trained_vs_selected_start": gate_against(scores["trained"], scores[selected_start], blind_absolute=True)}
    if checks["trained_vs_generic"]["passed"] and checks["trained_vs_selected_start"]["passed"]:
        candidate, reason = "trained", "Trained checkpoint passes both the generic comparator gate and the adaptation gate."
    elif selected_start == "hindi" and checks["hindi_vs_generic"]["passed"]:
        candidate, reason = "hindi", "Retain the independently evaluated Hindi starting checkpoint; the trained checkpoint does not clear all required gates."
    else:
        candidate, reason = "generic", "No candidate clears all required replacement gates; preserve the current generic recognizer."
    return {"selected_start": selected_start, "selection_basis": "validation WER, then validation CER; blind excluded",
            "gates": checks, "candidate": candidate, "reason": reason,
            "action": "retain_current_model" if candidate == "generic" else "evaluate_browser_export_parity",
            "browser_export_parity": "not_assessed_by_this_command", "publication_performed": False}


def clip_changes(candidate, comparator):
    rows, counts = [], {unit: {"improved": 0, "unchanged": 0, "worsened": 0} for unit in ("word", "character")}
    for clip_id in sorted(comparator):
        before, after = comparator[clip_id]["metrics"]["normalized"], candidate[clip_id]["metrics"]["normalized"]
        changes = {}
        for unit in counts:
            delta = after[unit + "_edits"] - before[unit + "_edits"]
            label = "improved" if delta < 0 else "worsened" if delta > 0 else "unchanged"
            counts[unit][label] += 1
            changes[unit + "_edit_delta"] = delta
        rows.append({"id": clip_id, **changes})
    return {"counts": counts, "definition": "fewer/equal/more normalized edit operations on each identical reference",
            "per_clip": rows}


def render_markdown(report):
    decision = report["decision"]
    lines = ["# SARA fixed speech experiment comparison", "", f"**Decision: {decision['candidate']}.** {decision['reason']}", "",
             f"Recorded starting checkpoint: **{decision['selected_start']}**. Selection is verified using validation WER, then CER.", "",
             "## Reference agreement", "", "WER and CER are percentages; lower is better. Counts are corpus-weighted. Repetition and limit columns count clips.", "",
             "| Split | Model | WER % | CER % | Repetition flags | Limit flags |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for split in SPLITS:
        for model in MODELS:
            score = report["scores"][model][split]
            lines.append(f"| {split} | {model} | {score['normalized']['wer_percent']:.4f} | {score['normalized']['cer_percent']:.4f} | {score['repetition_flags']} | {score['generation_limit_flags']} |")
    lines += ["", "## Frozen gates", "", "| Comparison | Validation | Blind | Combined |", "| --- | --- | --- | --- |"]
    for name, gate in decision["gates"].items():
        outcomes = ["pass" if gate["splits"][split]["passed"] else "fail" for split in SPLITS]
        lines.append(f"| {name} | {outcomes[0]} | {outcomes[1]} | {'pass' if gate['passed'] else 'fail'} |")
    lines += ["", "Each replacement needs at least 5% relative WER reduction against generic Base on both splits, with nonworse CER, repetition flags, and limit flags. The trained checkpoint additionally needs at least 5% relative validation WER reduction and 2 percentage points lower blind WER against its selected start, with those diagnostics nonworse on both splits.", "",
              "## Changes by clip", "", "Counts compare normalized word-edit operations per clip; equal counts can still reflect different errors.", "",
              "| Comparison | Split | Improved | Unchanged | Worsened |", "| --- | --- | ---: | ---: | ---: |"]
    for name, splits in report["clip_changes"].items():
        for split in SPLITS:
            values = splits[split]["counts"]["word"]
            lines.append(f"| {name} | {split} | {values['improved']} | {values['unchanged']} | {values['worsened']} |")
    lines += ["", "The JSON report also contains character-edit counts and all per-clip edit deltas.", "", "## Cohort integrity", ""]
    for split in SPLITS:
        cohort = report["membership"][split]
        lines.append(f"- {split}: {cohort['samples']} identical IDs and references across all models; {cohort['recording_groups']} tutorial groups; audio hash coverage {cohort['audio_hash_coverage']}.")
    lines += ["", "## Scope and remaining release check", ""] + ["- " + value for value in report["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for model in MODELS:
        for split in SPLITS:
            parser.add_argument(f"--{model}-{split}", type=Path, required=True)
    parser.add_argument("--selected-start", choices=("generic", "hindi"), required=True)
    parser.add_argument("--validation-manifest", type=Path)
    parser.add_argument("--blind-manifest", type=Path)
    parser.add_argument("--expected-count", type=int, default=32)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("MUCS_EXPERIMENT_PROTOCOL.md"))
    parser.add_argument("--frozen-experiment", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.expected_count < 1 or args.output_dir.exists():
        raise ValueError("Expected count must be positive and output directory must be new")
    protocol_hash = file_digest(args.protocol)
    if args.frozen_experiment:
        frozen = json.loads(args.frozen_experiment.read_text(encoding="utf-8"))
        if frozen.get("files", {}).get("training/MUCS_EXPERIMENT_PROTOCOL.md") != protocol_hash:
            raise ValueError("Protocol no longer matches the frozen experiment")
    cohorts, inputs = {}, {}
    for model in MODELS:
        cohorts[model], inputs[model] = {}, {}
        for split in SPLITS:
            cohorts[model][split], inputs[model][split] = load_predictions(getattr(args, f"{model}_{split}"), split)
    manifests = {split: manifest_membership(getattr(args, f"{split}_manifest"), split) for split in SPLITS}
    membership = validate_membership(cohorts, args.expected_count, manifests)
    scores = {model: {split: score_cohort(cohorts[model][split]) for split in SPLITS} for model in MODELS}
    decision = decide(scores, args.selected_start)
    changes = {}
    for name, candidate, comparator in (("hindi_vs_generic", "hindi", "generic"),
                                        ("trained_vs_generic", "trained", "generic"),
                                        ("trained_vs_selected_start", "trained", args.selected_start)):
        changes[name] = {split: clip_changes(cohorts[candidate][split], cohorts[comparator][split]) for split in SPLITS}
    report = {"schema": SCHEMA, "created_at_utc": utc_now(), "protocol": str(args.protocol.resolve()),
              "protocol_sha256": protocol_hash, "gate_policy": GATES, "inputs": inputs,
              "membership": membership, "scores": scores, "decision": decision,
              "clip_changes": changes, "limitations": LIMITATIONS,
              "source_sha256": file_digest(__file__)}
    if args.frozen_experiment:
        report["frozen_experiment_sha256"] = file_digest(args.frozen_experiment)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "comparison.json", report)
    (args.output_dir / "comparison.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"event": "comparison_complete", "output_dir": str(args.output_dir.resolve()),
                      "decision": decision}, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
