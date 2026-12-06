#!/usr/bin/env python3
"""Evaluate a fixed Whisper candidate without training or changing its weights.

Checkpoint selection uses every row of a frozen validation manifest. Test/blind
data is rejected unless --purpose final-evaluation is explicitly supplied.
The default is offline; --allow-download permits a missing pinned base model.
Reports describe reference agreement, not an accuracy percentage.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import time

try:
    from .asr_metrics import normalize_text, score_predictions
    from .train_whisper_lora import (configure_whisper_tokenizer, file_digest,
                                    is_weak, json_digest, load_manifest,
                                    selected_digest, utc_now, write_json)
    from .transcribe import read_adapter_reference
    from .whisper_suppression import apply_suppression_policy
except ImportError:
    from asr_metrics import normalize_text, score_predictions
    from train_whisper_lora import (configure_whisper_tokenizer, file_digest,
                                   is_weak, json_digest, load_manifest,
                                   selected_digest, utc_now, write_json)
    from transcribe import read_adapter_reference
    from whisper_suppression import apply_suppression_policy


SCHEMA = "sara.whisper_candidate_evaluation.v1"
REPETITION_POLICY = "normalized_word_trigrams_reference_adjusted.v1"


def validate_evaluation_scope(rows, purpose, split):
    """Reject held-out selection even if someone relabels blind rows validation."""
    if purpose not in {"checkpoint-selection", "final-evaluation"}:
        raise ValueError(f"Unknown evaluation purpose: {purpose}")
    if split not in {"validation", "test"}:
        raise ValueError("Evaluation supports validation or test, never training data")
    if purpose == "checkpoint-selection" and split != "validation":
        raise ValueError("Checkpoint selection requires the validation split")
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"{row.get('id')}: manifest split differs from {split}")
        origin = " ".join(str(row.get(key, "")) for key in (
            "dataset", "original_public_split", "source_key", "reference_type", "id"
        )).casefold()
        held_out = ("blind" in origin or
                    str(row.get("original_public_split", "")).casefold() in {"test", "testing"})
        if purpose == "checkpoint-selection" and held_out:
            raise ValueError(f"{row.get('id')}: held-out data cannot select a checkpoint; "
                             "reserve it for --purpose final-evaluation after training")


def generation_diagnostics(sequence, prefix_tokens, eos_token_id, maximum):
    """Structured Whisper sequences retain their prompt and EOS (batch size 1)."""
    sequence = sequence.tolist() if hasattr(sequence, "tolist") else list(sequence)
    prefix = list(prefix_tokens)
    if sequence[:len(prefix)] != prefix:
        raise ValueError(f"Generated decoder prefix differs: expected {prefix}, "
                         f"received {sequence[:len(prefix)]}")
    generated = sequence[len(prefix):]
    if not generated or len(generated) > maximum:
        raise ValueError("Generation returned no new tokens or exceeded its declared budget")
    ended = generated[-1] == eos_token_id
    if eos_token_id in generated[:-1]:
        raise ValueError("Unexpected tokens after EOS in single-example generation")
    at_budget = len(generated) == maximum
    return {
        "decoder_prefix_verified": True,
        "returned_sequence_tokens": len(sequence),
        "generated_tokens_including_eos": len(generated),
        "generated_content_tokens": len(generated) - int(ended),
        "ended_with_eos": ended,
        "generation_budget_exhausted": at_budget,
        "hit_generation_limit": at_budget and not ended,
        "stopped_without_eos": not ended,
        "termination": "eos" if ended else "token_budget" if at_budget else "stopped_without_eos",
    }


def repetition_statistics(text):
    words = normalize_text(text).split()
    trigrams = Counter(tuple(words[i:i + 3]) for i in range(max(0, len(words) - 2)))
    total = sum(trigrams.values())
    repeated = sum(count - 1 for count in trigrams.values())
    return {
        "words": len(words), "trigrams": total,
        "repeated_trigram_occurrences": repeated,
        "repeated_trigram_fraction": repeated / total if total else 0.0,
        "maximum_trigram_occurrences": max(trigrams.values(), default=0),
    }


def repetition_diagnostics(reference, hypothesis):
    ref, hyp = repetition_statistics(reference), repetition_statistics(hypothesis)
    excess = hyp["repeated_trigram_fraction"] - ref["repeated_trigram_fraction"]
    # This is a fixed heuristic flag, not a claim that all repeated speech is bad.
    flag = (hyp["words"] >= 12 and hyp["repeated_trigram_fraction"] >= 0.35
            and excess >= 0.20 and hyp["maximum_trigram_occurrences"] >= 3)
    return {"policy": REPETITION_POLICY, "reference": ref, "hypothesis": hyp,
            "repeated_trigram_fraction_excess": excess, "repetition_flag": flag}


def summarize_predictions(predictions):
    if not predictions:
        raise ValueError("Cannot score an empty evaluation")
    result = score_predictions([row["reference"] for row in predictions],
                               [row["prediction"] for row in predictions])
    result["aggregation"] = "corpus edit counts divided by corpus reference counts; not mean clip WER"
    result["diagnostics"] = {
        "repetition_policy": REPETITION_POLICY,
        "repetition_flags": sum(row["repetition"]["repetition_flag"] for row in predictions),
        "generation_limit_flags": sum(row["generation"]["hit_generation_limit"] for row in predictions),
        "stopped_without_eos": sum(row["generation"]["stopped_without_eos"] for row in predictions),
        "empty_predictions": sum(not normalize_text(row["prediction"]) for row in predictions),
        "normalized_exact_matches": sum(normalize_text(row["reference"]) == normalize_text(row["prediction"])
                                        for row in predictions),
        "total_generated_tokens_including_eos": sum(row["generation"]["generated_tokens_including_eos"]
                                                    for row in predictions),
    }
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--purpose", choices=("checkpoint-selection", "final-evaluation"),
                        default="checkpoint-selection")
    parser.add_argument("--split", choices=("validation", "test"),
                        help="Default: validation for selection, test for final evaluation")
    parser.add_argument("--expected-manifest-sha256", help="Optional frozen manifest hash assertion")
    parser.add_argument("--model-name", required=True,
                        help="Pinned Hugging Face ID, local merged model, or local LoRA checkpoint")
    parser.add_argument("--revision", help="Required immutable 40-character SHA for a Hub model")
    parser.add_argument("--base-model", help="Optional local adapter base-model ID override")
    parser.add_argument("--base-revision", help="Optional immutable adapter base revision override")
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New output directory; existing reports are never overwritten")
    parser.add_argument("--language", choices=("hi", "hindi"), default="hi")
    parser.add_argument("--generation-max-new-tokens", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--suppression-policy", choices=("checkpoint", "whisper-standard-v1"),
                        default="checkpoint", help="Keep checkpoint suppression, or opt into the pinned upstream 88-token policy")
    parser.add_argument("--allow-weak-labels", action="store_true")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate manifest/audio and print hashes without loading any model")
    return parser


def preflight(args):
    import numpy as np
    import soundfile as sf

    if args.cpu_threads < 1 or args.generation_max_new_tokens < 1:
        raise ValueError("CPU threads and generation budget must be positive")
    split = args.split or ("validation" if args.purpose == "checkpoint-selection" else "test")
    rows = load_manifest(args.manifest, split, args.allow_weak_labels)
    validate_evaluation_scope(rows, args.purpose, split)
    manifest_hash = file_digest(args.manifest)
    if args.expected_manifest_sha256 and manifest_hash != args.expected_manifest_sha256:
        raise ValueError("Manifest differs from --expected-manifest-sha256")
    local_model = Path(args.model_name).is_dir()
    if not local_model and not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision or ""):
        raise ValueError("Hub candidates require --revision with an immutable 40-character commit SHA")
    hashes = {}
    for row in rows:
        path = row["_audio_absolute"]
        hashes[row["id"]] = file_digest(path)
        if row.get("audio_sha256") and row["audio_sha256"] != hashes[row["id"]]:
            raise ValueError(f"{row['id']}: audio SHA256 differs from the manifest")
        info = sf.info(path)
        if info.samplerate != 16000 or info.channels != 1 or not 0 < info.frames <= 480000:
            raise ValueError(f"{row['id']}: expected nonempty mono 16 kHz audio of at most 30 seconds")
        samples, rate = sf.read(path, dtype="float32")
        if not np.isfinite(samples).all() or abs(len(samples) / rate - row["duration_seconds"]) > 0.08:
            raise ValueError(f"{row['id']}: non-finite samples or duration differs from the manifest")
    data = {"manifest": str(args.manifest.resolve()), "manifest_sha256": manifest_hash,
            "selected_sha256": selected_digest(rows), "audio_sha256": hashes,
            "audio_set_sha256": json_digest(hashes), "samples": len(rows), "split": split,
            "sample_ids": [row["id"] for row in rows],
            "recording_groups": len({row["source_id"] for row in rows}),
            "duration_seconds": sum(row["duration_seconds"] for row in rows),
            "label_status_counts": dict(Counter(row["label_status"] for row in rows)),
            "reference_type_counts": dict(Counter(row.get("reference_type", "unspecified") for row in rows)),
            "weak_or_unverified_examples": sum(is_weak(row) for row in rows),
            "selection": "all frozen manifest rows in manifest order; no predictions used for filtering",
            "speaker_disjoint_verified": False}
    return rows, data


def load_candidate(args):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    common = {"trust_remote_code": False, "token": False,
              "local_files_only": not args.allow_download,
              "cache_dir": str(args.model_cache) if args.model_cache else None}
    local = Path(args.model_name)
    metadata = {"requested_model": args.model_name, "requested_revision": args.revision}
    if local.is_dir() and (local / "adapter_config.json").is_file():
        from peft import PeftModel
        model_id, revision = read_adapter_reference(local, args.base_model, args.base_revision)
        base = WhisperForConditionalGeneration.from_pretrained(
            model_id, revision=revision, use_safetensors=True, torch_dtype=torch.float32,
            attn_implementation="sdpa", **common)
        model = PeftModel.from_pretrained(base, str(local.resolve()), is_trainable=False,
                                         use_safetensors=True, local_files_only=True)
        processor_source = str(local.resolve()) if (local / "preprocessor_config.json").is_file() else model_id
        processor_revision = None if Path(processor_source).is_dir() else revision
        metadata.update(model_type="lora_adapter", base_model=model_id, base_revision=revision,
                        adapter_sha256=file_digest(local / "adapter_model.safetensors"))
    else:
        source = str(local.resolve()) if local.is_dir() else args.model_name
        revision = None if local.is_dir() else args.revision
        model = WhisperForConditionalGeneration.from_pretrained(
            source, revision=revision, use_safetensors=True, torch_dtype=torch.float32,
            attn_implementation="sdpa", **common)
        processor_source, processor_revision = source, revision
        metadata.update(model_type="merged_whisper" if local.is_dir() else "hub_whisper",
                        resolved_revision=getattr(model.config, "_commit_hash", None) or revision)
        if local.is_dir():
            metadata["local_safetensors_sha256"] = {
                path.name: file_digest(path) for path in sorted(local.glob("*.safetensors"))}
    processor = WhisperProcessor.from_pretrained(processor_source, revision=processor_revision, **common)
    metadata.update(processor_source=processor_source, processor_revision=processor_revision)
    model.to(device="cpu", dtype=torch.float32).eval()
    model.requires_grad_(False)
    prefix = configure_whisper_tokenizer(processor.tokenizer, args.language,
                                         model.config.decoder_start_token_id)
    if len(prefix) + args.generation_max_new_tokens > model.config.max_target_positions:
        raise ValueError("Generation token budget plus language/task prefix exceeds model context")
    model.config.forced_decoder_ids = None
    model.config.use_cache = True
    generation = copy.deepcopy(model.generation_config)
    generation.forced_decoder_ids = None
    generation.language = args.language
    generation.task = "transcribe"
    generation.return_timestamps = False
    generation.use_cache = True
    generation.num_beams = 1
    generation.num_return_sequences = 1
    generation.do_sample = False
    generation.max_new_tokens = args.generation_max_new_tokens
    generation.no_repeat_ngram_size = 0
    generation.repetition_penalty = 1.0
    generation.min_length = 0
    generation.min_new_tokens = 0
    generation.forced_eos_token_id = None
    metadata["suppression_policy"] = apply_suppression_policy(
        generation, processor.tokenizer, model.config, args.suppression_policy)
    return model, processor, generation, prefix, metadata


def main(argv=None):
    args = build_parser().parse_args(argv)
    rows, data = preflight(args)
    if args.check_only:
        print(json.dumps({"event": "preflight_complete", "purpose": args.purpose, "data": data,
                          "suppression_policy_requested": args.suppression_policy},
                         ensure_ascii=False, allow_nan=False))
        return 0
    if args.output_dir.exists():
        raise ValueError("Output directory already exists; use a new path to preserve earlier reports")

    import numpy as np
    import soundfile as sf
    import torch

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(42)
    started = utc_now()
    model, processor, generation, prefix, metadata = load_candidate(args)
    suppression_policy = metadata.pop("suppression_policy")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    run = {"schema": SCHEMA, "purpose": args.purpose, "status": "running",
           "started_at_utc": started, "model": metadata, "data": data,
           "device": "cpu", "dtype": "float32", "cpu_threads": args.cpu_threads,
           "prefix_token_ids": prefix, "prefix_tokens": processor.tokenizer.convert_ids_to_tokens(prefix),
           "decoding": generation.to_dict(), "temperature": 0.0,
           "suppression_policy": suppression_policy,
           "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "soundfile")},
           "source_sha256": {name: file_digest(Path(__file__).parent / name) for name in (
               "evaluate_speech_candidates.py", "asr_metrics.py", "train_whisper_lora.py", "whisper_suppression.py")},
           "interpretation": "agreement with supplied publisher/reviewed references; no new human review claimed"}
    write_json(output / "run.json", run)
    predictions = []
    evaluation_started = time.perf_counter()
    try:
        with (output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            for index, row in enumerate(rows):
                path = row["_audio_absolute"]
                if file_digest(path) != data["audio_sha256"][row["id"]]:
                    raise ValueError(f"{row['id']}: frozen audio changed during the run")
                samples, rate = sf.read(path, dtype="float32")
                if not np.isfinite(samples).all():
                    raise ValueError(f"{row['id']}: audio now contains non-finite samples")
                features = processor.feature_extractor(samples, sampling_rate=rate,
                    return_attention_mask=True, return_tensors="pt")
                clip_started = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(input_features=features.input_features,
                        attention_mask=features.attention_mask, generation_config=generation,
                        language=args.language, task="transcribe", return_timestamps=False,
                        temperature=0.0, return_dict_in_generate=True,
                        num_beams=1, do_sample=False, use_cache=True,
                        max_new_tokens=args.generation_max_new_tokens)
                elapsed = time.perf_counter() - clip_started
                tokens = generated.sequences[0].tolist()
                diagnostic = generation_diagnostics(tokens, prefix, processor.tokenizer.eos_token_id,
                                                    args.generation_max_new_tokens)
                hypothesis = processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
                record = {"id": row["id"], "source_id": row["source_id"],
                          "audio_sha256": data["audio_sha256"][row["id"]],
                          "duration_seconds": row["duration_seconds"], "reference": row["text"],
                          "prediction": hypothesis, "label_status": row["label_status"],
                          "audio_alignment_status": row["audio_alignment_status"],
                          "metrics": score_predictions([row["text"]], [hypothesis]),
                          "generation": diagnostic, "generated_token_ids": tokens,
                          "repetition": repetition_diagnostics(row["text"], hypothesis),
                          "inference_seconds": elapsed,
                          "real_time_factor": elapsed / row["duration_seconds"]}
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                predictions.append(record)
                print(json.dumps({"event": "evaluated_clip", "index": index + 1, "total": len(rows),
                                  "id": row["id"], "wer_percent": record["metrics"]["normalized"]["wer_percent"],
                                  "generation_limit": diagnostic["hit_generation_limit"]}), flush=True)
        if file_digest(args.manifest) != data["manifest_sha256"]:
            raise ValueError("Manifest changed during evaluation")
        metrics = summarize_predictions(predictions)
        metrics.update(schema=SCHEMA, purpose=args.purpose, split=data["split"],
                       manifest_sha256=data["manifest_sha256"], audio_set_sha256=data["audio_set_sha256"],
                       elapsed_seconds=time.perf_counter() - evaluation_started,
                       prediction_file_sha256=file_digest(output / "predictions.jsonl"))
        write_json(output / "metrics.json", metrics)
        run.update(status="completed", finished_at_utc=utc_now(), evaluated_samples=len(predictions))
        write_json(output / "run.json", run)
        print(json.dumps({"event": "evaluation_complete", "output_dir": str(output), **metrics},
                         ensure_ascii=False, allow_nan=False), flush=True)
    except Exception as error:
        run.update(status="failed", finished_at_utc=utc_now(), evaluated_samples=len(predictions),
                   error_type=type(error).__name__, error=str(error))
        write_json(output / "run.json", run)
        raise
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
