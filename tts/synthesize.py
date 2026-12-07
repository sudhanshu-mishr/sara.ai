#!/usr/bin/env python3
"""Synthesize short Hindi/Hinglish text locally with the licensed Kokoro hf_alpha voice.

The supplied text is not translated or transliterated. A single Hindi
grapheme-to-phoneme frontend is used, including for literal English words.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import time

try:
    from .assets import sha256_file, verify_assets
except ImportError:
    from assets import sha256_file, verify_assets


def main(argv: list[str] | None = None) -> int:
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    text_source = parser.add_mutually_exclusive_group(required=True)
    text_source.add_argument("--text")
    text_source.add_argument("--text-file", type=Path, help="UTF-8 text; line breaks make explicit segments.")
    parser.add_argument("--output", type=Path, required=True, help="Output PCM16 WAV file.")
    parser.add_argument("--report", type=Path, help="JSON report path; default: <output>.json.")
    parser.add_argument("--threads", type=int, default=2, choices=[1, 2], help="CPU inference threads (default: 2).")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    args = parser.parse_args(argv)
    if not math.isfinite(args.speed) or not 0.5 <= args.speed <= 2.0:
        raise ValueError("--speed must be finite and between 0.5 and 2.0.")
    if not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 120:
        raise ValueError("--max-seconds must be finite and in (0, 120].")
    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
    if not text.strip() or len(text) > 2000:
        raise ValueError("Supply 1–2000 text characters; split longer documents into separate requests.")
    if args.output.suffix.lower() != ".wav":
        raise ValueError("--output must end in .wav.")
    report_path = args.report or args.output.with_suffix(args.output.suffix + ".json")
    if report_path.resolve() == args.output.resolve():
        raise ValueError("The WAV and JSON report must use different paths.")
    for path in (args.output, report_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    manifest = verify_assets(args.model_dir)
    asset_verification_seconds = time.perf_counter() - started
    # All model/voice/config inputs are supplied locally. These also make an
    # accidental missing-asset network fallback fail instead of fetching main.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

    import numpy as np
    import soundfile as sf
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    from kokoro import KModel, KPipeline

    load_started = time.perf_counter()
    model = KModel(repo_id=manifest["model_id"],
                   config=str(args.model_dir / manifest["config_file"]),
                   model=str(args.model_dir / manifest["model_file"])).to("cpu").eval()
    voice = torch.load(args.model_dir / manifest["voice_file"], map_location="cpu", weights_only=True)
    frontend = KPipeline(lang_code=manifest["lang_code"], repo_id=manifest["model_id"], model=False)
    load_seconds = time.perf_counter() - load_started

    # Call the frontend directly so no upstream long-text truncation is used.
    # Each nonempty input line is explicit, and every full phoneme sequence is
    # checked before any neural audio synthesis begins.
    synthesis_started = time.perf_counter()
    segments = []
    maximum_phonemes = min(int(model.context_length) - 2, int(voice.shape[0]))
    for line_number, segment_text in enumerate(text.splitlines(), 1):
        if not segment_text.strip():
            continue
        phonemes, _ = frontend.g2p(segment_text)
        if not phonemes:
            raise ValueError(f"The Hindi frontend produced no phonemes on line {line_number}.")
        if len(phonemes) > maximum_phonemes:
            raise ValueError(f"Line {line_number} has {len(phonemes)} phonemes; limit is {maximum_phonemes}. Add line breaks; no text was truncated.")
        unknown = sorted(set(phonemes) - model.vocab.keys())
        if unknown:
            raise ValueError(f"Line {line_number} contains unsupported phonemes {unknown!r}; review its spelling.")
        segments.append({"line": line_number, "text": segment_text,
                         "phonemes": phonemes, "phoneme_count": len(phonemes)})

    audio_parts = []
    total_samples = 0
    with torch.inference_mode():
        for segment in segments:
            output = KPipeline.infer(model, segment["phonemes"], voice, args.speed)
            samples = output.audio.detach().cpu().float().numpy()
            if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
                raise ValueError("The model returned an empty, invalid, or non-finite waveform.")
            total_samples += len(samples)
            if total_samples > args.max_seconds * manifest["sample_rate"]:
                raise ValueError("Generated audio exceeded --max-seconds; no partial WAV was saved.")
            segment["audio_seconds"] = len(samples) / manifest["sample_rate"]
            audio_parts.append(samples)
    synthesis_seconds = time.perf_counter() - synthesis_started
    waveform = np.concatenate(audio_parts)
    raw_peak = float(np.abs(waveform).max())
    raw_rms = float(np.sqrt(np.mean(waveform.astype(np.float64) ** 2)))
    if raw_peak <= 1e-8 or raw_rms <= 1e-8:
        raise ValueError("The generated waveform is effectively silent.")
    # Apply only a documented overload-prevention gain; never change the text.
    gain = min(1.0, 0.99 / raw_peak)
    waveform = waveform * gain
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, waveform, manifest["sample_rate"], subtype="PCM_16")
    verified, sample_rate = sf.read(args.output, dtype="float32")
    if sample_rate != manifest["sample_rate"] or verified.ndim != 1 or not np.isfinite(verified).all() or not np.any(verified):
        raise ValueError("Saved WAV verification failed.")
    duration = len(verified) / sample_rate
    packages = {name: importlib.metadata.version(name) for name in
                ["torch", "kokoro", "misaki", "transformers", "soundfile", "numpy", "espeakng-loader", "phonemizer-fork"]}
    report = {
        "schema": "sara.tts_baseline.v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "synthesized_and_wav_verified", "model_id": manifest["model_id"],
        "model_revision": manifest["revision"], "model_license": manifest["license"],
        "voice": manifest["voice"], "voice_sha256": next(x["sha256"] for x in manifest["files"] if x["path"] == manifest["voice_file"]),
        "fine_tuned_by_sara": False, "podcast_training_used": False,
        "frontend": "Kokoro/Misaki EspeakG2P Hindi (h/hi)",
        "input_text": text, "input_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text_translated": False, "text_transliterated": False,
        "contains_latin_letters": bool(re.search(r"[A-Za-z]", text)),
        "contains_devanagari": bool(re.search(r"[\u0900-\u097f]", text)),
        "mixed_language_pronunciation_validated": False,
        "device": "cpu", "cpu_threads": torch.get_num_threads(), "seed": args.seed,
        "speed": args.speed, "sample_rate": sample_rate, "channels": 1, "format": "PCM_16",
        "audio_seconds": duration, "audio_samples": len(verified), "audio_sha256": sha256_file(args.output),
        "peak": float(np.abs(verified).max()), "rms": float(np.sqrt(np.mean(verified.astype(np.float64) ** 2))),
        "nonzero_fraction": float(np.count_nonzero(verified) / len(verified)),
        "finite": bool(np.isfinite(verified).all()), "raw_peak": raw_peak, "output_gain": gain,
        "asset_verification_seconds": asset_verification_seconds,
        "model_and_frontend_load_seconds": load_seconds,
        "synthesis_seconds": synthesis_seconds, "real_time_factor": synthesis_seconds / duration,
        "elapsed_seconds_before_report": time.perf_counter() - started,
        "segments": segments, "packages": packages,
        "quality_note": "Waveform checks establish successful synthesis, not human pronunciation or naturalness validation.",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "report": str(report_path), "audio_seconds": duration,
                      "synthesis_seconds": synthesis_seconds,
                      "real_time_factor": report["real_time_factor"]}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
