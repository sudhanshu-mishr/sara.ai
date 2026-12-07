#!/usr/bin/env python3
"""Pretrained Whisper-small CPU transcription for one audio clip up to 30 seconds.

This loads the official SYSTRAN conversion, not the custom SARA LoRA adapter.
Decoding is fixed: Hindi transcription, beam size 5, temperature 0, no VAD.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

try:
    from .assets import sha256_file, verify_assets
except ImportError:
    from assets import sha256_file, verify_assets


DECODE_OPTIONS = {
    "language": "hi", "task": "transcribe", "beam_size": 5,
    "temperature": 0.0, "condition_on_previous_text": True,
    "vad_filter": False, "word_timestamps": False, "max_new_tokens": None,
}


def format_transcript(text: str, output_script: str = "native") -> str:
    """Convert only display text; do not change the model or decoding options."""
    if output_script == "native":
        return text
    if output_script != "roman_hinglish":
        raise ValueError(f"Unsupported output script: {output_script}")
    repository_root = str(Path(__file__).resolve().parents[1])
    if repository_root not in sys.path:
        sys.path.insert(0, repository_root)
    try:
        from stt.romanize import romanize_text
        return romanize_text(text)
    except ImportError as error:
        raise ValueError(
            "Roman Hinglish formatting needs requirements-romanization.txt. "
            "Install it, or choose --output-script native for the original script."
        ) from error
    except RuntimeError as error:
        raise ValueError(f"{error} Alternatively, use --output-script native.") from error


def format_result(result: dict, output_script: str = "native") -> dict:
    """Return a formatted copy; callers' native predictions remain untouched."""
    raw_text = result.get("raw_text", result["text"])
    formatted = dict(result)
    formatted.update({"raw_text": raw_text,
                      "text": format_transcript(raw_text.strip(), output_script),
                      "text_format": output_script, "output_script": output_script})
    formatted["segments"] = []
    for segment in result.get("segments", []):
        raw_segment = segment.get("raw_text", segment["text"])
        formatted["segments"].append({**segment, "raw_text": raw_segment,
                                      "text": format_transcript(raw_segment, output_script)})
    return formatted


def decode_short_audio(path: Path):
    import numpy as np
    if not path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {path}")
    if shutil.which("ffmpeg") is None:
        raise ValueError("FFmpeg must be on PATH for bounded audio decoding.")
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-threads", "1",
         "-i", str(path.resolve()), "-map", "0:a:0", "-vn", "-t", "30.01",
         "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        capture_output=True, timeout=60, check=False,
    )
    if result.returncode or len(result.stdout) % 4:
        raise ValueError("Audio decoding failed: " + result.stderr.decode(errors="replace").strip())
    samples = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Audio is empty or non-finite.")
    if len(samples) > 30 * 16000:
        raise ValueError("Audio exceeds 30 seconds; supply a short clip. No transcription was truncated.")
    return samples


def load_model(model_dir: Path, threads: int = 2):
    if threads not in (1, 2):
        raise ValueError("CPU thread count must be 1 or 2 for this baseline.")
    started = time.perf_counter()
    manifest = verify_assets(model_dir)
    verification_seconds = time.perf_counter() - started
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(threads)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from faster_whisper import WhisperModel
    load_started = time.perf_counter()
    model = WhisperModel(str(model_dir.resolve()), device="cpu", compute_type="int8",
                         cpu_threads=threads, num_workers=1, local_files_only=True)
    return model, manifest, {
        "asset_verification_seconds": verification_seconds,
        "model_load_seconds": time.perf_counter() - load_started,
        "cpu_threads": threads,
        "actual_compute_type": model.model.compute_type,
    }


def transcribe_audio(model, audio: Path) -> dict:
    """Return native ASR text for existing metric callers; CLI formatting is separate."""
    started = time.perf_counter()
    samples = decode_short_audio(audio)
    decode_seconds = time.perf_counter() - started
    inference_started = time.perf_counter()
    stream, info = model.transcribe(samples, **DECODE_OPTIONS)
    # faster-whisper is lazy: consuming the generator performs actual inference.
    segments = list(stream)
    inference_seconds = time.perf_counter() - inference_started
    duration = len(samples) / 16000
    raw_text = "".join(segment.text for segment in segments).strip()
    return {
        "audio_file": audio.name, "audio_sha256": sha256_file(audio),
        "duration_seconds": duration,
        "text": raw_text, "raw_text": raw_text,
        "text_format": "native", "output_script": "native",
        "segments": [{"start": segment.start, "end": segment.end, "text": segment.text,
                      "raw_text": segment.text,
                      "avg_logprob": segment.avg_logprob, "compression_ratio": segment.compression_ratio,
                      "no_speech_prob": segment.no_speech_prob} for segment in segments],
        "audio_decode_seconds": decode_seconds, "inference_seconds": inference_seconds,
        "real_time_factor": inference_seconds / duration,
        "decoding": dict(DECODE_OPTIONS), "language": info.language,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=[1, 2], default=2)
    parser.add_argument("--format", choices=["json", "text"], default="json")
    parser.add_argument("--output-script", choices=["roman_hinglish", "native"],
                        default="roman_hinglish",
                        help="Display script (default: roman_hinglish); raw_text retains exact ASR output.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    model, manifest, timings = load_model(args.model_dir, args.threads)
    result = format_result(transcribe_audio(model, args.audio), args.output_script)
    result.update({"schema": "sara.pretrained_stt.v1",
                   "created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "model_id": manifest["model_id"], "model_revision": manifest["revision"],
                   "model_license": manifest["license"], "pretrained": True,
                   "fine_tuned_by_sara": False, "device": "cpu", **timings,
                   "packages": {name: importlib.metadata.version(name) for name in
                                ["faster-whisper", "ctranslate2", "numpy", "av", "tokenizers"]}})
    rendered = result["text"] if args.format == "text" else json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, subprocess.TimeoutExpired) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
