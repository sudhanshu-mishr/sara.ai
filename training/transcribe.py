#!/usr/bin/env python3
"""Transcribe one short audio clip with a local SARA Whisper export.

Only safetensors weights are loaded. Adapter exports need their recorded,
immutable base-model revision. Audio longer than 30 seconds is rejected.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


SAMPLE_RATE = 16000
MAX_SECONDS = 30.0


def format_transcript(text: str, output_script: str = "native") -> str:
    """Format display text only; native remains the helper default."""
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


def decode_short_audio(path: Path):
    """Decode a bounded probe, rejecting any audio beyond the supported window."""
    import numpy as np

    if not path.is_file():
        raise ValueError(f"Audio file does not exist: {path}")
    if shutil.which("ffmpeg") is None:
        raise ValueError("FFmpeg is required on PATH to decode audio.")
    # Decode a little beyond the limit so an unknown/incorrect container duration
    # cannot cause a long input to be silently accepted as its first 30 seconds.
    command = [
        "ffmpeg", "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(path.resolve()), "-map", "0:a:0", "-vn",
        "-t", "30.01", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "f32le", "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, timeout=120)
    if result.returncode:
        error = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Audio decode failed: {error or 'FFmpeg returned an error'}")
    if len(result.stdout) % 4:
        raise ValueError("FFmpeg returned an incomplete float32 sample.")
    samples = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not len(samples):
        raise ValueError("Audio contains no decoded samples.")
    if len(samples) > round(MAX_SECONDS * SAMPLE_RATE):
        raise ValueError(
            "This inference command supports audio up to 30 seconds. "
            "Pass a short clip; the input was not transcribed or silently truncated."
        )
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains non-finite samples.")
    return samples


def read_adapter_reference(model_dir: Path, base_model: str | None,
                           base_revision: str | None) -> tuple[str, str]:
    config = json.loads((model_dir / "adapter_config.json").read_text(encoding="utf-8"))
    recorded_model = config.get("base_model_name_or_path")
    recorded_revision = config.get("revision")
    if base_model and recorded_model and base_model != recorded_model:
        # A former local cache path may need replacement by its public model ID.
        if not Path(str(recorded_model)).is_absolute():
            raise ValueError("--base-model differs from the adapter's recorded base model.")
    if base_revision and recorded_revision and base_revision != recorded_revision:
        raise ValueError("--base-revision differs from the adapter's recorded revision.")
    model_id = base_model or recorded_model
    revision = base_revision or recorded_revision
    if not model_id:
        raise ValueError("Adapter has no base model ID; supply --base-model.")
    if not revision or not re.fullmatch(r"[0-9a-fA-F]{40}", str(revision)):
        raise ValueError(
            "Adapter needs an immutable 40-character base revision in adapter_config.json "
            "or --base-revision. A floating 'main' revision is not accepted."
        )
    if not (model_dir / "adapter_model.safetensors").is_file():
        raise ValueError("Adapter export must contain adapter_model.safetensors.")
    return str(model_id), str(revision)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Local merged model or adapter export directory.")
    parser.add_argument("--audio", type=Path, required=True, help="Audio clip of at most 30 seconds.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--language", default="hindi", help="Whisper language name/code (default: hindi).")
    parser.add_argument("--base-model", help="Adapter base ID, only needed when not recorded portably.")
    parser.add_argument("--base-revision", help="Exact adapter base-model commit SHA, if missing from its config.")
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--local-files-only", action="store_true",
                        help="Never download a missing adapter base model or processor.")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=440)
    parser.add_argument("--format", choices=["json", "text"], default="json")
    parser.add_argument("--output-script", choices=["roman_hinglish", "native"],
                        default="roman_hinglish",
                        help="Display script (default: roman_hinglish); JSON always retains raw_text.")
    parser.add_argument("--output", type=Path, help="Optional output file; otherwise print to stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be positive.")
    if not args.model_dir.is_dir():
        raise ValueError(f"Model directory does not exist: {args.model_dir}")
    samples = decode_short_audio(args.audio)

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.set_num_threads(args.cpu_threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but no CUDA device is available.")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_dir = args.model_dir.resolve()
    cache = str(args.model_cache) if args.model_cache else None
    common = {"trust_remote_code": False, "token": False,
              "local_files_only": args.local_files_only, "cache_dir": cache}
    base_model = None
    base_revision = None
    if (model_dir / "adapter_config.json").is_file():
        from peft import PeftModel

        base_model, base_revision = read_adapter_reference(
            model_dir, args.base_model, args.base_revision
        )
        base = WhisperForConditionalGeneration.from_pretrained(
            base_model, revision=base_revision, use_safetensors=True,
            torch_dtype=dtype, **common
        )
        model = PeftModel.from_pretrained(
            base, str(model_dir), is_trainable=False, use_safetensors=True,
            local_files_only=True
        )
        processor_source = str(model_dir) if (model_dir / "preprocessor_config.json").is_file() else base_model
        processor_revision = None if processor_source == str(model_dir) else base_revision
        processor = WhisperProcessor.from_pretrained(
            processor_source, revision=processor_revision, **common
        )
        model_type = "lora_adapter"
    else:
        model = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), use_safetensors=True, torch_dtype=dtype,
            trust_remote_code=False, local_files_only=True
        )
        processor = WhisperProcessor.from_pretrained(
            str(model_dir), trust_remote_code=False, local_files_only=True
        )
        model_type = "merged_whisper"
    model.to(device=device, dtype=dtype).eval()
    maximum = int(model.config.max_target_positions) - 4
    if not 1 <= args.max_new_tokens <= maximum:
        raise ValueError(f"--max-new-tokens must be between 1 and {maximum} for this model.")
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.generation_config.use_cache = True
    features = processor(
        samples, sampling_rate=SAMPLE_RATE, return_tensors="pt",
        return_attention_mask=True
    )
    with torch.inference_mode():
        generated_output = model.generate(
            input_features=features.input_features.to(device=device, dtype=dtype),
            attention_mask=features.attention_mask.to(device),
            language=args.language, task="transcribe", return_timestamps=False,
            return_dict_in_generate=True,
            max_new_tokens=args.max_new_tokens, num_beams=1, do_sample=False,
        )
    # Whisper's plain tensor output strips the prompt and EOS. The structured
    # result preserves EOS, which is needed for the truncation diagnostic.
    generated = generated_output.sequences
    raw_text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    transcript = format_transcript(raw_text, args.output_script)
    ended_with_eos = int(generated[0, -1]) == int(model.config.eos_token_id)
    result = {
        "text": transcript,
        "raw_text": raw_text,
        "text_format": args.output_script,
        "output_script": args.output_script,
        "audio_file": args.audio.name,
        "duration_seconds": round(len(samples) / SAMPLE_RATE, 6),
        "sample_rate": SAMPLE_RATE,
        "language": args.language,
        "task": "transcribe",
        "device": device,
        "model_type": model_type,
        "base_model": base_model,
        "base_revision": base_revision,
        "generation_limit_reached": not ended_with_eos,
    }
    rendered = transcript if args.format == "text" else json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    if not ended_with_eos:
        print("Warning: generation ended without an end-of-transcript token; review possible truncation.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, subprocess.TimeoutExpired) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
