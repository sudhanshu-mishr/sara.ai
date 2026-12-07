#!/usr/bin/env python3
"""Export a selected merged Whisper checkpoint for the existing browser worker.

The `check` command imports and checks tools only. The explicit `export` command
converts local weights and writes a browser bundle; it never uploads or deploys.
Export success is an engineering check, not a recognition-quality promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

EXPECTED = {"transformers": "4.49.0", "tokenizers": "0.21.4", "onnx": "1.17.0",
            "onnxruntime": "1.20.1", "onnxslim": "0.1.48", "torch": "2.8.0+cpu"}
OPTIMUM_COMMIT = "b04feaea78cda58d79b8da67dca3fd0c4ab33435"
GRAPHS = ("encoder_model_quantized.onnx", "decoder_model_merged_quantized.onnx")
ASSETS = ("config.json", "generation_config.json", "preprocessor_config.json",
          "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
          "added_tokens.json", "vocab.json", "merges.txt", "normalizer.json")
REQUIRED_ASSETS = set(ASSETS[:5])


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tool_environment():
    return dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")


def check_tools(tools):
    receipt_file = tools / "environment_receipt.json"
    receipt = json.loads(receipt_file.read_text())
    python = Path(receipt["export_python"])
    converter = Path(receipt["converter_directory"])
    for relative, source in receipt["sources"].items():
        if digest(converter / relative) != source["sha256"]:
            raise ValueError(f"Converter source has changed: {relative}")
    probe = """
import importlib.metadata as metadata, json
import torch, transformers, tokenizers, onnx, onnxruntime, onnxslim
from optimum.exporters.onnx import main_export
from pathlib import Path
names = ['torch', 'transformers', 'tokenizers', 'onnx', 'onnxruntime', 'onnxslim', 'optimum']
print(json.dumps({'versions': {name: metadata.version(name) for name in names},
                  'torch_path': str(Path(torch.__file__).resolve()),
                  'optimum_source': json.loads(metadata.distribution('optimum').read_text('direct_url.json'))}))
"""
    result = json.loads(subprocess.check_output([str(python), "-B", "-c", probe],
                                                text=True, env=tool_environment()))
    for name, expected in EXPECTED.items():
        if result["versions"].get(name) != expected:
            raise ValueError(f"Expected {name}=={expected}; got {result['versions'].get(name)}")
    expected_url = f"https://github.com/huggingface/optimum/archive/{OPTIMUM_COMMIT}.tar.gz"
    if result["optimum_source"].get("url") != expected_url:
        raise ValueError("Optimum was not installed from the pinned exporter commit")
    result["tools_receipt_sha256"] = digest(receipt_file)
    return python, converter, result


def validate_destinations(source, output):
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Model and export directories must be separate, non-nested paths")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Export output must be absent or empty")


def export(args, python, converter, tools_receipt):
    source, output = args.model_dir.resolve(), args.output_dir.resolve()
    validate_destinations(source, output)
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") != "whisper":
        raise ValueError("Only a local merged Whisper checkpoint is supported")
    if (source / "adapter_config.json").exists():
        raise ValueError("Merge the adapter into the base model before browser export")
    weights = sorted(source.glob("*.safetensors"))
    if not weights:
        raise ValueError("Expected local safetensors model weights")
    before = {path.name: digest(path) for path in weights}
    for filename in REQUIRED_ASSETS:
        if not (source / filename).is_file():
            raise ValueError(f"The merged model is missing {filename}")
    output.mkdir(parents=True, exist_ok=True)
    work_parent = args.tools_dir.resolve() / "work"
    work_parent.mkdir(exist_ok=True)
    # The upstream converter joins output_parent_dir/model_id. A relative
    # symlink avoids its absolute-model-path collision with the source folder.
    with tempfile.TemporaryDirectory(prefix="whisper-export-", dir=work_parent) as temporary:
        working = Path(temporary)
        (working / "candidate-pytorch").symlink_to(source, target_is_directory=True)
        command = [str(python), "-B", "-m", "scripts.convert", "--model_id", "candidate-pytorch",
                   "--output_parent_dir", str(working / "converted"),
                   "--task", "automatic-speech-recognition-with-past", "--library_name", "transformers",
                   "--device", "cpu", "--quantize", "--modes", "q8"]
        if not args.slim:
            command.append("--skip_onnxslim")
        environment = tool_environment()
        environment["PYTHONPATH"] = str(converter)
        print(json.dumps({"stage": "exporting", "model": str(source), "command": command}), flush=True)
        with (output / "conversion.log").open("w") as log:
            subprocess.run(command, cwd=working, env=environment, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        converted = working / "converted/candidate-pytorch"
        for filename in GRAPHS:
            if not (converted / "onnx" / filename).is_file():
                raise ValueError(f"Converter did not produce required browser graph {filename}")
        shutil.move(str(converted), str(output / "full_export"))
    browser = output / "browser"
    (browser / "onnx").mkdir(parents=True)
    for filename in GRAPHS:
        shutil.copy2(output / "full_export/onnx" / filename, browser / "onnx" / filename)
    for filename in ASSETS:
        path = output / "full_export" / filename
        if path.is_file():
            shutil.copy2(path, browser / filename)
        elif filename in REQUIRED_ASSETS:
            raise ValueError(f"Converted processor is missing {filename}")
    after = {path.name: digest(path) for path in weights}
    if after != before:
        raise RuntimeError("Source checkpoint changed during export")
    files = {str(path.relative_to(browser)): {"bytes": path.stat().st_size, "sha256": digest(path)}
             for path in browser.rglob("*") if path.is_file()}
    manifest = {"schema": "sara.whisper_browser_export.v1", "model_id": args.model_id,
                "source_model_directory": str(source), "source_weight_sha256": before,
                "source_config_sha256": digest(source / "config.json"),
                "source_checkpoint_unchanged": True, "tools": tools_receipt,
                "precision": "q8", "transformers_js": "3.8.1", "runtime": "wasm",
                "conversion_validation_enabled": True, "onnxslim_enabled": args.slim,
                "files": files, "total_bytes": sum(item["bytes"] for item in files.values()),
                "browser_parity_verified": False, "recognition_promotion_approved": False,
                "limitations": ["Conversion does not establish recognition quality.",
                                "Compare fixed validation outputs and real browser WASM before promotion.",
                                "Include applicable model licences before publishing this bundle."]}
    (browser / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"stage": "exported", "browser_directory": str(browser),
                      "total_bytes": manifest["total_bytes"], "promotion_approved": False}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "export"))
    parser.add_argument("--tools-dir", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-id", default="sara-whisper-base-candidate")
    parser.add_argument("--slim", action="store_true", help="Optionally apply ONNX Slim after export validation")
    args = parser.parse_args()
    python, converter, receipt = check_tools(args.tools_dir.resolve())
    if args.command == "check":
        print(json.dumps({"ready": True, **receipt}, indent=2))
    else:
        if args.model_dir is None or args.output_dir is None:
            parser.error("export requires --model-dir and --output-dir")
        export(args, python, converter, receipt)


if __name__ == "__main__":
    main()
