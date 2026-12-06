#!/usr/bin/env python3
"""Prepare an isolated browser exporter without modifying the training runtime.

Only the new environment receives installed packages. Large Torch binaries and
compatible dependencies are symlinked from the explicitly supplied runtime;
bytecode writes are disabled when using that shared code.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.request

JS_REVISION = "2ec882e739e4cb461f8d440d4d7394cbf5372429"  # official tag 3.8.1
SOURCE_FILES = ("scripts/convert.py", "scripts/quantize.py", "scripts/float16.py",
                "scripts/utils.py", "scripts/extra/whisper.py", "scripts/requirements.txt")
REUSE = {"torch", "numpy", "filelock", "typing-extensions", "setuptools", "sympy",
         "networkx", "jinja2", "markupsafe", "fsspec", "mpmath", "packaging",
         "huggingface-hub", "safetensors", "pyyaml", "regex", "requests", "certifi",
         "charset-normalizer", "idna", "urllib3", "hf-xet", "psutil", "accelerate"}


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-python", type=Path, required=True)
    parser.add_argument("--tools-dir", type=Path, required=True)
    args = parser.parse_args()
    training_python = args.training_python.absolute()
    tools = args.tools_dir.resolve()
    tools.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    training_site = Path(subprocess.check_output(
        [str(training_python), "-B", "-c", "import site; print(site.getsitepackages()[0])"],
        text=True, env=env).strip())
    if not training_site.is_dir():
        raise ValueError("The supplied training runtime has no site-packages directory")
    venv = tools / "env"
    if not (venv / "pyvenv.cfg").exists():
        subprocess.run([str(training_python), "-m", "venv", str(venv)], check=True, env=env)
    python = venv / "bin/python"
    export_site = Path(subprocess.check_output(
        [str(python), "-B", "-c", "import site; print(site.getsitepackages()[0])"],
        text=True, env=env).strip())
    if export_site.resolve() == training_site.resolve():
        raise ValueError("Exporter must not install into the training environment")
    reused = {}
    for distribution in importlib.metadata.distributions(path=[str(training_site)]):
        name = canonical(distribution.metadata["Name"])
        if name not in REUSE:
            continue
        top_levels = {Path(str(file)).parts[0] for file in distribution.files or []}
        for entry in sorted(top_levels - {"..", "__pycache__"}):
            source, destination = training_site / entry, export_site / entry
            if not source.exists():
                continue
            if destination.is_symlink():
                if destination.resolve() != source.resolve():
                    raise ValueError(f"Unexpected existing dependency link: {destination}")
            elif destination.exists():
                # The venv may contain its own standard packaging dependencies.
                continue
            else:
                destination.symlink_to(source, target_is_directory=source.is_dir())
        reused[name] = {"version": distribution.version, "source": str(training_site)}
    if reused.get("torch", {}).get("version") != "2.8.0+cpu":
        raise ValueError("This exporter setup requires the supplied Torch 2.8.0+cpu runtime")
    converter = tools / "transformers-js-3.8.1"

    def fetch(relative):
        url = f"https://raw.githubusercontent.com/huggingface/transformers.js/{JS_REVISION}/{relative}"
        data = urllib.request.urlopen(url, timeout=60).read()
        destination = converter / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        return relative, {"url": url, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        sources = dict(pool.map(fetch, SOURCE_FILES))
    requirements = Path(__file__).with_name("requirements-whisper-browser-export.txt")
    command = [str(python), "-B", "-m", "pip", "install", "--no-cache-dir", "--no-deps"]
    subprocess.run(command + ["wheel==0.45.1"], check=True, env=env)
    subprocess.run(command + ["--no-build-isolation", "-r", str(requirements)], check=True, env=env)
    subprocess.run([str(python), "-B", "-m", "pip", "check"], check=True, env=env)
    subprocess.run([str(python), "-B", "-m", "scripts.convert", "--help"],
                   cwd=converter, check=True, env=env)
    receipt = {"schema": "sara.whisper_browser_export_tools.v1", "transformers_js": "3.8.1",
               "transformers_js_revision": JS_REVISION, "training_python": str(training_python),
               "export_python": str(python), "converter_directory": str(converter),
               "reused_packages": reused, "sources": sources,
               "requirements_sha256": hashlib.sha256(requirements.read_bytes()).hexdigest(),
               "new_bytes_excluding_shared_dependencies": sum(
                   file.stat().st_size for file in tools.rglob("*")
                   if file.is_file() and not file.is_symlink())}
    (tools / "environment_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"ready": True, "export_python": str(python),
                      "new_bytes": receipt["new_bytes_excluding_shared_dependencies"]}))


if __name__ == "__main__":
    main()
