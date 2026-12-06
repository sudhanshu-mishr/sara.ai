"""Pinned asset checks for the official SYSTRAN Whisper-small conversion."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_manifest() -> dict:
    return json.loads(Path(__file__).with_name("model_manifest.json").read_text(encoding="utf-8"))


def verify_assets(model_dir: Path) -> dict:
    manifest = read_manifest()
    for entry in manifest["files"]:
        path = model_dir / entry["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing pretrained model asset: {path}")
        if path.stat().st_size != entry["size_bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Asset does not match the pinned official model: {path}")
    licence = manifest["license_document"]
    if sha256_file(model_dir / licence["path"]) != licence["sha256"]:
        raise ValueError("Whisper licence file differs from the recorded source.")
    return manifest
