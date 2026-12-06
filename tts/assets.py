"""Verify the exact official Kokoro assets used by this baseline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def read_manifest() -> dict:
    return json.loads(Path(__file__).with_name("model_manifest.json").read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_assets(model_dir: Path, *, require_license: bool = True) -> dict:
    manifest = read_manifest()
    for entry in manifest["files"]:
        path = model_dir / entry["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing model asset: {path}")
        if path.stat().st_size != entry["size_bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Model asset differs from the pinned official release: {path}")
    if require_license:
        license_path = model_dir / manifest["license_document"]["path"]
        if not license_path.is_file() or sha256_file(license_path) != manifest["license_document"]["sha256"]:
            raise ValueError("Missing or changed Apache licence; rerun tts/download_model.py.")
    return manifest
