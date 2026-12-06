#!/usr/bin/env python3
"""Download the pinned pretrained CPU Whisper-small model and verify its assets."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

try:
    from .assets import read_manifest, sha256_file, verify_assets
except ImportError:
    from assets import read_manifest, sha256_file, verify_assets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    manifest = read_manifest()
    destination = args.output_dir.resolve()
    if not args.verify_only:
        missing = []
        for entry in manifest["files"]:
            path = destination / entry["path"]
            if path.exists() and (not path.is_file() or sha256_file(path) != entry["sha256"]):
                raise ValueError(f"Refusing to overwrite a different model asset: {path}")
            if not path.exists():
                missing.append(entry["path"])
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
        if missing:
            from huggingface_hub import snapshot_download
            snapshot_download(manifest["model_id"], revision=manifest["revision"],
                              allow_patterns=missing, local_dir=str(destination),
                              token=False, max_workers=2)
        shutil.copyfile(Path(__file__).parent / "licenses" / "WHISPER_LICENSE.txt",
                        destination / "WHISPER_LICENSE.txt")
    verify_assets(destination)
    if not args.verify_only:
        provenance = dict(manifest, verified_at_utc=datetime.now(timezone.utc).isoformat())
        (destination / "model_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"status": "verified", "model_id": manifest["model_id"],
                      "revision": manifest["revision"], "model_dir": str(destination),
                      "pretrained": True, "fine_tuned_by_sara": False}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
