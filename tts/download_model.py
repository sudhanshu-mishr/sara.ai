#!/usr/bin/env python3
"""Download and verify the pinned official Kokoro Hindi baseline (~328 MB)."""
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Private local directory outside the source repository.")
    parser.add_argument("--verify-only", action="store_true", help="Verify an existing bundle without network access.")
    args = parser.parse_args(argv)
    destination = args.output_dir.resolve()
    manifest = read_manifest()
    if not args.verify_only:
        # Refuse to replace a file that has been changed or is not this release.
        missing = []
        for entry in manifest["files"]:
            existing = destination / entry["path"]
            if existing.exists() and (not existing.is_file() or sha256_file(existing) != entry["sha256"]):
                raise ValueError(f"Refusing to overwrite a different asset: {existing}")
            if not existing.exists():
                missing.append(entry["path"])
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
        from huggingface_hub import snapshot_download

        if missing:
            snapshot_download(
                repo_id=manifest["model_id"], revision=manifest["revision"],
                allow_patterns=missing,
                local_dir=str(destination), token=False, max_workers=2,
            )
        shutil.copyfile(Path(__file__).parent / "licenses" / "APACHE_2_0.txt", destination / "LICENSE")
    verify_assets(destination)
    provenance = dict(manifest, verified_at_utc=datetime.now(timezone.utc).isoformat(),
                      source="official author repository", weights_modified=False)
    if not args.verify_only:
        (destination / "model_provenance.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps({"status": "verified", "model_dir": str(destination),
                      "model_id": manifest["model_id"], "revision": manifest["revision"],
                      "voice": manifest["voice"], "license": manifest["license"]}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
