#!/usr/bin/env python3
"""Inspect script use and ASCII reference-token retention in saved predictions.

Accepts evaluator or trainer JSONL rows with id, reference, and prediction.
This is a text-only diagnostic: exact Latin-token matches are not semantic or
phonetic English recognition accuracy. No model inference or gate changes occur.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

try:
    from .asr_metrics import normalize_text, NORMALIZATION
except ImportError:
    from asr_metrics import normalize_text, NORMALIZATION


SCHEMA = "sara.code_switch_text_diagnostic.v1"
SCRIPTS = ("devanagari", "latin", "arabic_script", "other")
ARABIC_BLOCKS = ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF),
                 (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))
LIMITATIONS = [
    "This analysis reads saved text only; it does not listen to recordings or establish reference correctness.",
    "ASCII reference-token recall measures exact casefolded spelling retention within each clip, ignoring order. It is not semantic or phonetic recognition accuracy.",
    "The English proxy is normalized tokens matching [a-z]+. It can include names/acronyms and excludes numbers, mixed-script tokens, and English terms rendered in Devanagari.",
    "For example, reference click and prediction क्लिक do not match this diagnostic even when the output may represent the same spoken term.",
    "Arabic-script characters do not establish that an output or recording is in Urdu. Script-presence counts can overlap within a clip.",
    "This diagnostic does not change the frozen datasets, normalized WER/CER, selection rule, or release gates.",
]


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def script_statistics(text):
    """Count Unicode letters/marks in raw text; ignore digits, punctuation, spaces."""
    counts = dict.fromkeys(SCRIPTS, 0)
    for char in text:
        if unicodedata.category(char)[0] not in "LM":
            continue
        point = ord(char)
        if 0x0900 <= point <= 0x097F:
            key = "devanagari"
        elif "LATIN" in unicodedata.name(char, ""):
            key = "latin"
        elif any(start <= point <= end for start, end in ARABIC_BLOCKS):
            key = "arabic_script"
        else:
            key = "other"
        counts[key] += 1
    return {"characters": counts, "contains": {key: bool(value) for key, value in counts.items()},
            "latin_only": bool(counts["latin"]) and not any(counts[key] for key in SCRIPTS if key != "latin")}


def ascii_reference_retention(reference, prediction):
    ref = Counter(token for token in normalize_text(reference).split() if re.fullmatch(r"[a-z]+", token))
    hyp = Counter(normalize_text(prediction).split())
    matched = ref & hyp
    total, count = sum(ref.values()), sum(matched.values())
    return {"reference_token_count": total, "matched_token_count": count,
            "bag_token_recall": count / total if total else None,
            "reference_tokens": dict(sorted(ref.items())), "matched_tokens": dict(sorted(matched.items())),
            "missing_reference_tokens": dict(sorted((ref - matched).items()))}


def load_rows(path):
    result = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) for key in ("id", "reference", "prediction")):
            raise ValueError(f"{path}:{number}: expected string id, reference, and prediction")
        if not row["id"].strip() or row["id"] in result:
            raise ValueError(f"{path}:{number}: missing or duplicate id")
        result[row["id"]] = row
    if not result:
        raise ValueError(f"{path}: no predictions")
    return result


def summarize_scripts(clips, field):
    chars, containing = Counter(), Counter()
    latin_only, no_letters = [], []
    for clip in clips:
        data = clip[field]
        chars.update(data["characters"])
        containing.update({key: int(value) for key, value in data["contains"].items()})
        if data["latin_only"]:
            latin_only.append(clip["id"])
        if not any(data["characters"].values()):
            no_letters.append(clip["id"])
    return {"characters": dict(chars), "clips_containing_script": dict(containing),
            "latin_only_clips": len(latin_only), "latin_only_ids": latin_only,
            "clips_without_letters_or_marks": len(no_letters), "no_letter_ids": no_letters}


def analyze_rows(rows):
    clips = []
    for clip_id, row in sorted(rows.items()):
        clips.append({"id": clip_id, "source_id": row.get("source_id"),
                      "reference_script": script_statistics(row["reference"]),
                      "prediction_script": script_statistics(row["prediction"]),
                      "ascii_reference_retention": ascii_reference_retention(row["reference"], row["prediction"])})
    total = sum(row["ascii_reference_retention"]["reference_token_count"] for row in clips)
    matched = sum(row["ascii_reference_retention"]["matched_token_count"] for row in clips)
    return {"samples": len(clips), "reference_scripts": summarize_scripts(clips, "reference_script"),
            "prediction_scripts": summarize_scripts(clips, "prediction_script"),
            "ascii_reference_retention": {"reference_token_count": total, "matched_token_count": matched,
                "bag_token_recall": matched / total if total else None,
                "bag_token_recall_percent": 100.0 * matched / total if total else None,
                "clips_with_reference_tokens": sum(row["ascii_reference_retention"]["reference_token_count"] > 0 for row in clips),
                "aggregation": "sum of within-clip clipped bag matches / sum of reference ASCII tokens"},
            "per_clip": clips}


def build_report(labelled_paths):
    models, anchor = {}, None
    for label, path in labelled_paths:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label) or label in models:
            raise ValueError("Labels must be unique nonempty ASCII letters, digits, underscores or hyphens")
        rows = load_rows(path)
        if anchor is None:
            anchor = rows
        else:
            if rows.keys() != anchor.keys():
                raise ValueError(f"{label}: prediction cohorts have different IDs")
            for clip_id, row in rows.items():
                for key in ("reference", "source_id", "audio_sha256"):
                    before, after = anchor[clip_id].get(key), row.get(key)
                    if before is not None and after is not None and before != after:
                        raise ValueError(f"{label}/{clip_id}: {key} differs between inputs")
        models[label] = {"input": {"path": str(Path(path).resolve()), "sha256": file_hash(path)},
                         **analyze_rows(rows)}
    if anchor is None:
        raise ValueError("Provide at least one labelled prediction file")
    return {"schema": SCHEMA, "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source_sha256": file_hash(__file__), "normalization": NORMALIZATION,
            "script_count_unit": "Unicode letters and combining marks in raw strings; block/name classification",
            "script_definition": {"devanagari_range": "0900-097F", "latin": "Unicode character name contains LATIN",
                                  "arabic_script_ranges": [[hex(a), hex(b)] for a, b in ARABIC_BLOCKS]},
            "cohort_check": "identical IDs and references; matching source/audio hashes wherever both files provide them",
            "models": models, "limitations": LIMITATIONS}


def render_markdown(report):
    lines = ["# Script and English-term retention diagnostic", "",
             "This is a text-only spelling/script diagnostic, not semantic or phonetic recognition accuracy.", "",
             "| Label | Clips | Devanagari clips | Latin clips | Arabic-script clips | Latin-only clips | Exact ASCII token matches | Bag recall % |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, data in report["models"].items():
        scripts, retention = data["prediction_scripts"], data["ascii_reference_retention"]
        counts = scripts["clips_containing_script"]
        percent = retention["bag_token_recall_percent"]
        formatted = "n/a" if percent is None else f"{percent:.2f}"
        lines.append(f"| {label} | {data['samples']} | {counts['devanagari']} | {counts['latin']} | {counts['arabic_script']} | {scripts['latin_only_clips']} | {retention['matched_token_count']}/{retention['reference_token_count']} | {formatted} |")
    lines += ["", "Reference tokens match `[a-z]+` after NFC, casefolding, punctuation-to-space normalization, and whitespace collapse. Matching is a clipped bag comparison within each clip; order is ignored and duplicate references require duplicate matches.", "",
              "The JSON contains input hashes, per-clip script counts, exact matched/missing token counts, and reference-script summaries.", "", "## Limits", ""]
    lines += ["- " + limitation for limitation in report["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", action="append", required=True, metavar="LABEL=PATH",
                        help="Repeat for each candidate evaluated on the same cohort")
    parser.add_argument("--output-prefix", type=Path,
                        help="Write PREFIX.json and PREFIX.md; otherwise print JSON")
    args = parser.parse_args(argv)
    labelled = []
    for item in args.prediction:
        label, separator, path = item.partition("=")
        if not separator or not path:
            raise ValueError("--prediction must use LABEL=PATH")
        labelled.append((label, Path(path)))
    report = build_report(labelled)
    if args.output_prefix:
        paths = {extension: Path(str(args.output_prefix) + extension) for extension in (".json", ".md")}
        if any(path.exists() for path in paths.values()):
            raise ValueError("Output already exists; use a new prefix to preserve previous diagnostics")
        args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
        paths[".json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        paths[".md"].write_text(render_markdown(report), encoding="utf-8")
        print(json.dumps({"event": "text_diagnostic_complete", "outputs": {key: str(path.resolve()) for key, path in paths.items()}}))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
