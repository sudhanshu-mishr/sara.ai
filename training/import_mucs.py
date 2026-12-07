#!/usr/bin/env python3
"""Freeze and download a small, recording-disjoint MUCS Hindi-English cohort.

The training references are publisher narrator scripts, with known timing and
transcription limitations. They are deliberately NOT marked as locally reviewed.
The upstream blind-test references were manually validated by their publishers;
the Hugging Face mirror transformation has not been independently audited.

Install numpy and soundfile. Example (all downloads stay in --output-dir):
  python -m training.import_mucs --output-dir /tmp/sara-mucs --sample-only
  python -m training.import_mucs --output-dir /tmp/sara-mucs

The first command freezes the complete candidate plan before downloading four
train and four validation examples. The second reuses that same immutable plan.
No model, model predictions, or output-dependent quality filters are used.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request


SCHEMA = "sara.mucs_import.v1"
SEED = 20261207
LICENSE = "CC-BY-SA-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
OFFICIAL_SOURCE = "https://www.openslr.org/104/"
PAPER_URL = "https://navana-tech.github.io/MUCS2021/MUCS-21-Paper.pdf"
SOURCES = {
    "train": {
        "dataset": "dianavdavidson/MUCS-Hinglish", "split": "train",
        "revision": "3c66ee127a7b0e0a746d4df1002858567135edc1", "total": 52825,
        "offsets": list(range(0, 52825, 2000)) + [52725],
    },
    "blindtest": {
        "dataset": "dianavdavidson/mucs-hinglish-blindtest", "split": "blindtest",
        "revision": "07274bd850f89cfcdb2bdec078f5ae7cdf1574ec", "total": 4026,
        "offsets": list(range(0, 4000, 500)) + [3926],
    },
}
LIMITATIONS = [
    "The train and derived validation references are narrator scripts; upstream reports timing errors, incomplete clips, inconsistent scripts, and merged English words.",
    "The upstream blind-test references were manually validated, but this mirror's transformation has not been independently audited.",
    "Real speaker identity is unavailable. Groups are tutorial recordings; the mirror speaker_id is retained as a publisher tutorial identifier, not a verified person identity.",
    "This is tutorial Hindi-English speech, not representative coverage of conversational Hinglish, accents, noise, or every domain.",
    "Normalized duplicate references and tutorial groups are excluded across this imported candidate pool; this is not a deduplication audit of the complete upstream corpus.",
    "The mirror cards say CC BY 4.0; upstream OpenSLR and MUCS data pages specify CC BY-SA 4.0. This import retains the upstream share-alike license and attribution.",
]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False)
                                 + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def normalized_reference(text):
    """Case/punctuation/whitespace-insensitive, preserving Indic vowel marks."""
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(char if unicodedata.category(char)[0] in "LMN"
                             else " " for char in text).split())


def rank(seed, namespace, value):
    return hashlib.sha256(f"{seed}:{namespace}:{value}".encode()).hexdigest()


def parse_row(wrapped, source_key):
    source = SOURCES[source_key]
    raw, index = wrapped["row"], wrapped["row_idx"]
    segment_id = raw.get("segment_id")
    if not isinstance(index, int) or not 0 <= index < source["total"]:
        raise ValueError("Invalid publisher row index")
    if not isinstance(segment_id, str) or not re.fullmatch(r"[A-Za-z0-9]+_[A-Za-z0-9]+_\d+", segment_id):
        raise ValueError("Unexpected segment_id; recording grouping cannot be inferred safely")
    recording, part = segment_id.rsplit("_", 1)
    publisher_id = str(raw.get("speaker_id", ""))
    if publisher_id != recording.split("_", 1)[0]:
        raise ValueError("Publisher tutorial identifier does not match segment_id")
    transcript = raw.get("transcript")
    if not isinstance(transcript, str):
        raise ValueError("Publisher transcript must be a string")
    audio = raw.get("audio")
    if not isinstance(audio, list) or len(audio) != 1 or not isinstance(audio[0].get("src"), str):
        raise ValueError("Expected exactly one publisher audio URL")
    validate_audio_url(audio[0]["src"], source_key, index)
    return {
        "id": f"mucs_{source_key}_{segment_id}", "segment_id": segment_id,
        "source_key": source_key, "source_row_index": index,
        "recording_id": recording, "publisher_speaker_id": publisher_id,
        "segment_part": str(raw.get("segment_part", part)),
        "text": transcript, "normalized_text": normalized_reference(transcript),
        "text_sha256": hashlib.sha256(transcript.encode()).hexdigest(),
    }


def validate_audio_url(url, source_key, index):
    source = SOURCES[source_key]
    parsed = urllib.parse.urlsplit(url)
    prefix = (f"/cached-assets/{source['dataset']}/--/{source['revision']}"
              f"/--/default/{source['split']}/{index}/audio/")
    if parsed.scheme != "https" or parsed.netloc != "datasets-server.huggingface.co" or not parsed.path.startswith(prefix):
        raise ValueError("Audio URL does not belong to the pinned dataset revision and row")


def balanced_order(rows, seed):
    """Hash-ranked tutorial groups, then hash-ranked segments, round-robin."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["recording_id"]].append(row)
    keys = sorted(groups, key=lambda group: (rank(seed, "recording", group), group))
    for group in groups.values():
        group.sort(key=lambda row: (rank(seed, "segment", row["id"]), row["id"]))
    return [groups[key][offset] for offset in range(max(map(len, groups.values()), default=0))
            for key in keys if offset < len(groups[key])]


def make_plan(train_rows, blind_rows, seed=SEED):
    """Freeze disjoint candidate queues without downloading or scoring audio."""
    for rows in (train_rows, blind_rows):
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("Duplicate publisher segment IDs in metadata pool")
    blind_recordings = {row["recording_id"] for row in blind_rows}
    blind_families = {row["publisher_speaker_id"] for row in blind_rows}
    rejected, eligible_train = [], []
    for row in train_rows:
        if row["recording_id"] in blind_recordings or row["publisher_speaker_id"] in blind_families:
            rejected.append({"id": row["id"], "reason": "tutorial_also_in_blind_pool"})
        else:
            eligible_train.append(row)
    # Hash partitioning uses the publisher's numeric tutorial key as an additional
    # conservative guard when several recording tokens share that same key.
    is_validation = lambda row: int(rank(seed, "validation_tutorial", row["publisher_speaker_id"]), 16) % 5 == 0
    pools = {
        "test": blind_rows,
        "validation": [row for row in eligible_train if is_validation(row)],
        "train": [row for row in eligible_train if not is_validation(row)],
    }
    seen_text, selections = {}, {}
    # Reserve all higher-priority candidate references, including replacement
    # candidates, so later duration rejection cannot introduce cross-split text.
    for split in ("test", "validation", "train"):
        selections[split] = []
        for row in balanced_order(pools[split], seed):
            text = row["normalized_text"]
            if not text:
                rejected.append({"id": row["id"], "reason": "empty_normalized_reference"})
            elif text in seen_text:
                rejected.append({"id": row["id"], "reason": "duplicate_normalized_reference",
                                 "reserved_by_split": seen_text[text]})
            else:
                selections[split].append(dict(row, split=split))
                seen_text[text] = split
    return selections, rejected


def get_bytes(url, maximum=10_000_000):
    request = urllib.request.Request(url, headers={"User-Agent": "SARA-MUCS-reproducible-import/1"})
    for attempt in range(3):
        delay = 1 + attempt
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                body = response.read(maximum + 1)
            if len(body) > maximum:
                raise ValueError("HTTP response exceeds import size limit")
            return body
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
            retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
            if retry_after.isdigit():
                if int(retry_after) > 60:
                    # Leave a long server cooldown to the caller; do not retry
                    # sooner than the provider requested or change the cohort.
                    raise
                delay = max(delay, int(retry_after))
        except (TimeoutError, urllib.error.URLError):
            if attempt == 2:
                raise
        time.sleep(delay)


def rows_url(source_key, offset, length=100):
    source = SOURCES[source_key]
    return "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode({
        "dataset": source["dataset"], "config": "default", "split": source["split"],
        "offset": offset, "length": length,
    })


def fetch_page(root, source_key, offset, refresh=False, length=100):
    path = root / "cache" / "rows" / f"{source_key}-{offset}-{length}.json"
    if refresh or not path.exists():
        body = get_bytes(rows_url(source_key, offset, length))
        parsed = json.loads(body)
        write_json(path, parsed)
    else:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    if parsed.get("num_rows_total") != SOURCES[source_key]["total"]:
        raise ValueError("Dataset row count changed; update and review the pinned source explicitly")
    rows = parsed.get("rows", [])
    if [row.get("row_idx") for row in rows] != list(range(offset, offset + length)):
        raise ValueError("Incomplete or unordered metadata page")
    for row in rows:
        parse_row(row, source_key)
    return parsed


def fetch_metadata(root, workers):
    jobs = [(key, offset) for key, source in SOURCES.items() for offset in source["offsets"]]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pages = list(executor.map(lambda job: fetch_page(root, *job), jobs))
    rows, urls, page_evidence = defaultdict(list), {}, []
    for (source_key, offset), page in zip(jobs, pages):
        for wrapped in page["rows"]:
            parsed = parse_row(wrapped, source_key)
            rows[source_key].append(parsed)
            urls[parsed["id"]] = wrapped["row"]["audio"][0]["src"]
        stable_page = [parse_row(row, source_key) for row in page["rows"]]
        page_evidence.append({"source_key": source_key, "offset": offset,
                              "length": 100, "stable_metadata_sha256": digest(stable_page)})
    return rows, urls, page_evidence


class DownloadBudget:
    def __init__(self, root, maximum):
        self.maximum = maximum
        # Count previous rejected downloads too when resuming the same cohort.
        states = [json.loads(path.read_text(encoding="utf-8"))
                  for path in (root / "prepared").glob("*.json")]
        self.used = sum(state["downloaded_bytes"] for state in states)
        tracked = {state["row"]["audio_path"] for state in states if "row" in state}
        self.used += sum(path.stat().st_size for path in (root / "audio").rglob("*.wav")
                         if str(path.relative_to(root)) not in tracked)
        self.lock = threading.Lock()

    def charge(self, size):
        with self.lock:
            self.used += size
            if self.used > self.maximum:
                raise ValueError("Audio download budget exceeded; frozen plan was not changed")


def script_statistics(text):
    tokens = normalized_reference(text).split()
    hindi = sum(any("\u0900" <= char <= "\u097f" for char in token) for token in tokens)
    latin = sum(any("LATIN" in unicodedata.name(char, "") for char in token) for token in tokens)
    return {"token_count": len(tokens), "tokens_with_devanagari": hindi,
            "tokens_with_latin": latin, "contains_both_scripts": bool(hindi and latin),
            "latin_token_fraction": latin / len(tokens) if tokens else 0}


def manifest_row(candidate, audio_relative, audio_sha, frames, sample_rate):
    source = SOURCES[candidate["source_key"]]
    duration = frames / sample_rate
    is_blind = candidate["source_key"] == "blindtest"
    return {
        "id": candidate["id"], "split": candidate["split"], "audio_path": audio_relative,
        "text": candidate["text"], "transcription": candidate["text"],
        "raw_transcription": candidate["text"], "text_sha256": candidate["text_sha256"],
        "normalized_text_sha256": hashlib.sha256(candidate["normalized_text"].encode()).hexdigest(),
        "source_id": "mucs:" + candidate["recording_id"],
        "recording_id": candidate["recording_id"], "video_id": candidate["recording_id"],
        "publisher_speaker_id": candidate["publisher_speaker_id"],
        "speaker_identity_status": "unknown_publisher_id_is_tutorial_identifier",
        "segment_id": candidate["segment_id"], "segment_part": candidate["segment_part"],
        "source_sha256": audio_sha, "source_hash_scope": "downloaded_publisher_segment_wav",
        "audio_sha256": audio_sha, "source_recording_sha256": None,
        "start_seconds": 0.0, "end_seconds": duration, "duration_seconds": duration,
        "time_coordinates": "relative_to_publisher_segment_not_original_recording",
        "sample_rate": sample_rate, "channels": 1, "audio_frames": frames,
        "label_status": "publisher_verified_reference" if is_blind else "publisher_reference",
        "audio_alignment_status": "publisher_segmented",
        "reference_type": "upstream_manually_validated_blind_reference" if is_blind else "publisher_narrator_script",
        "local_listening_review_status": "not_reviewed",
        "mirror_transformation_audit_status": "not_independently_audited",
        "stt_allowed": True, "rights_evidence_status": "public_license_recorded",
        "rights_reference": OFFICIAL_SOURCE, "license": LICENSE, "license_url": LICENSE_URL,
        "attribution": "MUCS 2021 — Multilingual and Code-Switching ASR Challenges for Low Resource Indian Languages; Anuj Diwan et al. (Interspeech 2021); source tutorials: Spoken Tutorial Project, IIT Bombay; distribution: OpenSLR 104; Hugging Face conversion: dianavdavidson",
        "license_metadata_conflict": "Mirror card says CC BY 4.0; retain upstream CC BY-SA 4.0.",
        "dataset": source["dataset"], "dataset_revision": source["revision"],
        "source_row_index": candidate["source_row_index"],
        "original_public_split": source["split"], "source_reference": OFFICIAL_SOURCE,
        "source_row_reference": rows_url(candidate["source_key"], candidate["source_row_index"], 1),
        "task_domain": "Hindi-English code-switching tutorial speech",
        "script_statistics": script_statistics(candidate["text"]),
    }


def prepare_one(root, candidate, url, budget):
    import numpy as np
    import soundfile as sf

    state_path = root / "prepared" / (candidate["id"] + ".json")
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["candidate_sha256"] != digest(candidate):
            raise ValueError("Cached prepared candidate differs from frozen metadata")
        if state.get("row"):
            path = root / state["row"]["audio_path"]
            if not path.is_file() or file_hash(path) != state["row"]["audio_sha256"]:
                raise ValueError("Cached audio changed after import")
        return state
    validate_audio_url(url, candidate["source_key"], candidate["source_row_index"])
    try:
        body = get_bytes(url, maximum=3_000_000)
    except urllib.error.HTTPError as exc:
        if exc.code not in (401, 403):
            raise
        page = fetch_page(root, candidate["source_key"], candidate["source_row_index"], refresh=True, length=1)
        refreshed = parse_row(page["rows"][0], candidate["source_key"])
        if refreshed != {key: value for key, value in candidate.items() if key != "split"}:
            raise ValueError("Source row changed when refreshing expired audio URL")
        body = get_bytes(page["rows"][0]["row"]["audio"][0]["src"], maximum=3_000_000)
    budget.charge(len(body))
    relative = f"audio/{candidate['split']}/{candidate['id']}.wav"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".download")
    temporary.write_bytes(body)
    state = {"candidate_sha256": digest(candidate), "id": candidate["id"],
             "downloaded_bytes": len(body), "original_audio_sha256": hashlib.sha256(body).hexdigest()}
    try:
        info = sf.info(temporary)
        duration = info.frames / info.samplerate
        if info.samplerate != 16000 or info.channels != 1 or info.format != "WAV":
            state["rejection_reason"] = "requires_audio_conversion_outside_this_fixed_import_protocol"
        elif not 0.5 <= duration <= 20.0:
            state["rejection_reason"] = "duration_outside_0.5_to_20_seconds"
            state["duration_seconds"] = duration
        else:
            samples, _ = sf.read(temporary, dtype="float32")
            if not np.isfinite(samples).all():
                state["rejection_reason"] = "nonfinite_audio_samples"
            else:
                temporary.replace(path)
                state["row"] = manifest_row(candidate, relative, state["original_audio_sha256"],
                                            info.frames, info.samplerate)
    finally:
        temporary.unlink(missing_ok=True)
    write_json(state_path, state)
    return state


def check_separation(splits):
    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            for field in ("source_id", "publisher_speaker_id", "source_sha256", "id", "audio_path", "normalized_text_sha256"):
                overlap = {row[field] for row in splits[left]} & {row[field] for row in splits[right]}
                if overlap:
                    raise ValueError(f"Cross-split leakage: {left}/{right} share {field}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-count", type=int, default=512)
    parser.add_argument("--validation-count", type=int, default=32)
    parser.add_argument("--test-count", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-download-mb", type=float, default=250)
    parser.add_argument("--sample-only", action="store_true", help="Prepare four train/validation examples from the immutable full plan")
    args = parser.parse_args(argv)
    if min(args.train_count, args.validation_count, args.test_count, args.workers, args.max_download_mb) <= 0:
        parser.error("Counts, workers, and download budget must be positive")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows, urls, pages = fetch_metadata(root, args.workers)
    queues, rejected = make_plan(rows["train"], rows["blindtest"], args.seed)
    counts = {"train": args.train_count, "validation": args.validation_count, "test": args.test_count}
    plan = {"schema": SCHEMA, "seed": args.seed, "target_counts": counts,
            "sources": SOURCES, "metadata_pages": pages,
            "selection_method": "fixed source-row windows; seeded recording-balanced hash order; hash-held-out tutorial groups; blind > validation > train normalized-text reservation",
            "audio_eligibility": "intact WAV, mono, 16000 Hz, finite samples, duration 0.5 through 20 seconds; no model-output filters",
            "candidates": queues, "metadata_rejections": rejected}
    plan["plan_sha256"] = digest(plan)
    plan_path = root / "selection_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Existing frozen plan differs; use a new output directory for a new experiment")
    write_json(plan_path, plan)
    write_json(root / "PROVENANCE.json", {
        "schema": SCHEMA, "upstream_source": OFFICIAL_SOURCE, "paper": PAPER_URL,
        "upstream_data_page": "https://navana-tech.github.io/MUCS2021/data.html",
        "license": LICENSE, "license_url": LICENSE_URL, "sources": SOURCES,
        "limitations": LIMITATIONS, "ordinary_public_test": "not used",
        "training_label_safeguard": "Use --allow-weak-labels explicitly; no local human review is claimed.",
    })
    print(json.dumps({"event": "plan_frozen", "sha256": plan["plan_sha256"],
                      "candidate_counts": {key: len(value) for key, value in queues.items()}}, sort_keys=True), flush=True)
    for split, count in counts.items():
        if len(queues[split]) < count:
            raise ValueError(f"Insufficient {split} candidates; frozen protocol needs a separately reviewed expansion")
    budget = DownloadBudget(root, int(args.max_download_mb * 1_000_000))
    selected, audio_rejections = {}, []
    split_order = ("train", "validation") if args.sample_only else ("validation", "train", "test")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for split in split_order:
            target = min(4, counts[split]) if args.sample_only else counts[split]
            accepted, cursor, last_reported = [], 0, 0
            while len(accepted) < target:
                batch = queues[split][cursor:cursor + min(args.workers, target - len(accepted))]
                if not batch:
                    raise ValueError(f"Exhausted eligible {split} candidates; no protocol change was made")
                cursor += len(batch)
                outcomes = list(executor.map(lambda row: prepare_one(root, row, urls[row["id"]], budget), batch))
                for state in outcomes:
                    if "row" in state:
                        accepted.append(state["row"])
                    else:
                        audio_rejections.append(state)
                if len(accepted) - last_reported >= 32 or len(accepted) == target:
                    print(json.dumps({"event": "audio_progress", "split": split,
                                      "accepted": len(accepted), "target": target,
                                      "audio_bytes_accounted": budget.used}, sort_keys=True), flush=True)
                    last_reported = len(accepted)
            selected[split] = accepted
            filename = f"sample_{split}.jsonl" if args.sample_only else f"{split}.jsonl"
            write_jsonl(root / filename, accepted)
    check_separation(selected)
    summary = {
        "schema": SCHEMA, "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "plan_sha256": plan["plan_sha256"], "sample_only": args.sample_only,
        "audio_bytes_accounted": budget.used, "license": LICENSE, "limitations": LIMITATIONS,
        "splits": {split: {
            "count": len(items), "hours": sum(item["duration_seconds"] for item in items) / 3600,
            "recording_groups": len({item["source_id"] for item in items}),
            "min_duration_seconds": min(item["duration_seconds"] for item in items),
            "max_duration_seconds": max(item["duration_seconds"] for item in items),
            "mixed_script_references": sum(item["script_statistics"]["contains_both_scripts"] for item in items),
            "label_status_counts": dict(Counter(item["label_status"] for item in items)),
            "manifest_sha256": file_hash(root / (f"sample_{split}.jsonl" if args.sample_only else f"{split}.jsonl")),
        } for split, items in selected.items()},
        "metadata_rejection_counts": dict(Counter(item["reason"] for item in rejected)),
        "audio_rejections": audio_rejections,
        "separation_checks": "recording, publisher tutorial key, audio hash, clip id, path, and normalized transcript disjoint",
    }
    write_json(root / ("sample_summary.json" if args.sample_only else "summary.json"), summary)
    print(json.dumps({"event": "completed", "output_dir": str(root),
                      "counts": {key: len(value) for key, value in selected.items()}}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
