#!/usr/bin/env python3
"""Prepare explicitly permitted, weak-label STT experiments from audio and VTT.

Only Python's standard library, FFmpeg and FFprobe are needed. This tool preserves
the original recordings and captions. It does not perform acoustic alignment,
correct transcripts, verify documentary permissions, or prepare TTS voices.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import html
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import wave

SAMPLE_RATE = 16000
SPLITS = ("train", "validation", "test", "stress")
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
STAMP = r"(?:\d{2,}:)?\d{2}:\d{2}\.\d{3}"
TIMING = re.compile(rf"^\s*({STAMP})\s+-->\s+({STAMP})(?:[ \t]+.*)?$")
ANNOTATION = re.compile(r"\[[^\]]*\]")
TERMINAL = re.compile(r"[.?!।…][\"']?$")


@dataclass(frozen=True)
class Cue:
    index: int
    start_ms: int
    end_ms: int
    text_raw: str
    text: str
    identifier: str | None = None


@dataclass(frozen=True)
class ChunkConfig:
    intro_ms: int = 60000
    outro_ms: int = 60000
    min_cue_ms: int = 200
    neighbor_guard: int = 1
    max_gap_ms: int = 200
    min_clip_ms: int = 4000
    min_preferred_ms: int = 12000
    preferred_limit_ms: int = 18000
    max_clip_ms: int = 20000
    min_words: int = 8
    min_wps: float = 0.6
    max_wps: float = 5.5

    def validate(self) -> None:
        if min(self.intro_ms, self.outro_ms, self.max_gap_ms, self.neighbor_guard) < 0:
            raise ValueError("Guard durations, gaps and neighboring-cue count must be nonnegative")
        if not (0 < self.min_cue_ms <= self.min_clip_ms <= self.min_preferred_ms
                <= self.preferred_limit_ms <= self.max_clip_ms <= 30000):
            raise ValueError("Require 0 < min cue <= min clip <= preferred minimum <= target <= max clip <= 30 s")
        if self.min_words < 1 or not (0 < self.min_wps <= self.max_wps):
            raise ValueError("Invalid text-density limits")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def parse_timestamp(value: str) -> int:
    pieces = value.split(":")
    if len(pieces) == 2:
        hours = 0
        minutes, seconds = pieces
    else:
        hours, minutes, seconds = pieces
        hours = int(hours)
    sec, ms = seconds.split(".")
    if not (0 <= int(minutes) < 60 and 0 <= int(sec) < 60):
        raise ValueError(f"Invalid WebVTT timestamp: {value}")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(sec)) * 1000 + int(ms)


def parse_vtt(path: Path) -> list[Cue]:
    """Parse cues without rewriting words; retain the original text separately."""
    content = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    blocks = [block for block in re.split(r"\n[ \t]*\n", content) if block.strip()]
    if not blocks or not re.match(r"^WEBVTT(?:[ \t]|$)", blocks[0].splitlines()[0]):
        raise ValueError(f"Missing WEBVTT header: {path}")
    if "-->" in blocks[0]:
        raise ValueError(f"Missing blank line between WebVTT header and cues: {path}")
    cues: list[Cue] = []
    for block in blocks[1:]:
        lines = block.strip("\n").splitlines()
        first = lines[0].strip()
        if first in {"STYLE", "REGION", "NOTE"} or first.startswith(("NOTE ", "NOTE\t")):
            continue
        timing_index = 0 if "-->" in lines[0] else 1
        if timing_index >= len(lines) or not (match := TIMING.match(lines[timing_index])):
            raise ValueError(f"Malformed WebVTT cue near {first!r}: {path}")
        start, end = (parse_timestamp(value) for value in match.groups())
        if end <= start:
            raise ValueError(f"Nonpositive WebVTT cue interval at {first!r}: {path}")
        if cues and start < cues[-1].start_ms:
            raise ValueError(f"Out-of-order WebVTT cue at {first!r}: {path}")
        raw = "\n".join(lines[timing_index + 1:])
        # Remove WebVTT formatting/voice/timestamp tags, not transcript words.
        clean = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", "", raw))).strip()
        cues.append(Cue(len(cues) + 1, start, end, raw, clean, lines[0] if timing_index else None))
    if not cues:
        raise ValueError(f"No cues found: {path}")
    return cues


def resolve_splits(sources: list[dict], config: dict) -> dict[str, str]:
    """Accept video/source-ID -> split, or split -> list of video/source IDs."""
    aliases = {}
    for source in sources:
        for key in (source["video_id"], source["source_id"]):
            if key in aliases and aliases[key] != source["video_id"]:
                raise ValueError(f"Ambiguous source alias: {key}")
            aliases[key] = source["video_id"]
    assignments = []
    if config and all(isinstance(value, list) for value in config.values()):
        for split, keys in config.items():
            assignments.extend((key, split) for key in keys)
    elif all(isinstance(value, str) for value in config.values()):
        assignments = list(config.items())
    else:
        raise ValueError("Splits must map source IDs to split names, or split names to source-ID lists")
    result = {}
    for key, split in assignments:
        if key not in aliases:
            raise ValueError(f"Unknown source in split file: {key}")
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; use {SPLITS}")
        video_id = aliases[key]
        if video_id in result and result[video_id] != split:
            raise ValueError(f"Source split leakage: {video_id} assigned to multiple splits")
        result[video_id] = split
    missing = sorted({source["video_id"] for source in sources} - set(result))
    if missing:
        raise ValueError(f"Sources missing from split file: {missing}")
    digest_split = {}
    for source in sources:
        digest = source.get("sha256") or source.get("source_sha256")
        split = result[source["video_id"]]
        if digest and digest in digest_split and digest_split[digest] != split:
            raise ValueError("Identical source audio SHA-256 appears in different splits")
        if digest:
            digest_split[digest] = split
    return result


def load_permissions(path: Path | None, sources: list[dict]) -> tuple[dict, dict]:
    if path is None:
        return {}, {}
    obj = json.loads(path.read_text(encoding="utf-8"))
    entries = obj.get("sources") if isinstance(obj, dict) else obj
    if not isinstance(entries, list):
        raise ValueError("Permissions must be a list of records or an object with a sources list")
    aliases = {key: s["video_id"] for s in sources for key in (s["video_id"], s["source_id"])}
    result = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Permission entries must be objects")
        identities = [entry[key] for key in ("video_id", "source_id") if entry.get(key)]
        if not identities or any(identity not in aliases for identity in identities):
            raise ValueError(f"Unknown/missing source in permissions: {identities}")
        resolved = {aliases[identity] for identity in identities}
        if len(resolved) != 1:
            raise ValueError("Permission video_id and source_id refer to different sources")
        video_id = resolved.pop()
        if video_id in result:
            raise ValueError(f"Duplicate permission record: {video_id}")
        result[video_id] = dict(entry)
    evidence = {
        "permission_manifest_sha256": sha256_file(path),
        "evidence_text": obj.get("evidence_text") if isinstance(obj, dict) else None,
        "documentary_evidence_verified": False,
        "note": "The preparer records the supplied declaration; it does not verify a licence or external evidence.",
    }
    return result, evidence


def candidate_chunks(source: dict, cues: list[Cue], config: ChunkConfig, split: str,
                     permission: dict | None = None) -> tuple[list[dict], dict]:
    config.validate()
    audio_end_ms = math.floor(float(source["duration_seconds"]) * 1000)
    rejected: dict[int, list[str]] = {}
    overlap_indices = set()
    furthest_end, furthest_index = -1, -1
    for index, cue in enumerate(cues):
        if cue.start_ms < furthest_end:
            overlap_indices.update((index, furthest_index))
        if cue.end_ms > furthest_end:
            furthest_end, furthest_index = cue.end_ms, index
    for index, cue in enumerate(cues):
        reasons = []
        if ANNOTATION.search(cue.text): reasons.append("bracket_annotation")
        if not cue.text: reasons.append("empty_text")
        if cue.end_ms - cue.start_ms < config.min_cue_ms: reasons.append("very_short_cue")
        if cue.end_ms - cue.start_ms > config.max_clip_ms: reasons.append("cue_over_max_clip")
        if cue.start_ms < 0 or cue.end_ms <= cue.start_ms: reasons.append("invalid_interval")
        if cue.end_ms > audio_end_ms: reasons.append("past_audio_endpoint")
        if cue.start_ms < config.intro_ms: reasons.append("intro_guard")
        if config.outro_ms and cue.end_ms > audio_end_ms - config.outro_ms: reasons.append("outro_guard")
        if index in overlap_indices: reasons.append("overlapping_cue")
        if reasons: rejected[index] = reasons
    direct_reasons = Counter(reason for reasons in rejected.values() for reason in reasons)
    for index in list(rejected):
        for neighbor in range(max(0, index-config.neighbor_guard), min(len(cues), index+config.neighbor_guard+1)):
            rejected.setdefault(neighbor, ["neighbor_of_rejected_cue"])
    runs, run = [], []
    for index, cue in enumerate(cues):
        if index in rejected:
            if run: runs.append(run); run = []
            continue
        if run and (cue.start_ms - run[-1].end_ms > config.max_gap_ms or cue.start_ms < run[-1].end_ms):
            runs.append(run); run = []
        run.append(cue)
    if run: runs.append(run)
    tentative = []
    for run in runs:
        parts, part = [], []
        for cue in run:
            if part and cue.end_ms - part[0].start_ms > config.max_clip_ms:
                parts.append(part); part = []
            part.append(cue)
            duration_ms = cue.end_ms - part[0].start_ms
            if duration_ms >= config.preferred_limit_ms or (duration_ms >= config.min_preferred_ms and TERMINAL.search(cue.text)):
                parts.append(part); part = []
        if part:
            if parts and part[-1].end_ms-part[0].start_ms < config.min_clip_ms and part[-1].end_ms-parts[-1][0].start_ms <= config.max_clip_ms:
                parts[-1].extend(part)
            else:
                parts.append(part)
        tentative.extend(parts)
    permission = permission or {}
    rows, dropped = [], Counter()
    video_id = source["video_id"]
    for part in tentative:
        start_ms, end_ms = part[0].start_ms, part[-1].end_ms
        duration = (end_ms-start_ms)/1000
        text = " ".join(cue.text for cue in part)
        words = len(text.split())
        if duration < config.min_clip_ms/1000:
            dropped["shorter_than_min_clip"] += 1; continue
        if words < config.min_words:
            dropped["too_few_whitespace_tokens"] += 1; continue
        if not config.min_wps <= words/duration <= config.max_wps:
            dropped["implausible_whitespace_token_density"] += 1; continue
        rows.append({
            "id": f"{video_id}_{part[0].index:06d}_{part[-1].index:06d}",
            "audio_path": None, "text": text, "split": split,
            "source_id": source["source_id"], "video_id": video_id,
            "source_sha256": source["sha256"], "source_vtt_sha256": source["vtt_sha256"],
            "start_seconds": start_ms/1000, "end_seconds": end_ms/1000, "duration_seconds": duration,
            "start_ms": start_ms, "end_ms": end_ms,
            "cue_ids": [f"{video_id}_{cue.index:06d}" for cue in part],
            "cue_texts_raw": [cue.text_raw for cue in part],
            "whitespace_tokens": words, "label_status": "unreviewed_auto_caption",
            "audio_alignment_status": "not_checked", "acoustic_alignment": "not_checked",
            "reviewed": False, "speaker_id": None, "training_eligible": False,
            "dataset_status": "weak_label_candidate", "experimental_training_allowed": False,
            "stt_allowed": permission.get("stt_allowed") is True,
            "rights_reference": permission.get("rights_reference"),
            "rights_evidence_status": permission.get("rights_evidence_status", "not_recorded"),
            "documentary_evidence_verified": False, "voice_use_permission_status": "not_recorded",
            "review_flags": ["transcript_unreviewed", "audio_alignment_unchecked", "speaker_boundaries_unknown"],
        })
    summary = {
        "video_id": video_id, "source_id": source["source_id"], "split": split,
        "source_cues": len(cues), "direct_rejected_cue_reasons": dict(direct_reasons),
        "excluded_cues_including_neighbors": len(rejected), "continuous_runs": len(runs),
        "tentative_chunks": len(tentative), "dropped_chunks": dict(dropped),
        "candidate_count": len(rows), "candidate_seconds": round(sum(row["duration_seconds"] for row in rows), 6),
    }
    return rows, summary


def select_candidates(rows: list[dict], seed: int, train_per_source: int = 0,
                      validation_limit: int = 0, test_limit: int = 0, stress_limit: int = 0) -> list[dict]:
    limits = {"validation": validation_limit, "test": test_limit, "stress": stress_limit}
    if min(train_per_source, *limits.values()) < 0:
        raise ValueError("Selection limits must be nonnegative; zero means unlimited")
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        group = (row["split"], row["source_id"] if row["split"] == "train" else "all")
        groups.setdefault(group, []).append(row)
    selected = []
    for (split, source_id), group in sorted(groups.items()):
        group = sorted(group, key=lambda row: row["id"])
        limit = train_per_source if split == "train" else limits[split]
        if limit and len(group) > limit:
            random_seed = int(hashlib.sha256(f"{seed}:{split}:{source_id}".encode()).hexdigest(), 16)
            group = random.Random(random_seed).sample(group, limit)
        selected.extend(group)
    return sorted(selected, key=lambda row: (SPLITS.index(row["split"]), row["video_id"], row["start_ms"]))


def assert_export_allowed(rows: list[dict], allow_weak_labels: bool) -> None:
    if not allow_weak_labels:
        raise ValueError("These are unreviewed, unaligned captions. Use --allow-weak-labels only for an explicit experimental run, or --candidates-only for an audit.")
    denied = sorted({row["source_id"] for row in rows if row.get("stt_allowed") is not True
                     or not isinstance(row.get("rights_reference"), str) or not row["rights_reference"].strip()})
    if denied:
        raise ValueError(f"Missing explicit STT permission and rights_reference for selected sources: {denied}")


def check_wav(path: Path, expected_frames: int) -> dict:
    with wave.open(str(path), "rb") as handle:
        values = {"sample_rate": handle.getframerate(), "channels": handle.getnchannels(),
                  "sample_width_bytes": handle.getsampwidth(), "num_frames": handle.getnframes()}
        if values != {"sample_rate": SAMPLE_RATE, "channels": 1, "sample_width_bytes": 2, "num_frames": expected_frames}:
            raise ValueError(f"Unexpected WAV format or truncated frame count for {path}: {values}; expected {expected_frames} frames")
        if len(handle.readframes(expected_frames)) != expected_frames * 2:
            raise ValueError(f"Truncated PCM payload: {path}")
    return values


def export_clip(row: dict, source_audio: Path, output_dir: Path, ffmpeg: str) -> dict:
    relative = Path("audio") / row["video_id"] / f"{row['id']}.wav"
    destination = output_dir / relative
    metadata_path = destination.with_suffix(".wav.json")
    frames = (row["end_ms"]-row["start_ms"]) * SAMPLE_RATE // 1000
    expected = {"exporter_version": 1, "id": row["id"], "source_sha256": row["source_sha256"],
                "source_vtt_sha256": row["source_vtt_sha256"], "start_ms": row["start_ms"], "end_ms": row["end_ms"],
                "sample_rate": SAMPLE_RATE, "channels": 1, "sample_width_bytes": 2, "num_frames": frames}
    reused = False
    if destination.exists() or metadata_path.exists():
        if not destination.exists() or not metadata_path.exists():
            raise ValueError(f"Incomplete checkpoint at {destination}; use a fresh output directory or inspect the orphaned file")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Refusing to overwrite a clip from changed source data or boundaries: {destination}")
        check_wav(destination, frames)
        if sha256_file(destination) != metadata.get("audio_sha256"):
            raise ValueError(f"Existing WAV checksum differs from checkpoint: {destination}")
        reused = True
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{row['id']}.", suffix=".wav", dir=destination.parent)
        os.close(fd)
        try:
            command = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
                       "-ss", f"{row['start_seconds']:.6f}", "-i", str(source_audio),
                       "-t", f"{row['duration_seconds']:.6f}", "-map", "0:a:0", "-vn", "-ac", "1",
                       "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-threads", "1", "-f", "wav", "-y", tmp]
            completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
            if completed.returncode:
                raise ValueError(f"FFmpeg failed for {row['id']}: {completed.stderr.strip()[:2000]}")
            check_wav(Path(tmp), frames)
            metadata = {**expected, "audio_sha256": sha256_file(Path(tmp)), "size_bytes": Path(tmp).stat().st_size}
            os.replace(tmp, destination)
            atomic_text(metadata_path, json_text(metadata))
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    return {**row, "audio_path": relative.as_posix(), "sample_rate": SAMPLE_RATE, "num_frames": frames,
            "audio_sha256": metadata["audio_sha256"], "audio_bytes": destination.stat().st_size,
            "dataset_status": "experimental_weak_labels", "experimental_training_allowed": True,
            "clip_duration_check": "exact_frame_count", "export_reused": reused}


def load_sources(manifest: Path, ffprobe: str) -> tuple[list[dict], dict[str, Path], dict[str, list[Cue]]]:
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError("Source manifest is empty")
    sources, audio_paths, cues_by_id = [], {}, {}
    source_ids = set()
    for row in records:
        video_id, source_id = row.get("video_id"), row.get("source_id")
        if not isinstance(video_id, str) or not SAFE_ID.fullmatch(video_id) or not isinstance(source_id, str) or not SAFE_ID.fullmatch(source_id):
            raise ValueError("Each source needs a safe video_id and source_id")
        if video_id in audio_paths or source_id in source_ids:
            raise ValueError(f"Duplicate source/video ID: {video_id}")
        audio_value = row.get("audio_path")
        vtt_value = row.get("vtt_path") or row.get("caption_vtt_path")
        if not isinstance(audio_value, str) or not isinstance(vtt_value, str):
            raise ValueError(f"Source {video_id} needs audio_path and vtt_path")
        audio_path = (manifest.parent / audio_value).resolve()
        vtt_path = (manifest.parent / vtt_value).resolve()
        digest, vtt_digest = sha256_file(audio_path), sha256_file(vtt_path)
        for recorded, actual, name in [(row.get("sha256"), digest, "audio"), (row.get("vtt_sha256"), vtt_digest, "VTT")]:
            if recorded and recorded != actual:
                raise ValueError(f"Source {video_id} {name} checksum changed; original intake remains untouched")
        probe = subprocess.run([ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(audio_path)],
                               capture_output=True, text=True, check=True, timeout=60)
        metadata = json.loads(probe.stdout)
        if not any(stream.get("codec_type") == "audio" for stream in metadata.get("streams", [])):
            raise ValueError(f"No audio stream in {audio_path}")
        duration = float(metadata.get("format", {}).get("duration", 0))
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid source duration: {video_id}")
        sources.append({**row, "sha256": digest, "vtt_sha256": vtt_digest, "duration_seconds": duration})
        audio_paths[video_id] = audio_path
        source_ids.add(source_id)
        cues_by_id[video_id] = parse_vtt(vtt_path)
    return sources, audio_paths, cues_by_id


def prepare(args: argparse.Namespace) -> dict:
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffprobe or (not args.candidates_only and not ffmpeg):
        raise ValueError("FFprobe is required; WAV export also requires FFmpeg")
    config = ChunkConfig(int(round(args.intro_seconds*1000)), int(round(args.outro_seconds*1000)))
    config.validate()
    manifest = args.source_manifest.resolve()
    output = args.output_dir.resolve()
    sources, audio_paths, cues_by_id = load_sources(manifest, ffprobe)
    assignments = resolve_splits(sources, json.loads(args.splits.read_text(encoding="utf-8")))
    permissions, evidence = load_permissions(args.permissions, sources)
    candidates, per_source = [], []
    for source in sources:
        rows, counts = candidate_chunks(source, cues_by_id[source["video_id"]], config,
                                         assignments[source["video_id"]], permissions.get(source["video_id"]))
        candidates.extend(rows); per_source.append(counts)
    selected = select_candidates(candidates, args.seed, args.train_per_source, args.validation_limit, args.test_limit, args.stress_limit)
    if not args.candidates_only:
        if not selected: raise ValueError("No candidate clips passed the preparation rules")
        assert_export_allowed(selected, args.allow_weak_labels)
    fingerprint = {"schema_version": 1, "sources": sorted([
        {"video_id": source["video_id"], "source_id": source["source_id"], "audio_sha256": source["sha256"],
         "vtt_sha256": source["vtt_sha256"], "split": assignments[source["video_id"]]}
        for source in sources], key=lambda row: row["video_id"])}
    input_checkpoint = output / "dataset_inputs.json"
    if input_checkpoint.exists() and json.loads(input_checkpoint.read_text(encoding="utf-8")) != fingerprint:
        raise ValueError("Existing output belongs to different source bytes or source splits; use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    atomic_text(input_checkpoint, json_text(fingerprint))
    write_jsonl(output / "all_candidates.jsonl", candidates)
    write_jsonl(output / "selected_candidates.jsonl", selected)
    atomic_text(output / "permission_provenance.json", json_text(evidence))
    exported = []
    if not args.candidates_only:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(export_clip, row, audio_paths[row["video_id"]], output, ffmpeg): row["id"] for row in selected}
            try:
                for future in as_completed(futures): exported.append(future.result())
            except BaseException:
                for future in futures: future.cancel()
                raise
        exported.sort(key=lambda row: (SPLITS.index(row["split"]), row["video_id"], row["start_ms"]))
        for split in SPLITS:
            write_jsonl(output / f"{split}.jsonl", [row for row in exported if row["split"] == split])
    by_split = {}
    for split in SPLITS:
        subset = [row for row in candidates if row["split"] == split]
        chosen = [row for row in selected if row["split"] == split]
        done = [row for row in exported if row["split"] == split]
        by_split[split] = {"source_ids": sorted({row["source_id"] for row in subset}),
                           "candidate_count": len(subset), "candidate_seconds": round(sum(row["duration_seconds"] for row in subset), 6),
                           "selected_count": len(chosen), "selected_seconds": round(sum(row["duration_seconds"] for row in chosen), 6),
                           "exported_count": len(done), "exported_seconds": round(sum(row["duration_seconds"] for row in done), 6)}
    summary = {"schema_version": 1, "mode": "candidates_only" if args.candidates_only else "experimental_weak_labels",
               "candidate_count": len(candidates), "candidate_seconds": round(sum(row["duration_seconds"] for row in candidates), 6),
               "selected_count": len(selected), "exported_count": len(exported),
               "reused_wav_count": sum(row["export_reused"] for row in exported),
               "exported_audio_bytes": sum(row["audio_bytes"] for row in exported), "sample_rate": SAMPLE_RATE,
               "seed": args.seed, "workers": args.workers, "chunk_config": asdict(config),
               "selection_limits": {"train_per_source": args.train_per_source, "validation": args.validation_limit,
                                    "test": args.test_limit, "stress": args.stress_limit},
               "by_split": by_split, "per_source": per_source, "permission_provenance": evidence,
               "audio_alignment_status": "not_checked", "documentary_evidence_verified": False,
               "warning": "Whole-cue timing heuristics do not prove acoustic alignment, transcript accuracy, or word-complete audio boundaries. No original audio or VTT was modified."}
    atomic_text(output / "summary.json", json_text(summary))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-manifest", required=True, type=Path, help="JSONL with source_id, video_id, audio_path, vtt_path and optional SHA-256 values")
    parser.add_argument("--splits", required=True, type=Path, help="JSON source-ID to train/validation/test/stress map, or grouped source-ID lists")
    parser.add_argument("--permissions", type=Path, help="JSON with sources[].stt_allowed, rights_reference and rights_evidence_status")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--candidates-only", action="store_true", help="Write audit manifests without exporting audio or authorizing training")
    parser.add_argument("--allow-weak-labels", action="store_true", help="Explicitly allow an experiment with unreviewed, unaligned automatic captions")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-source", "--max-train-per-source", type=int, default=0, help="Deterministic balanced cap per training source; 0 = all")
    parser.add_argument("--validation-limit", type=int, default=0, help="0 = all validation candidates")
    parser.add_argument("--test-limit", type=int, default=0, help="0 = all test candidates")
    parser.add_argument("--stress-limit", type=int, default=0, help="0 = all stress candidates; these are never put in train.jsonl")
    parser.add_argument("--intro-seconds", type=float, default=60)
    parser.add_argument("--outro-seconds", type=float, default=60)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        summary = prepare(args)
    except (ValueError, OSError, subprocess.SubprocessError, wave.Error) as exc:
        print(f"Preparation failed: {exc}", file=sys.stderr)
        return 2
    print(json_text({key: summary[key] for key in ("mode", "candidate_count", "candidate_seconds", "selected_count", "exported_count", "reused_wav_count", "by_split")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
