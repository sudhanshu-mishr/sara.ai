#!/usr/bin/env python3
"""Local, permission-gated media ingestion and STT draft segmentation."""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path


def run(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True)


def read_manifest(path):
    path = Path(path)
    seen = set()
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        for field in ('source_id', 'path', 'rights_reference', 'stt_allowed', 'tts_allowed'):
            if field not in item:
                raise ValueError(f'Line {number}: missing {field}')
        sid = item['source_id']
        if not isinstance(sid, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', sid) or sid in seen:
            raise ValueError(f'Line {number}: invalid or duplicate source_id')
        if not isinstance(item['rights_reference'], str) or not item['rights_reference'].strip():
            raise ValueError(f'Line {number}: missing rights evidence reference')
        if type(item['stt_allowed']) is not bool or type(item['tts_allowed']) is not bool:
            raise ValueError(f'Line {number}: permissions must be JSON booleans')
        seen.add(sid)
        item['path'] = (path.parent / item['path']).resolve()
        yield item


def duration(path):
    return float(run('ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', str(path)).stdout.strip())


def segments(path, maximum=15.0):
    """Use quiet gaps as candidate boundaries, with a hard maximum duration."""
    total = duration(path)
    report = run('ffmpeg', '-hide_banner', '-i', str(path), '-af', 'silencedetect=noise=-35dB:d=0.4', '-f', 'null', '-').stderr
    quiet = []
    start = None
    for line in report.splitlines():
        m = re.search(r'silence_start: ([\d.]+)', line)
        if m:
            start = float(m.group(1))
        m = re.search(r'silence_end: ([\d.]+)', line)
        if m and start is not None:
            quiet.append((start, min(total, float(m.group(1)))))
            start = None
    if start is not None:
        quiet.append((start, total))
    boundaries = [0.0] + [(a+b)/2 for a,b in quiet if 0 < a < b < total] + [total]
    for a,b in zip(boundaries, boundaries[1:]):
        while b-a > maximum:
            yield a, a+maximum
            a += maximum
        if b-a >= 0.5:
            yield a,b


def prepare(manifest, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    seen_hashes = set()
    for source in read_manifest(manifest):
        if not source['stt_allowed']:
            continue
        raw = source['path']
        if not raw.is_file():
            raise FileNotFoundError(raw)
        with tempfile.TemporaryDirectory() as tmp:
            normalized = Path(tmp) / 'normalized.wav'
            run('ffmpeg', '-v', 'error', '-y', '-i', str(raw), '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(normalized))
            h = hashlib.sha256(normalized.read_bytes()).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            folder = output / 'audio' / source['source_id']
            folder.mkdir(parents=True, exist_ok=True)
            for i,(start,end) in enumerate(segments(normalized)):
                clip = folder / f'{i:05}.wav'
                run('ffmpeg', '-v', 'error', '-y', '-ss', str(start), '-i', str(normalized), '-t', str(end-start), '-c:a', 'pcm_s16le', str(clip))
                records.append({'audio': clip.relative_to(output).as_posix(), 'source_id': source['source_id'], 'source_url': source.get('source_url'), 'original_sha256': source.get('original_sha256'), 'source_sha256': h, 'start_s': round(start,3), 'end_s': round(end,3), 'speaker_id': source.get('speaker_id'), 'text': '', 'reviewed': False, 'rights_reference': source['rights_reference'], 'tts_allowed': source['tts_allowed']})
    with (output / 'draft.jsonl').open('w', encoding='utf-8') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')
    return len(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest')
    p.add_argument('output')
    args = p.parse_args()
    count = prepare(args.manifest, args.output)
    print(f'Prepared {count} draft clips. Transcription and review are still required.')

if __name__ == '__main__':
    main()
