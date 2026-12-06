"""SARA v0.1: register authorized media, transcribe STT drafts and report quality."""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

from pipeline import prepare

MEDIA = {'.mp3', '.wav', '.flac', '.m4a', '.mp4', '.webm', '.ogg', '.aac', '.mov', '.mkv'}


def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_rows(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     delete=False) as f:
        temp = Path(f.name)
        try:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def download(url, dest, limit=1024**3):
    """Fetch a provider-authorized direct media URL, not a video webpage."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != 'https' or Path(parsed.path).suffix.lower() not in MEDIA:
        raise ValueError('Use an HTTPS direct media file URL, not a YouTube watch URL.')
    host = (parsed.hostname or '').lower()
    if host == 'youtu.be' or host.endswith('.youtube.com') or host == 'youtube.com':
        raise ValueError('Obtain authorized source files directly from the creator.')
    with urllib.request.urlopen(url, timeout=60) as response:
        final = urllib.parse.urlparse(response.geturl())
        if final.scheme != 'https':
            raise ValueError('Download redirected away from HTTPS')
        if response.headers.get_content_type() in ('text/html', 'application/json'):
            raise ValueError('URL returned a webpage or JSON, not media')
        with dest.open('wb') as f:
            total = 0
            while chunk := response.read(1024*1024):
                total += len(chunk)
                if total > limit:
                    raise ValueError('Media exceeds download size limit')
                f.write(chunk)


def register(sources, workspace, allow_download=False):
    sources, workspace = Path(sources).resolve(), Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    media = workspace / 'media'
    media.mkdir(exist_ok=True)
    manifest = []
    seen = set()
    for row in rows(sources):
        sid = row.get('source_id', '')
        if not isinstance(sid, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', sid) or sid in seen:
            raise ValueError('Invalid or duplicate source_id')
        seen.add(sid)
        if any(type(row.get(k)) is not bool for k in ('stt_allowed','tts_allowed')):
            raise ValueError('Permission flags must be explicit JSON booleans')
        if not row['stt_allowed']:
            continue
        if not isinstance(row.get('rights_reference'), str) or not row['rights_reference'].strip():
            raise ValueError('Missing documented training permission')
        if bool(row.get('local_path')) == bool(row.get('direct_url')):
            raise ValueError('Provide exactly one local_path or direct_url')
        if row.get('local_path'):
            src = (sources.parent / row['local_path']).resolve()
            suffix = src.suffix.lower()
            if suffix not in MEDIA or not src.is_file():
                raise ValueError('Local media file is missing or unsupported')
        else:
            if not allow_download:
                raise ValueError('Direct acquisition requires --download')
            suffix = Path(urllib.parse.urlparse(row['direct_url']).path).suffix.lower()
            if suffix not in MEDIA:
                raise ValueError('Direct URL must identify a supported media file')
        dest = media / (sid + suffix)
        with tempfile.NamedTemporaryFile(dir=media, delete=False) as f:
            tmp = Path(f.name)
        try:
            if row.get('local_path'):
                shutil.copyfile(src, tmp)
            else:
                download(row['direct_url'], tmp)
            with tmp.open('rb') as f:
                sha = hashlib.file_digest(f, 'sha256').hexdigest()
            if row.get('sha256') and sha.lower() != row['sha256'].lower():
                raise ValueError('Source checksum mismatch')
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        manifest.append({**{k: row.get(k) for k in ('source_id','rights_reference','stt_allowed','tts_allowed','speaker_id','source_url')},
                         'path': dest.relative_to(workspace).as_posix(), 'original_sha256': sha})
    path = workspace / 'manifest.jsonl'
    write_rows(path, manifest)
    return path


def script_hint(text):
    """Script mixture is a review hint, not a language or code-switch detector."""
    devanagari = bool(re.search(r'[\u0900-\u097f]', text))
    latin = bool(re.search(r'[A-Za-z]', text))
    return 'mixed-script' if devanagari and latin else 'devanagari' if devanagari else 'latin' if latin else 'other'


def transcribe(draft, output, model, language=None):
    draft = Path(draft).resolve()
    output = Path(output).resolve()
    if output == draft:
        raise ValueError('Keep original draft separate from pseudo-labels')
    result = []
    for row in rows(draft):
        clip = (draft.parent / row['audio']).resolve()
        if not clip.is_file() or not clip.is_relative_to(draft.parent):
            raise ValueError('Invalid clip path: ' + str(clip))
        segments, info = model.transcribe(str(clip), language=language, task='transcribe',
                                          vad_filter=True, beam_size=3,
                                          condition_on_previous_text=False)
        parts = list(segments)
        text = ' '.join(s.text.strip() for s in parts if s.text.strip())
        flags = []
        if not text:
            flags.append('empty_transcript')
        if any(s.avg_logprob < -1.0 for s in parts):
            flags.append('low_log_probability')
        if any(s.no_speech_prob > 0.6 for s in parts):
            flags.append('possible_non_speech')
        if any(s.compression_ratio > 2.4 for s in parts):
            flags.append('possible_repetition')
        result.append({**row, 'audio': os.path.relpath(clip, output.parent),
                       'text': text, 'reviewed': False, 'label_origin': 'whisper_pseudolabel',
                       'detected_language': info.language,
                       'language_probability': info.language_probability,
                       'script_hint': script_hint(text), 'quality_flags': flags})
    write_rows(output, result)
    return result


def report(records):
    from collections import Counter
    return {'clips': len(records),
            'audio_hours': round(sum(r['end_s']-r['start_s'] for r in records)/3600, 4),
            'sources': len({r['source_id'] for r in records}),
            'nonempty_transcripts': sum(bool(r.get('text','').strip()) for r in records),
            'reviewed': sum(r.get('reviewed') is True for r in records),
            'script_hints': dict(Counter(r.get('script_hint','unknown') for r in records)),
            'flags': dict(Counter(flag for r in records for flag in r.get('quality_flags',[])))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('prepare')
    a.add_argument('sources')
    a.add_argument('workspace')
    a.add_argument('--download', action='store_true')
    t = sub.add_parser('transcribe')
    t.add_argument('draft')
    t.add_argument('output')
    t.add_argument('--model', default='small')
    t.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    t.add_argument('--language', choices=['hi','en'], default=None)
    r = sub.add_parser('report')
    r.add_argument('labels')
    args = p.parse_args()
    if args.command == 'prepare':
        manifest = register(args.sources, args.workspace, args.download)
        print('Draft clips:', prepare(manifest, Path(args.workspace)/'processed'))
    elif args.command == 'transcribe':
        from faster_whisper import WhisperModel
        model = WhisperModel(args.model, device=args.device,
                             compute_type='float16' if args.device=='cuda' else 'int8')
        print(json.dumps(report(transcribe(args.draft,args.output,model,args.language)), indent=2))
    else:
        print(json.dumps(report(list(rows(args.labels))), indent=2))


if __name__ == '__main__':
    main()
