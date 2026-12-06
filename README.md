# SARA.ai — Hinglish speech intelligence (v0)

Independent STT/TTS research project. No paid AI APIs. Python 3.10+ and FFmpeg/ffprobe on PATH; no Python packages required for this stage.

## Run
1. Copy `manifest.example.jsonl` to `manifest.jsonl`. Replace the example path with a local, lawfully acquired recording. Record actual license/consent evidence and set permission flags only when supported. Free-to-watch is not sufficient. TTS permission is separate and must cover intended synthetic voice use. The script trusts human-reviewed flags; it cannot authenticate rights evidence.
2. Run `python3 pipeline.py manifest.jsonl output`.
3. Inspect `output/draft.jsonl` and `output/audio/`. Each clip is mono 16 kHz PCM. Each row has provenance and empty transcript fields. This output is NOT training-ready.
4. Test with `python3 -m unittest discover -s tests -v`.

## Implemented in the starter
Permission-gated STT ingestion of local media, FFmpeg conversion, quiet-gap segmentation with a 15-second cap, exact normalized-audio deduplication, and draft JSONL generation. No downloading, network requests, GPU or paid APIs.

## Not implemented yet
Internet acquisition, transcription, neural VAD, diarization, transcript review UI, speaker-disjoint evaluation splits, near-duplicate detection, training, TTS preparation (keep original higher-quality audio), and deployment. The quiet-gap heuristic can cut words, retain silence or include multiple speakers. Do not treat it as neural VAD. TTS flags are recorded but do not imply a clip is TTS-ready. Tests use synthetic tones, not speech. No trained model is included.

## Next milestone
Benchmark CPU transcription on a small authorized Hinglish speech sample; add a consistent Roman-Hinglish label policy and speaker/source-disjoint held-out test data before fine-tuning Whisper. Select a TTS base and consented clean voice dataset separately. Training will target free GPU sessions with resumable checkpoints.

## V0.1 — SARA Data Engine

Python 3.11+ for the new acquisition tool. Copy sources.example.jsonl to sources.jsonl and replace placeholders with real rights evidence and creator-supplied files. Set STT permission true only after checking both acquisition and training rights; TTS permission is separate. A YouTube page may be recorded as provenance, but is not a download endpoint. Direct HTTPS media URLs are optional and require --download. No crawling or automatic permission verification.

```bash
python data_engine.py prepare sources.jsonl data/run01
pip install -r requirements-transcription.txt
python data_engine.py transcribe data/run01/processed/draft.jsonl data/run01/processed/labels.jsonl --device cpu
python data_engine.py report data/run01/processed/labels.jsonl
python -m unittest discover -s tests -v
```

Use --device cuda on a compatible GPU with the required CTranslate2 CUDA libraries, or CPU as fallback. Optional --language hi or en forces a language; default auto detection. The initial model is multilingual Whisper Small. All generated transcripts are unreviewed pseudo-labels; no Roman normalization or real code-switch classifier yet. Mixed scripts are a review hint only. VAD is used during transcription, not to create speaker-separated clips. No model training or TTS export yet. Keep original audio for TTS; do not upload private voice data or rights documents to this public repo.
