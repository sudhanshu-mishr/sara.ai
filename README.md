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
