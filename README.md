# SARA.ai — Hinglish speech intelligence

Independent STT/TTS research project. No paid AI APIs. The original ingestion scripts use Python and FFmpeg/ffprobe. The STT training workflow additionally uses PyTorch, Transformers and PEFT.

## Speech-to-text training

See [TRAINING.md](TRAINING.md) for VTT-based data preparation, source-separated evaluation, CPU or CUDA Whisper LoRA training, exact checkpoint resume, and local transcription. The GPU notebook is [notebooks/hinglish_stt_gpu.ipynb](notebooks/hinglish_stt_gpu.ipynb).

The training code preserves the source label script. Hindi-script captions do not automatically produce Roman Hinglish output. Unreviewed automatic captions require an explicit weak-label experiment flag; reported WER/CER against those captions measure caption agreement rather than verified recognition accuracy. Recording-level splits do not imply speaker-disjoint evaluation when a host appears across episodes.

Training authorization must be supplied explicitly with its basis. A user declaration and verified documentary evidence are distinct statuses. The scripts do not authenticate rights documents or infer TTS voice permission from STT permission. Keep audio, captions, permission documents and trained weights outside this public repository.

### Separate pretrained CPU reference

[STT_BASELINE.md](STT_BASELINE.md) documents a pinned Whisper-small/CTranslate2 CPU transcription path. It uses existing pretrained weights and is separate from the custom LoRA training. The bounded fixed-Hindi diagnostic also found substantial recognition errors and repetition. Treat it as a reproducible reference implementation while building a reviewed evaluation set; successful inference execution alone does not establish usable Hinglish recognition.

## Hindi speech output

See [TTS.md](TTS.md) for the local CPU text-to-speech baseline using Kokoro-82M and its existing `hf_alpha` Hindi voice. The model and voice are pinned to an immutable revision and verified by checksums. Model weights carry the publisher's Apache-2.0 declaration. The synthesis command uses local assets and preserves the supplied text; Hindi-script and literal mixed-script inputs have separate example recordings in the private delivery.

This TTS baseline uses pretrained weights. It has not been fine-tuned on the podcast recordings. Hindi pronunciation and English words within Hindi sentences still need listening review for the intended application.

## Original ingestion workflow

1. Copy `manifest.example.jsonl` to `manifest.jsonl`. Replace the example path with a local, lawfully acquired recording. Record actual license/consent evidence and set permission flags only when supported. Free-to-watch is not sufficient. TTS permission is separate and must cover intended synthetic voice use. The script trusts human-reviewed flags; it cannot authenticate rights evidence.
2. Run `python3 pipeline.py manifest.jsonl output`.
3. Inspect `output/draft.jsonl` and `output/audio/`. Each clip is mono 16 kHz PCM. Each row has provenance and empty transcript fields. This output is NOT training-ready.
4. Test with `python3 -m unittest discover -s tests -v`.

## Implemented in the starter
Permission-gated STT ingestion of local media, FFmpeg conversion, quiet-gap segmentation with a 15-second cap, exact normalized-audio deduplication, and draft JSONL generation. No downloading, network requests, GPU or paid APIs.

## Remaining limitations
Neural VAD for clip creation, diarization, transcript review UI, speaker-disjoint evaluation splits, acoustic near-duplicate detection, TTS fine-tuning and deployment remain separate work. The original quiet-gap heuristic can cut words, retain silence or include multiple speakers. The VTT preparer adds whole-cue boundaries and conservative exclusions, but does not establish acoustic alignment. TTS flags do not imply a clip is TTS-ready. Test fixtures include synthetic tones; real training results and private model exports belong in their run artifacts, not in this repository.

## Next quality milestone
Correct a held-out speech evaluation set, review acoustic alignment and speakers, and establish a consistent Roman-Hinglish label policy if that output is desired. Review the existing Hindi TTS voice on the intended phrases; a custom voice needs a separate clean, authorized dataset. STT training supports resumable checkpoints on CPU and compatible CUDA devices; free cloud GPU availability is not guaranteed.

## V0.1 — SARA Data Engine

Python 3.11+ for the new acquisition tool. Copy sources.example.jsonl to sources.jsonl and replace placeholders with real rights evidence and creator-supplied files. Set STT permission true only after checking both acquisition and training rights; TTS permission is separate. A YouTube page may be recorded as provenance, but is not a download endpoint. Direct HTTPS media URLs are optional and require --download. No crawling or automatic permission verification.

```bash
python data_engine.py prepare sources.jsonl data/run01
pip install -r requirements-transcription.txt
python data_engine.py transcribe data/run01/processed/draft.jsonl data/run01/processed/labels.jsonl --device cpu
python data_engine.py report data/run01/processed/labels.jsonl
python -m unittest discover -s tests -v
```

Use --device cuda on a compatible GPU with the required CTranslate2 CUDA libraries, or CPU as fallback. Optional --language hi or en forces a language; default auto detection. The transcription engine defaults to multilingual Whisper Small. All generated transcripts are unreviewed pseudo-labels; no Roman normalization or real code-switch classifier yet. Mixed scripts are a review hint only. VAD is used during transcription, not to create speaker-separated clips. Model training is implemented separately under training/; TTS export is not implemented. Keep original audio for TTS; do not upload private voice data or rights documents to this public repo.
