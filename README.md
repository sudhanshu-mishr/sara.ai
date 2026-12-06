# SARA.ai — Hinglish speech intelligence

## Live Hinglish Studio

The `web/` app is a complete browser speech/text testing studio for Vercel.
Record or upload a short clip, or enter Hindi/mixed-script text, and inspect the
Roman Hinglish result alongside the original transcript. It uses pretrained
Whisper Base for speech and the trained SARA Roman v1 model for transliteration;
all inference runs locally in browser workers. No AI API key or GPU is needed.

See [web/README.md](web/README.md) for deployment and
[web/MODEL_CARD.md](web/MODEL_CARD.md) for the actual model lineage, limitations
and the additional training experiment that did not pass its quality gate.


Independent STT/TTS research project. No paid AI APIs. The original ingestion scripts use Python and FFmpeg/ffprobe. The STT training workflow additionally uses PyTorch, Transformers and PEFT.

**Current milestone: Hinglish speech-to-text with Roman Hinglish output.**
Hindi words should appear in English letters, for example
`koi baat nahi bhai, hota rehta hai`. TTS work is deferred until the recognizer
has been evaluated on checked audio and transcripts.

## Speech-to-text training

See [TRAINING.md](TRAINING.md) for VTT-based data preparation, source-separated evaluation, CPU or CUDA Whisper LoRA training, exact checkpoint resume, and local transcription. The GPU notebook is [notebooks/hinglish_stt_gpu.ipynb](notebooks/hinglish_stt_gpu.ipynb).

The training code preserves the source label script. The inference commands now
default to a separate offline Roman Hinglish formatter, documented in
[ROMAN_HINGLISH.md](ROMAN_HINGLISH.md). They preserve the exact recognizer result
as `raw_text`; `--output-script native` returns that original script. Formatting
does not correct recognition errors or change the model weights.

The default formatter includes 237 word preferences and six context-specific
source phrases. A separate, small CPU neural transliteration experiment is
documented in [ROMANIZER_TRAINING.md](ROMANIZER_TRAINING.md), using 184 reviewed
word pairs for adaptation and 44 held-out word pairs. Its labels express a chosen
Roman spelling style; they are not checked speech transcripts. The experiment
uses an isolated environment and does not change the default STT model or its
dependency versions.

Unreviewed automatic captions require an explicit weak-label experiment flag;
reported WER/CER against those captions measure caption agreement rather than
verified recognition accuracy. Recording-level splits do not imply
speaker-disjoint evaluation when a host appears across episodes.

See [TRAINING_REVIEW.md](TRAINING_REVIEW.md) to build an offline page for listening
to four validation clips and correcting their captions. The page preserves the
original records, requires an explicit review checkbox, and exports a separate
JSONL file. Correcting these diagnostic examples does not create a new independent
test set or change any previous evaluation results.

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
Neural VAD for clip creation, diarization, a general dataset review application,
speaker-disjoint evaluation splits, acoustic near-duplicate detection, TTS
fine-tuning and deployment remain separate work. The included review page is a
small offline tool for four diagnostic validation clips. The original quiet-gap
heuristic can cut words, retain silence or include multiple speakers. The VTT
preparer adds whole-cue boundaries and conservative exclusions, but does not
establish acoustic alignment. TTS flags do not imply a clip is TTS-ready. Test
fixtures include synthetic tones; real training results and private model
exports belong in their run artifacts, not in this repository.

## Next quality milestone
Correct a held-out speech evaluation set, review acoustic alignment and speakers,
and use a consistent Roman Hinglish writing convention. Preserve spoken Hindi
words in Latin letters and retain existing English words and names. Keep the
original transcript beside the formatted version, and do not translate or
invent missing speech. Direct training on Roman Hinglish needs separately
reviewed labels; the formatter does not establish their correctness.
Keep a new user recording with its checked transcript separate from training
while using it to evaluate recognition. STT training supports resumable
checkpoints on CPU and compatible CUDA devices; free cloud GPU availability is
not guaranteed. TTS remains a later milestone.

## V0.1 — SARA Data Engine

Python 3.11+ for the new acquisition tool. Copy sources.example.jsonl to sources.jsonl and replace placeholders with real rights evidence and creator-supplied files. Set STT permission true only after checking both acquisition and training rights; TTS permission is separate. A YouTube page may be recorded as provenance, but is not a download endpoint. Direct HTTPS media URLs are optional and require --download. No crawling or automatic permission verification.

```bash
python data_engine.py prepare sources.jsonl data/run01
pip install -r requirements-transcription.txt
python data_engine.py transcribe data/run01/processed/draft.jsonl data/run01/processed/labels.jsonl --device cpu
python data_engine.py report data/run01/processed/labels.jsonl
python -m unittest discover -s tests -v
```

Use --device cuda on a compatible GPU with the required CTranslate2 CUDA libraries, or CPU as fallback. Optional --language hi or en forces a language; default auto detection. This original data-engine transcription path defaults to multilingual Whisper Small and retains unreviewed pseudo-labels in the recognizer's script. Roman output formatting is implemented separately for the inference commands described above. There is no validated code-switch classifier; mixed scripts are a review hint only. VAD is used during transcription, not to create speaker-separated clips. Model training is implemented separately under training/; TTS export is not implemented. Keep original audio for TTS; do not upload private voice data or rights documents to this public repo.
