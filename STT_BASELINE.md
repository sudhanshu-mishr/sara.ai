# Pretrained Hindi STT on CPU

This is a practical inference path using **the existing Whisper-small model**,
through the official SYSTRAN CTranslate2 conversion. It is separate from SARA's
experimental Whisper-tiny LoRA training. It loads unchanged pretrained weights;
it does not load that adapter or claim that podcast fine-tuning succeeded.

The current bounded diagnostic did **not** validate usable Hinglish recognition:
the pretrained outputs also included severe repetition. This is a runnable CPU
reference implementation, not a quality-approved SARA speech model. The goal
of a new reliable Hinglish STT model has not yet been achieved by the custom
training experiment or this bounded pretrained check.

The [official converted-model card](https://huggingface.co/Systran/faster-whisper-small)
identifies the source as `openai/whisper-small`, marks the release MIT, and
describes the conversion to CTranslate2. The [official faster-whisper project](https://github.com/SYSTRAN/faster-whisper)
documents CPU int8 inference. This wrapper fixes that inference configuration
and verifies the downloaded assets before loading them.

## Runtime

Use Python 3.11 or 3.12 and FFmpeg on `PATH`. Install into a separate environment:

```bash
python3 -m venv .venv-stt-baseline
.venv-stt-baseline/bin/python -m pip install -r requirements-stt-baseline.txt
```

This runtime does not require a GPU, PyTorch, a paid API, or changes to the
training environment. `requirements-stt-baseline.txt` pins the versions used by
the CPU baseline. The wrapper uses FFmpeg for a bounded audio decode even though
faster-whisper itself also includes a PyAV decoder.

## Download the pinned official model

```bash
.venv-stt-baseline/bin/python stt/download_model.py \
  --output-dir /path/to/private/pretrained_whisper_small/model
```

The model and supporting files occupy approximately **486.2 MB**. Keep them
outside the public source repository. Only the needed model files, tokenizer,
vocabulary, configuration, and original model card are downloaded.

| Setting | Value |
|---|---|
| Official repository | `Systran/faster-whisper-small` |
| Immutable revision | `536b0662742c02347bc0e980a01041f333bce120` |
| Model file | `model.bin` |
| Model SHA-256 | `3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671` |
| Upstream stored weights | Float16 CTranslate2 conversion |
| CPU computation requested | `int8` (the verified runtime reports `int8_float32`) |
| Model licence declared upstream | MIT |

`stt/model_manifest.json` records checksums for every required file. The bundle
also keeps the original Whisper MIT licence and copyright notice, upstream
model card, and `model_provenance.json`. Changed existing assets are not silently
overwritten.

Verify a copied model bundle without downloading anything:

```bash
.venv-stt-baseline/bin/python stt/download_model.py \
  --output-dir /path/to/private/pretrained_whisper_small/model --verify-only
```

## Transcribe a short recording

```bash
.venv-stt-baseline/bin/python stt/transcribe.py \
  --model-dir /path/to/private/pretrained_whisper_small/model \
  --audio /path/to/recording.wav \
  --output /path/to/transcription.json \
  --threads 2
```

For plain text, add `--format text`. Supported FFmpeg audio formats are decoded
to mono 16 kHz. Clips longer than **30 seconds** are rejected; the command does
not silently use only the beginning. This bounded command is intended for
utterance-sized recordings, not whole podcasts or live streaming.

After the initial model download, inference uses only verified local files and
enables offline Hugging Face mode. It uses one model worker and one or two CPU
threads. Existing output files are preserved; select a new filename to rerun.

## Fixed decoding configuration

The wrapper uses the same settings for each clip:

- Hindi (`hi`) transcription, preserving the spoken language rather than
  requesting English translation.
- Beam size five and temperature zero, with one deterministic temperature
  setting rather than a temperature-search schedule.
- Previous-text conditioning enabled within an input; no prompt text from
  another clip is supplied.
- No VAD filtering or word-timestamp pass. The standard context-aware generation
  budget accommodates Whisper's 448-token decoder context, including its prompt.

The output records these settings, segment text/times, raw segment diagnostics,
audio and model hashes, runtime package versions, decoding time, and inference
time. The segment scores are model diagnostics, not verified confidence that
the recognized words are correct.

The CLI now defaults to `--output-script roman_hinglish`. It converts recognized
Hindi words to English letters while preserving existing Latin-script words.
The separate formatter is described in [ROMAN_HINGLISH.md](ROMAN_HINGLISH.md).
JSON retains `raw_text` and the original segment text, alongside formatted text;
`--output-script native` returns the original script. The Python
`transcribe_audio` function keeps its raw-output default for diagnostic callers.

This is an output-format change. The model, decoder settings, earlier predictions
and earlier evaluation scores are unchanged. Formatting does not fix incorrect
words, omissions, repetition, or a model's unwanted translation into English.

## How the bounded baseline was evaluated

The initial check uses **four fixed validation clips**, chosen in file order
from the existing experiment's selected validation rows before inference. It
does not evaluate the test set, train any weights, or tune decoding settings
against the results. A separate synthetic speech round-trip check uses the
licensed Hindi TTS sample; it is not combined with the podcast metric.

The private baseline report retains raw predictions, the original caption
references, selected IDs, checksums, and measured timing. Word and character
error rates use the same normalization as the training experiment: Unicode NFC,
case folding, punctuation replaced with spaces, and collapsed whitespace.

These references are automatic captions. Agreement with them is not a verified
accuracy score. Four clips from one validation source are too small to establish
general Hinglish performance, and script differences can add apparent errors.
Read the raw comparison and listen to the corresponding audio before judging
recognition quality.

Real-time factor is inference seconds divided by audio seconds. Model loading,
package imports, and initial download are separate costs. A measured result on
this CPU is not a speed guarantee on another device. A future application can
reuse the loaded model across utterances; the single-file CLI loads it once per
process.

## Component boundaries

This pretrained baseline and the custom LoRA experiment are separate choices.
Completing optimization in the custom experiment does not establish usable
recognition. Prefer the model that passes a suitable reviewed evaluation for
the intended speech and environment.

The baseline performs speech-to-text only. The existing Hindi voice is described
in [TTS.md](TTS.md). Neither component adds a language-model agent, desktop
integration, wearable integration, or authority to control devices.
