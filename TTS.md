# SARA Hindi text-to-speech baseline

This adds local CPU speech synthesis with the existing **Kokoro-82M `hf_alpha`
Hindi voice**. The model and voice are unchanged pretrained assets. SARA has not
fine-tuned this TTS model on the podcast recordings, created a new voice, or
connected the speech output to device control.

The [official model card](https://huggingface.co/hexgrad/Kokoro-82M) declares
Apache-2.0 weights. The [official voice list](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md#hindi)
identifies `hf_alpha` as a Hindi voice using the Hindi (`h` / eSpeak `hi`)
frontend. The upstream project also notes limited non-English training and
frontend quality, so the generated samples need listening review.

## What is included

| File | Purpose |
|---|---|
| `tts/download_model.py` | Download only the pinned model, one voice, configuration, and upstream documentation; verify SHA-256 checksums. |
| `tts/model_manifest.json` | Immutable official revision, asset sizes, checksums, voice selection, and licence provenance. |
| `tts/assets.py` | Shared asset verification before download completion or synthesis. |
| `tts/synthesize.py` | Offline CPU inference, unchanged text input, PCM16 WAV output, and a measured JSON report. |
| `tts/licenses/APACHE_2_0.txt` | Apache 2.0 licence text copied into downloaded model bundles. |
| `requirements-tts.txt` | Pinned application dependencies, excluding the platform-specific PyTorch build. |

The weights are approximately 327.2 MB and the selected voice tensor is 0.52 MB
(decimal units). They stay outside this source repository. A downloaded bundle
includes the original model card and voice list, the licence text, and a
`model_provenance.json` record. No hosted or paid speech service is used.

## Install a separate CPU runtime

Use Python **3.11 or 3.12**. Kokoro 0.9.4 does not support Python 3.13. Keep this
environment separate from the STT training environment:

```bash
python3 -m venv .venv-tts
.venv-tts/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv-tts/bin/python -m pip install -r requirements-tts.txt
```

The Hindi frontend uses the `espeakng-loader` and `phonemizer-fork` dependencies
installed through Misaki. On the verified Linux runtime they supply the needed
eSpeak library without a separate system `espeak-ng` executable. Other platforms
must have compatible wheels or install the upstream eSpeak runtime. The runtime
dependencies retain their own licences; the Apache model licence does not
relicense those dependencies.

## Get the exact model and voice

```bash
.venv-tts/bin/python tts/download_model.py \
  --output-dir /path/to/private/sara_tts/model
```

The fixed source is:

| Setting | Value |
|---|---|
| Model repository | `hexgrad/Kokoro-82M` |
| Immutable revision | `f3ff3571791e39611d31c381e3a41a3af07b4987` |
| Model file | `kokoro-v1_0.pth` |
| Voice file | `voices/hf_alpha.pt` |
| Model SHA-256 | `496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4` |
| Voice SHA-256 | `06906fe05746d13a79c5c01e21fd7233b05027221a933c9ada650f5aafc8f044` |
| Output | 24 kHz, mono, 16-bit PCM WAV |

The downloader refuses to overwrite a different asset. It reuses matching local
files, downloads missing files from the author's pinned Hugging Face revision,
then checks every file. It does not download all voices or execute model-repository
code. PyTorch model and voice loading use `weights_only=True`.

Verify a copied bundle without network access:

```bash
.venv-tts/bin/python tts/download_model.py \
  --output-dir /path/to/private/sara_tts/model --verify-only
```

Keep the whole model directory together, including `README.md`, `VOICES.md`,
`LICENSE`, and `model_provenance.json`. Retain the attribution and licence material
when redistributing the official assets.

## Generate a Hindi / phonetic Hinglish sample

```bash
.venv-tts/bin/python tts/synthesize.py \
  --model-dir /path/to/private/sara_tts/model \
  --text 'नमस्ते! मैं सारा हूँ। आपका इंटरनेट कनेक्शन ठीक है। अब लाइट ऑन कर दीजिए।' \
  --output /path/to/private/sara_tts/samples/hinglish_devanagari.wav \
  --threads 2
```

This uses English-origin words such as “internet,” “connection,” “light,” and
“on” written phonetically in Devanagari. The command does not translate or
transliterate the supplied text. Input files are also supported:

```bash
.venv-tts/bin/python tts/synthesize.py \
  --model-dir /path/to/private/sara_tts/model \
  --text-file /path/to/your_utf8_text.txt \
  --output /path/to/private/sara_tts/samples/message.wav
```

Each nonempty input line is an explicit segment. Long phoneme sequences are
rejected with a request for line breaks. The wrapper calls the Hindi frontend
directly and checks the full sequence before synthesis, avoiding upstream
long-text truncation. Unsupported phonemes cause an error rather than silently
disappearing from the spoken message.

The command defaults to two CPU inference threads and permits one or two. It
rejects empty text, more than 2,000 characters, invalid speed values, and output
longer than the requested duration limit. Default maximum output is 60 seconds;
`--max-seconds` permits up to 120. A failed duration check does not save a partial
WAV. Existing output files are preserved; choose a new filename for another run.

`--speed 1.0` uses the normal speed. Larger values are faster and smaller values
are slower; the supported command range is 0.5–2.0. A documented gain reduction
is applied only if needed to prevent output overload. No text replacements are
applied by the wrapper.

## Literal mixed-script input

An equivalent comparison input is:

```text
नमस्ते! मैं SARA हूँ। आपका internet connection ठीक है। अब light on कर दीजिए।
```

Supply it directly with `--text` or `--text-file`. The same Hindi frontend is
used for both scripts. The JSON report records the exact input, input checksum,
generated phonemes, and whether Latin and Devanagari characters were present.
It does not silently replace the English words with the Devanagari example.

Generating a WAV from mixed text establishes that this input passed the model
frontend. It does **not** establish accurate English pronunciation, fluent
language switching, or broad Hinglish performance. A listener should compare
the two sample files before choosing a writing convention. Romanized Hindi is
another input convention and is not automatically converted by this baseline.

## Read the actual synthesis report

For `message.wav`, the default report is `message.wav.json`. It includes:

- The exact model revision, voice checksum, licence, and package versions.
- Whether any podcast training was used (`false`) and whether SARA fine-tuned
  the voice (`false`).
- Input text, phoneme segments, CPU thread count, seed, and speed.
- Audio duration, sample count, SHA-256, peak, RMS, nonzero fraction, and finite
  waveform checks after reopening the saved WAV.
- Asset-verification time, model/frontend load time, synthesis time, and
  synthesis real-time factor.

Real-time factor is synthesis seconds divided by output-audio seconds. A value
below one means this measured synthesis pass was faster than playback. It does
not include model loading or dependency installation and is not a guarantee for
another CPU. The full command elapsed time is also recorded. The first process
must import dependencies and load the model; a persistent application could
reuse one loaded model when that integration is implemented.

The report explicitly leaves `mixed_language_pronunciation_validated` false.
Nonzero, finite audio is a technical synthesis check, not a listening-quality
score. User-generated text and reports can contain private information; keep
them with the private model/output bundle.

## Model selection and primary references

Kokoro was selected because the author's model card explicitly licenses its
weights under Apache 2.0 and documents Hindi voices. In contrast, the inspected
Piper Hindi cards primarily describe dataset licences; the
[Piper project's licensing guidance](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/LICENSING.md)
states that the project grants no voice-model rights of its own. This baseline
does not infer a permissive model licence from a repository-wide label.

- [Pinned Kokoro model card](https://huggingface.co/hexgrad/Kokoro-82M/blob/f3ff3571791e39611d31c381e3a41a3af07b4987/README.md)
- [Pinned voice documentation](https://huggingface.co/hexgrad/Kokoro-82M/blob/f3ff3571791e39611d31c381e3a41a3af07b4987/VOICES.md)
- [Official inference library](https://github.com/hexgrad/kokoro)
- [Apache 2.0 licence text](https://www.apache.org/licenses/LICENSE-2.0.txt)

This TTS component is independent of STT model training. A future combined
assistant would still need an application to pass recognized text to a language
model, choose a response, synthesize it, and manage permitted device actions.
