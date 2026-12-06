# SARA Hinglish Studio: deployed models

## What the site does

The site performs speech recognition with a pretrained multilingual Whisper Base
model, then writes Devanagari words in casual Roman Hinglish with SARA's trained
IndicXlit model. Existing Latin text, URLs, email addresses, punctuation and
whitespace are preserved by the formatter. Audio is processed in the browser;
there is no inference API, audio upload endpoint, account or transcript database.
Model files are downloaded after an explicit user action.

This release contains no TTS and no device-control integration. It does not learn
from visitor recordings or silently add them to a training set.

## Speech recognition

- Model: `onnx-community/whisper-base`, derived from OpenAI Whisper Base.
- Pinned revision: `27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c`.
- Runtime: Transformers.js 3.8.1, q8 ONNX, CPU/WASM in a browser worker.
- This is a pretrained recognizer, not the earlier experimental podcast LoRA.
  The earlier LoRA had unacceptable recognition/repetition errors and is not used.
- Hinglish speech, accents, noise, names and rapid language switches can produce
  omissions, substitutions or invented words. Romanization cannot repair those
  acoustic errors; the original transcript remains available for inspection.
- Hindi is now passed explicitly by default. The former Auto option was removed
  after checking the installed library: Transformers.js 3.8.1 defaults to English
  when language is omitted; it does not detect the language. The English option
  remains available. Fixing this setting is not additional acoustic training.

### Deployment follow-up checks, 7 December 2026

The live site converted the requested text to `koi baat nahi bhai, hota rehta hai`
and `duniya aisi chalti hai`, preserving mixed Latin text and a URL. The full
audio-to-result path also executed on a 14.96-second, 16 kHz mono diagnostic clip,
but the explicit-Hindi Base q8 recognizer returned English drift. Successful
execution therefore does not establish correct speech recognition.

Two bounded alternatives were tested on that same clip with Transformers.js
3.8.1 and native ONNX Runtime CPU: Base with an fp32 encoder/q8 decoder, and Small
with q8 encoder/decoder. Both produced severe repetitions and were rejected.
There was no human-verified reference for this clip, so these observations are
neither accuracy scores nor evidence of better general Hinglish recognition.
Native CPU results are not a replacement for browser WASM verification.

The release keeps the existing weights, removes the false Auto setting, rejects
silent/DC-only input using a conservative centred-RMS check, and adds a review
note when Hindi-mode recognition returns Latin text without any Devanagari.
The notes do not rewrite the recognized words or claim calibrated confidence.

## Trained Roman output

- Base: AI4Bharat IndicXlit native-to-Roman v1.0, MIT licensed.
- Deployed checkpoint: SARA Roman style v1.
- Original checkpoint SHA-256:
  `846ce1a48bc600c55cc351c686216e0d0f5a97916ae091912dcadb9e220761e0`.
- Original fine-tuning: 184 training pairs, 100 optimizer updates, CPU, 11,295,232
  learned parameters. This is a small word-level style adaptation, not training a
  speech model from scratch or transferring ChatGPT's parameters.
- Deployment uses quantized encoder/decoder ONNX exports, beam size four, and
  requires natural EOS. The manifest records file hashes, vocabulary and license.
- The formatter applies 237 reviewed word preferences and six phrases before
  calling the neural model for remaining words. Nine of those preferences correct
  explicitly reviewed old development errors (`bahar`, `hal`, `haal`, `garm`,
  `garmi`, `shaam`, `yaad`, `keval`, `botal`). These are rule corrections, not an
  additional neural-training claim.

## Additional training experiment: rejected v2

A further run was completed using 822 word pairs: 594 new assistant-reviewed
examples plus the prior 228 examples, now classified as training/development.
It made 200 optimizer updates and 3,200 word presentations; all 822 rows were
used. All 263 learned tensors changed and received finite nonzero gradients.
The optimizer loop took 55.76 seconds using eight CPU threads.

A separate author froze 100 fresh evaluation words before model predictions,
with canonical/nukta-equivalent source and equal-target overlaps excluded from
the new training split. The predeclared gate required at least three more exact
preferred-spelling matches and no increase in character edits.

| Fresh evaluation on original Python checkpoints | Starting v1 | Candidate v2 |
| --- | ---: | ---: |
| Exact preferred spellings | 78/100 | 75/100 |
| Character edits across 810 reference characters | 32 | 35 |
| Nonempty ASCII output, natural EOS | 100/100 | 100/100 |

V2 failed the gate and is not deployed. Training accuracy rose from 620/822 to
683/822, illustrating why training-set improvement alone is insufficient.
The old tests were not presented as independent evaluation for this run.
These figures measure agreement with assistant-authored preferred spellings,
not independently verified human transcription or speech-recognition accuracy.
Roman Hindi admits legitimate spelling variants. The base model's pretraining
overlap is unknown, and related inflections can still cross the new split.

## Browser export checks and limits

Eight fixed neural probes matched the original Fairseq, stateless PyTorch,
FP32 ONNX and int8 ONNX Runtime Web/WASM outputs. All ended naturally with EOS.
The current formatter matched Python on 16 declared full-text cases, including
the nine reviewed preferences, and four preservation-contract checks passed.
The deployed int8 model was also run on all 100 frozen fresh evaluation words
with preferences bypassed. Its outputs matched the saved v1 Python model on
100/100 words: 78 preferred spellings, 32 character edits across 810 reference
characters, and natural EOS for every output. This verifies export parity on
that set; it does not establish independently measured speech accuracy.

The page limits audio to 60 seconds/25 MB and text to 2,000 characters. CPU speed,
memory, browser audio codecs and model-download access vary by device. No paid AI
API is required; ordinary hosting and model-provider usage limits still apply.

## Sources and licensing

- [AI4Bharat IndicXlit](https://github.com/AI4Bharat/IndicXlit)
- [Pinned browser Whisper model](https://huggingface.co/onnx-community/whisper-base/tree/27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c)
- [OpenAI Whisper Base](https://huggingface.co/openai/whisper-base)
- [Transformers.js](https://github.com/huggingface/transformers.js)

The IndicXlit license accompanies the public Roman model assets. The page makes
no claim to clone a speaker's voice, provide intelligence beyond transcription,
or guarantee error-free Hinglish recognition.
