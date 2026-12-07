# Browser Roman Hinglish runtime

This directory runs the **actual trained IndicXlit Roman word model** on the user's
CPU through ONNX Runtime Web/WASM. It requires no Python server and sends no input
text to an inference API. Model files are downloaded only after `loadModel` or
`romanize` is called. Importing `index.ts` does not download the model.

The selected neural checkpoint is **sara-indicxlit-roman-style-v1**. A separate
reviewed formatter supplies 237 explicit word preferences and six source phrases.
The formatter handles those preferences first; each remaining Devanagari word is
decoded by the neural encoder and decoder. Result metadata distinguishes the
number of preference words from neural words. A phrase containing only configured
preferences can therefore have `neuralWords: 0`; it is not presented as a neural
prediction.

## Frontend API

```ts
import {romanize, loadModel, getModelStatus} from './romanizer';

const controller = new AbortController();
const result = await romanize('नमस्ते, WhatsApp पर message कर देना।', {
  signal: controller.signal,
  onProgress: ({stage, completed, total, message}) => {
    // Update the interface with actual download or word progress.
  },
});
console.log(result.text, result.metadata);
```

`loadModel(options)` can load the model without converting text. `getModelStatus()`
returns the current `idle`, `loading`, `ready`, or `error` state. The complete
public types are in `types.ts`. Concurrent operations are rejected explicitly.
Cancelling terminates the isolated worker, stops its WASM execution, and releases
its model memory. A subsequent run reloads the worker; no partial result is used.

## Text preservation

The browser port follows `stt/romanize.py` with its optional neural word callback:

- Existing Latin text, capitalization, URLs, email addresses, other scripts,
  punctuation and whitespace are copied exactly.
- Only Devanagari words are normalized to NFC, with internal ZWJ/ZWNJ removed.
- The six configured source phrases preserve token count and every whitespace
  separator. They never cross punctuation or start/end inside an identifier.
- Devanagari digits become ASCII digits; danda and double danda become periods.
- Unknown words must produce a complete ASCII-letter token ending naturally with
  EOS. Unsupported source characters or unfinished decoding produce a clear
  error, retaining the input for review. There is no silent truncation, translation,
  grammar correction or blanket `aa → a` rewriting.

The word and phrase JSON files are explicit copies of the Python formatter's
assets. When reviewed preferences change, copy them deliberately and check their
SHA-256 hashes; the export manifest records those hashes. Do not expand preferences
from held-out evaluation failures.

## Model and browser assets

The deployed runtime expects these same-origin paths:

```text
/models/romanizer/manifest.json
/models/romanizer/vocabulary.json
/models/romanizer/encoder.int8.onnx
/models/romanizer/decoder.int8.onnx
/models/romanizer/LICENSE.IndicXlit.txt
/onnx/ort-wasm-simd-threaded.mjs
/onnx/ort-wasm-simd-threaded.wasm
```

The Vite base path is respected. The frontend's runtime-copy script supplies the
WASM files from the pinned `onnxruntime-web` package. Its version is shared with
Transformers.js to avoid two different runtime installations. Execution uses one
WASM thread and does not require cross-origin isolation. The model runs in a
separate module worker so it cannot block the interface.

The selected v1 int8 encoder, decoder and vocabulary total **14,796,544 bytes**,
excluding the manifest, licence and shared WASM runtime. Downloads are checked
against the manifest's byte counts and SHA-256 hashes. A stale cached file is
retried once with a reload request; integrity failure prevents inference.

The encoder has six layers and the decoder six layers, each using the original
256-dimensional learned projections. The original model has 11,295,232 learned
parameters. Export removes no layers and does not replace the neural network
with a word table. Decoder execution is stateless: it recomputes the full prefix
at each step and avoids Fairseq's duplicate encoder inference caches. Beam size
is four, length penalty one, minimum output length one, and the output limit is
200 decoding steps. A limit-hit word is rejected rather than returned incomplete.

## Reproducing and checking an export

Run `scripts/export_romanizer_onnx.py` in the documented legacy Fairseq training
environment, with the separate export dependencies in
`scripts/export_romanizer_requirements.txt`. This is a one-time export requirement,
not a website server requirement. Supply a trusted checkpoint and its exact hash:

```bash
python scripts/export_romanizer_onnx.py \
  --checkpoint /path/to/indicxlit_roman_style_final.pt \
  --checkpoint-sha256 CHECKPOINT_SHA256 \
  --data-dir /path/to/corpus-bin \
  --lang-list /path/to/lang_list.txt \
  --output-dir /path/to/empty/export-directory \
  --model-id sara-indicxlit-roman-style-v1 \
  --quantize

node scripts/export_romanizer_parity.mjs /path/to/export-directory
node scripts/export_romanizer_formatter_test.mjs
```

The exporter validates a hash before loading the trusted pickle checkpoint,
writes the fixed parity protocol before predictions, compares the native Fairseq
model with stateless PyTorch and FP32 ONNX, and optionally considers int8 weights.
The JavaScript check executes the pinned ONNX Runtime **Web WASM** engine with
the browser's beam search and formatter source. It is not the native ONNX Runtime
Node binding. An actual page/worker loading check remains a separate deployment
gate.

For v1, all eight fixed engineering probe words matched between Fairseq,
stateless PyTorch, FP32 ONNX, and int8 WASM. The seven original full-text fixtures
matched Python. After nine reviewed spelling additions, a separate formatting
check matched all 16 relevant fixtures; it used previously verified word outputs
and performed no new neural evaluation. The four preservation contract tests
cover boundaries, protected spans and invalid neural output.

These are **export and integration checks**, not spelling accuracy results.
Quantization changes logits and can affect words outside the small probe set.
Valid Roman spellings vary; names and unfamiliar loanwords may be wrong. This
module converts text script. It does not recognize audio, translate, synthesize
speech, or establish that an upstream transcript is correct.

## Attribution

The neural model derives from the official
[AI4Bharat IndicXlit v1.0 release](https://github.com/AI4Bharat/IndicXlit/releases/tag/v1.0).
The original checkpoint SHA-256 is
`45ffecef88d990ae12f915939b91267a3fc8f69f26331baa59f7932005976f28`.
The selected style checkpoint SHA-256 is
`846ce1a48bc600c55cc351c686216e0d0f5a97916ae091912dcadb9e220761e0`.
Retain `LICENSE.IndicXlit.txt` when distributing the model. ONNX Runtime is
provided by Microsoft under its package's MIT licence; retain dependency notices
in redistribution.
