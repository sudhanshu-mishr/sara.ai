# Export a selected Whisper checkpoint for the browser

The browser uses Transformers.js 3.8.1, q8 encoder/merged decoder graphs, and
ONNX Runtime Web 1.22.0-dev.20250409-89f8206ba4 on WASM. Conversion is separate
from training and recognition evaluation. These tools never upload or deploy.

## Prepare the exporter

Use a Python 3.12 training runtime with Torch 2.8.0+cpu. The setup creates a new
environment, shares compatible existing dependencies through symlinks, disables
bytecode writes, and installs exporter packages only into the new environment.
It does not replace the training runtime's Transformers or Tokenizers versions.

```bash
python training/setup_whisper_browser_export.py \
  --training-python /path/to/training-env/bin/python \
  --tools-dir /tmp/sara-export-tools

python training/export_whisper_browser.py check \
  --tools-dir /tmp/sara-export-tools
```

The setup downloads six small official conversion-source files, pinned to
Transformers.js commit `2ec882e739e4cb461f8d440d4d7394cbf5372429` (tag 3.8.1).
It installs the separate pinned requirements and verifies `pip check`, imports,
and the upstream converter's `--help`. The receipt records upstream-file hashes,
shared dependencies, paths, and newly allocated bytes. In the prepared workspace
this added 197,771,832 bytes, excluding shared dependency symlinks.

The prepared environment for the current experiment is:

```text
/tmp/sara-serious-stt-cbeb3564258d/export-tools
```

Its runtime versions are Torch 2.8.0+cpu, Transformers 4.49.0, Tokenizers 0.21.4,
ONNX 1.17.0, ONNX Runtime 1.20.1, and ONNX Slim 0.1.48. Optimum is pinned to
`b04feaea78cda58d79b8da67dca3fd0c4ab33435`, reporting version 1.25.0.dev0.
The `check` command verifies the Optimum installation's source URL as well as
package versions and converter-source hashes.

## Convert only after choosing a checkpoint

Supply a standalone merged Whisper model containing safetensors weights and
its matching processor, tokenizer, and generation configuration. Adapter-only
directories are rejected. Keep output on a volume with room for temporary FP32
graphs and selected q8 copies; the setup dependency footprint excludes models.

```bash
python training/export_whisper_browser.py export \
  --tools-dir /tmp/sara-export-tools \
  --model-dir /path/to/selected-run/final_merged_model \
  --output-dir /tmp/selected-speech-export \
  --model-id sara-whisper-base-v2-CHECKPOINT_HASH
```

The wrapper explicitly exports `automatic-speech-recognition-with-past` and
only `--modes q8`. It preserves conversion validation, works offline against
local checkpoint files, and disables ONNX Slim by default. Optional `--slim`
enables the upstream optimization; that setting belongs in the parity record.

The upstream script joins its output parent with `model_id`, so an absolute
model ID can cause output/source directory collisions. The wrapper uses a
temporary relative symlink, rejects nested output/source paths, and rejects
nonempty output directories. It records and rechecks source-weight hashes.

Outputs are:

- `conversion.log`: complete conversion log.
- `full_export/`: FP32 and q8 export artifacts for engineering comparison.
- `browser/`: the required q8 encoder and merged decoder, small processor
  assets, and a provenance manifest. No PyTorch weights or optimizer state are
  copied into this bundle.

The manifest initially marks browser parity and recognition promotion as
unverified. Export alone does not establish that the recognizer improved.
Before publication, add the applicable model licence and attribution.

## Run the fixed validation subset in Node

The standalone runner uses the installed Transformers.js 3.8.1 package and
native ONNX Runtime CPU. It performs no browser automation and makes no model
downloads. A later real-browser WASM check remains necessary.

```bash
node web/scripts/evaluate-speech-model.mjs \
  --bundle-dir /tmp/selected-speech-export/browser \
  --model-id sara-whisper-base-v2-CHECKPOINT_HASH \
  --manifest /path/to/frozen/validation.jsonl \
  --expected-manifest-sha256 FROZEN_MANIFEST_SHA256 \
  --output-dir /tmp/selected-speech-node-validation
```

The runner requires all 32 validation rows by default, in manifest order;
`--expected-count` supports another explicitly frozen protocol. It rejects test
or blind rows and verifies audio hashes and durations. Its RIFF chunk reader
accepts mono 16 kHz PCM16, including metadata/padding chunks; it does not assume
a 44-byte WAV header. No resampling or audio enhancement is applied.

Decoding is fixed to Hindi/transcribe, 256 new tokens, one beam, no sampling,
30-second chunks, and 5-second stride. `--cpu-threads` defaults to eight and
cannot exceed eight. The production worker currently uses a different 440-token
limit; this runner deliberately follows the frozen evaluation's 256-token
budget. It observes returned generation tokens without changing the pipeline's
arguments or output, recording verified prefix, EOS, and generation-limit flags.

`--check-only` checks files and metadata without loading a model or performing
inference. It prints its receipt without creating an output directory. A normal
run creates a new directory containing `run.json` and `predictions.jsonl`, with
all model-asset hashes, audio hashes, settings, runtime versions, per-clip timing,
references, transcripts, and tokens. Model files are rehashed after inference.
Failures preserve completed predictions and mark the run failed. WER/CER should
be computed with the existing shared Python metrics; the runner does not invent
another normalization policy. Every receipt explicitly states `browser_wasm:
false`.

## Verify parity and promotion

Keep the fixed validation protocol and decoding settings unchanged. Compare
the selected merged PyTorch model with FP32 ONNX, then q8 Transformers.js, and
finally the production browser WASM worker. Inspect natural EOS termination,
repetition, output scripts, individual transcripts, and aggregate WER/CER.
Exercise the decoder's initial and cached branches; unexpected mandatory inputs
such as `cache_position` are incompatible with this browser pipeline.

Quantization can change token choices, so report its measured effect rather
than claiming that converting weights guarantees unchanged accuracy. Preserve
the blind test for the final predetermined evaluation.

## Binary publication through available connectors

The observed GitHub connector can create a base64 blob, then a tree, commit,
and branch update with an expected-head lease. It has no local-path or file-URI
binary upload argument. Vercel's file-upload connector likewise accepts inline
base64 plus SHA1 and byte length. No external upload was performed during setup.

A read-only transport probe found that executor stdout truncates at roughly
1 MiB even with a large token budget. Reading 512 KiB of raw bytes produced the
expected 699,053 characters including the final newline; 1 MiB of raw bytes
was truncated. When assembling a larger base64 value programmatically, use raw
chunks divisible by three, such as 384 KiB, or read chunks from an already
base64-encoded file. Concatenating separately padded 512 KiB encodings is wrong.
Do not print binary payloads into chat; verify lengths and hashes internally.

The maximum connector request payload was not tested. Either use modest Git
blob chunks and reconstruct at build time, or use ONNX external-data shards
and verify browser parity again. Transformers.js 3.8.1 supports external-data
chunk counts. This is a transport option, not a reason to assume an ordinary
unauthenticated Git push can publish model weights.

## References

- [Official 3.8.1 converter](https://github.com/huggingface/transformers.js/blob/2ec882e739e4cb461f8d440d4d7394cbf5372429/scripts/convert.py)
- [Official 3.8.1 dependency pins](https://github.com/huggingface/transformers.js/blob/2ec882e739e4cb461f8d440d4d7394cbf5372429/scripts/requirements.txt)
- [Custom models in Transformers.js 3.8.1](https://huggingface.co/docs/transformers.js/v3.8.1/en/custom_usage)
