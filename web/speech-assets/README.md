# Optional speech model assembly

The development `predev` and production `prebuild` hooks run
`scripts/assemble-speech-model.mjs`. When
`speech-assets/manifest.json` is absent, this step changes no files. This directory
currently contains documentation only; adding it does not change the selected
speech model or the browser UI.

After a model passes its release checks, commit its binary chunks and one
manifest together. Chunks can be uploaded as individual Git blobs of at most
**2 MiB (2,097,152 bytes)**. Use `.part-00000` names rather than `.bin`, which the
repository's existing ignore rules exclude. The last chunk of each file may be
smaller. Small config, tokenizer, and license files normally need one chunk each.

## Manifest format

The JSON filename is exactly `web/speech-assets/manifest.json`. The schema is
`sara.speech_assets.v1`; `model_id` is a unique, immutable lowercase version slug.
Include a checkpoint or bundle digest in the slug when creating a new release.
Changing file bytes requires a new model ID.

```json
{
  "schema": "sara.speech_assets.v1",
  "model_id": "sara-whisper-base-mucs-20261207-abcdef123456",
  "files": [
    {
      "path": "onnx/encoder_model_quantized.onnx",
      "bytes": 3145728,
      "sha256": "<64 lowercase hexadecimal characters for the complete file>",
      "chunks": [
        {
          "path": "sara-whisper-base-mucs-20261207-abcdef123456/encoder.part-00000",
          "bytes": 2097152,
          "sha256": "<64 lowercase hexadecimal characters for this chunk>"
        },
        {
          "path": "sara-whisper-base-mucs-20261207-abcdef123456/encoder.part-00001",
          "bytes": 1048576,
          "sha256": "<64 lowercase hexadecimal characters for this chunk>"
        }
      ]
    }
  ]
}
```

The digest strings above are placeholders, not a usable release manifest. Every
file needs its actual length and SHA256, including JSON/config/license files.
Chunk entries are concatenated in their listed order. Chunk paths are relative
to `web/speech-assets/`; file paths are relative to the assembled model directory.
Lengths must be positive integers, each chunk must fit in 2 MiB, and chunk
lengths must sum to the complete file length. Paths use `/`, simple ASCII filename
characters, and no `.` or `..` segments, absolute paths, or symlinks.

The assembler verifies every chunk's length and SHA256, then rereads each complete
assembled file and verifies its length and SHA256. Missing chunks, changed bytes,
invalid paths, or inconsistent declarations fail the build with a specific error.
Only a fully verified directory is published to:

```text
web/public/models/speech/<model_id>/<declared-file-path>
```

Those generated copies are ignored by Git and included in Vite's static build.
An existing output with the same model ID must have exactly the same file set
and bytes. Repeat builds verify the source chunks and existing files without
making another complete temporary copy. A different release cannot silently
replace the same model ID. Assembly of a new model uses a
temporary directory outside `public/`, so interrupted or failed assembly does not
publish partial files. No model files are fetched from the network by this script.

To validate or assemble assets without starting the development server:

```bash
cd web
node scripts/assemble-speech-model.mjs
```

The manifest only makes files available to the build. Selecting a local speech
model in the app remains a separate release decision and code change.
