# Review four STT captions offline

`training/build_review_kit.py` generates a self-contained HTML page for four
existing validation clips. The user can listen, correct the automatic captions,
explicitly confirm each transcript, and download review records as JSONL.
**No model predictions are included or shown.**
The editor defaults to **Roman Hinglish in English letters**. Its initial text
is a spelling conversion of the supplied caption, not a new recognition result
or a human correction. The original caption remains visible and read-only.

## Generate the page

The input is a JSONL file containing exactly four original prepared validation
rows, including their text, source IDs/timestamps, audio hashes, and permission
provenance. Do not use an inference-prediction file. Use Python 3.11 or later.
For the default Roman drafts, install `requirements-romanization.txt`; the
generator runs no speech-recognition model and downloads no model weights.

```bash
python -m pip install -r requirements-romanization.txt
python training/build_review_kit.py \
  --manifest /path/to/selected_validation4.jsonl \
  --audio-root /path/to/prepared_dataset \
  --output-dir /path/to/private/caption_review
```

Choose `--output-script native` to prefill the original caption script instead.
That mode needs only Python's standard library. If Romanization dependencies
are missing, the command explains how to install them or select native mode;
it does not silently return a different output script. Both modes work offline
after their dependencies are installed. See [ROMAN_HINGLISH.md](ROMAN_HINGLISH.md)
for the spelling convention and its limitations.

If `--audio-root` is omitted, recorded `audio_absolute` paths are used when
present; otherwise `audio_path` resolves beside the manifest. The generator
checks audio hashes, format, and duration, then embeds the original PCM16 WAV
bytes. It does not change audio or infer acoustic alignment. Use a new or empty
output directory; an existing review kit is preserved.

The output contains `index.html`, a small provenance manifest, and opening
instructions. No separate audio files, server, installation, or internet access
are needed to use the page. Keep the generated kit private because it contains
recording excerpts and source metadata. The generator remains in GitHub and is
not copied into the kit.
For Roman drafts, the manifest also records SHA-256 hashes of the formatter and
spelling lexicon used to create the initial editor text.

## Listen, edit, and save

Open `index.html` in a modern browser. Each clip shows a player, source video ID,
source timestamps, its original automatic caption, and an editable transcript
prefilled in the selected writing convention.
All “I listened and checked this transcript” checkboxes start **unchecked**.

Listen before confirming. Keep only words present in the clip; identify unclear
material explicitly instead of guessing. Editing after confirmation clears the
checkbox and its timestamp. A reviewed transcript must be nonempty.

Use **Download review JSONL** to save all four records, including drafts. To
resume later, reopen the same HTML and use **Restore saved JSONL**. The importer
requires the same kit and checks source metadata before restoring the text and
explicit checkbox states. A failed import leaves current edits intact.
The script choice and the actual prefilled drafts are part of the kit ID, so
native and Roman review exports cannot be silently mixed. An old kit's saved
JSONL should be reopened with its original HTML.

Nothing is uploaded or automatically saved. The HTML does not modify itself,
and reloading without restoring a downloaded JSONL starts a fresh review.

## Export semantics

| Field | Meaning |
|---|---|
| `text` | The current editor contents, without translation or transliteration. |
| `original_text` | The automatic caption supplied to this kit. |
| `initial_draft_text` | The prefilled caption in the selected writing convention, before manual edits. |
| `output_script`, `text_format`, `label_script` | The chosen editor/output convention: `roman_hinglish` or `native`. |
| `reviewed` | Exactly the explicit checkbox state. |
| `label_status` | `human_reviewed` if checked; `unreviewed` otherwise. |
| `human_review_status` | `reviewed` if checked; `not_reviewed` otherwise. |
| `review_timestamp` | Browser timestamp when checked; `null` when unchecked. |
| `review_exported_at` | Browser timestamp when the JSONL was downloaded. |
| `review_kit_id` | Fingerprint identifying this set of original records. |

Other original metadata is retained: IDs, split, source information, audio
hashes, rights reference/evidence status, alignment fields, and training
eligibility. Original intake flags remain provenance; new review fields record
only the user's transcript check. The kit does **not** set `training_eligible`
to true, certify acoustic alignment, verify permission evidence, or perform
training. A human-check checkbox is an explicit user declaration, not an
automatically inferred quality score.

These four clips have already been used for **diagnostic validation**. Their
correction can help investigate caption quality, but it does not make them a
new independent test set or retroactively change old model results. Any later
evaluation against corrected text must be identified as a separate diagnostic.

## Offline and content handling

The page contains no remote scripts, styles, fonts, or media resources. Audio
uses embedded data URLs. Its content security policy blocks network access and
permits only the included script. Untrusted metadata and captions are embedded
as script-safe JSON and rendered with text nodes or textarea values, never as
HTML. Import reads local JSONL as data and does not execute it.
