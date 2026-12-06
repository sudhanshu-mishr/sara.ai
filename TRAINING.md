# SARA speech-to-text training

This workflow prepares a captioned audio dataset, trains Whisper LoRA adapters,
records what actually ran, and transcribes short clips with the resulting model.
It implements **STT only**. TTS needs a separate model and a reviewed dataset with
consistent speaker identities and the intended voice-use permission.

The code is usable on CPU for a measured small-model experiment or on a compatible
CUDA GPU. A prepared notebook is not a trained model: completion evidence is in
the run logs, checkpoint state, changed adapter weights, and evaluation outputs.

## Files

| File | Purpose |
|---|---|
| `training/prepare_vtt_dataset.py` | Merge complete VTT cues, preserve source/split information, and export checked mono 16 kHz WAV clips. |
| `training/train_whisper_lora.py` | Train adapters with explicit optimizer steps, source checks, exact-state resume, and baseline/final diagnostics. |
| `training/transcribe.py` | Transcribe one audio file of at most 30 seconds with a local adapter or merged model. |
| `notebooks/hinglish_stt_gpu.ipynb` | Run the same trainer in a CUDA notebook using an already-prepared private dataset. |
| `requirements-training.txt` | Pinned Python dependencies, excluding the platform-specific PyTorch build. |

Keep original audio, transcripts, permission evidence, checkpoints, and model
weights outside this public repository. The example paths below are local paths,
not upload destinations. These scripts do not publish a model or dataset.

## 1. Install the runtime

Use Python 3.11 or later and FFmpeg/ffprobe on `PATH`. An isolated environment is
recommended. The CPU runtime uses PyTorch 2.8.0 and the pinned dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-training.txt
```

In a GPU notebook, retain its compatible CUDA-enabled PyTorch installation.
**Do not install the CPU wheel there.** Install `requirements-training.txt` and
check `torch.cuda.is_available()` before requesting `--device cuda`. The supplied
notebook does this check and stops if a CUDA GPU is unavailable. A paid service
is not configured or started by this workflow; free GPU availability and session
duration depend on the notebook provider.

## 2. Record sources, splits, and permission evidence

The preparation command reads an audio-intake JSONL manifest. Each source needs
`source_id`, `video_id`, `audio_path`, and `vtt_path`; recorded audio/VTT hashes are
verified when present. Relative paths are resolved from the source manifest's
directory. Keep the original source files unchanged.

Choose splits **before** extracting clips. For example, a private
`source_splits.json` can contain:

```json
{
  "training_video_id": "train",
  "validation_video_id": "validation",
  "test_video_id": "test",
  "noisy_stress_video_id": "stress"
}
```

Every source must be assigned once. All clips from one recording remain in its
assigned split. This prevents adjacent clips from the same recording leaking
across splits. It does **not** establish speaker independence: a recurring host
can appear in both training and held-out recordings. A noisy stress set stays
separate and is never added to `train.jsonl` by preparation.

A private permissions JSON uses a `sources` array:

```json
{
  "evidence_text": "Replace with the actual permission or licence statement.",
  "documentary_evidence_verified": false,
  "sources": [
    {
      "source_id": "your_source_id",
      "video_id": "training_video_id",
      "stt_allowed": false,
      "rights_reference": "Replace with the actual evidence reference.",
      "rights_evidence_status": "not_recorded"
    }
  ]
}
```

Set `stt_allowed` only from an actual authorization or licence covering the
intended training. A user declaration can be recorded as a declaration; if its
supporting document is still pending, retain
`rights_evidence_status: "user_attestation_document_pending"` and
`documentary_evidence_verified: false`. Do not turn a download URL into a licence,
or relabel an unverified declaration as a verified document. STT authorization
does not automatically grant permission for a person's synthetic TTS voice.

## 3. Prepare an experimental caption dataset

Inspect a candidate-only export first when establishing new input formats:

```bash
.venv/bin/python training/prepare_vtt_dataset.py \
  --source-manifest /path/to/audio_intake/manifest.jsonl \
  --splits /path/to/source_splits.json \
  --permissions /path/to/permissions.local.json \
  --output-dir /path/to/candidate_audit \
  --candidates-only
```

To export a deterministic pilot with up to 32 training clips per source:

```bash
.venv/bin/python training/prepare_vtt_dataset.py \
  --source-manifest /path/to/audio_intake/manifest.jsonl \
  --splits /path/to/source_splits.json \
  --permissions /path/to/permissions.local.json \
  --output-dir /path/to/stt_pilot \
  --allow-weak-labels \
  --train-per-source 32 --validation-limit 16 --test-limit 16 --stress-limit 8 \
  --seed 42 --workers 2
```

Omit the four selection limits to export all eligible candidates. Use a new
output directory when changing the source data, split assignment, permission
record, or clipping configuration. A matching rerun checks its existing WAV
sidecars and hashes before reusing clips; it refuses to overwrite changed data.

The default preparation excludes the first and last 60 seconds of each source,
rejects annotation/invalid/overrun cues with a neighboring-cue guard, breaks at
gaps or overlaps, and merges complete adjacent cues into 4–20 second clips.
Text is preserved rather than rewritten to fit the audio. These are deterministic
filters, not speaker diarization, neural speech detection, or forced alignment.
Unmarked music, overlapping speakers, and automatic-caption errors can remain.

`--allow-weak-labels` deliberately permits an **experimental** run with unreviewed,
unaligned automatic captions. It does not mark them corrected or training quality
verified. The original intake's flags are not changed.

The output directory contains:

- `train.jsonl`, `validation.jsonl`, `test.jsonl`, and `stress.jsonl`.
- `audio/<video_id>/<clip_id>.wav` and checked WAV sidecars.
- `all_candidates.jsonl`, `selected_candidates.jsonl`, and `summary.json`.
- `dataset_inputs.json` and `permission_provenance.json` for the preparation audit.

Copy or archive the **whole prepared directory**, preserving relative paths.
Training needs the prepared WAV files and manifests; it does not need the original
long recordings when those paths have been packaged correctly.

### Hinglish labels and script

Hinglish speech may be transcribed in Devanagari, Latin letters, or a mixture.
The current Hindi automatic-caption collection is mostly Devanagari, including
English words written phonetically in that script. That is a label convention,
not a measurement of how much English was spoken. This workflow preserves those
labels and uses the Hindi transcription prompt. It does not create reviewed
Roman Hinglish training labels or a new Hinglish language token.

The inference commands default to a separate **Roman Hinglish output formatter**:
`कोई बात नहीं भाई` becomes `koi baat nahi bhai`. Existing Latin-script words are
preserved, and Hindi words are transliterated with a small style dictionary and
an offline fallback. See [ROMAN_HINGLISH.md](ROMAN_HINGLISH.md). The native
recognition result remains available as `raw_text` and through
`--output-script native`. This change does not alter old datasets, model weights,
decoding settings, or evaluation metrics. A future direct-to-Roman training run
needs its own reviewed labels and declared evaluation convention.

## 4. Benchmark and train on CPU

The following is an example **128-step schedule**, not a claim about an existing
run. The first invocation pauses after five actual optimizer steps:

```bash
.venv/bin/python training/train_whisper_lora.py \
  --train-manifest /path/to/stt_pilot/train.jsonl \
  --validation-manifest /path/to/stt_pilot/validation.jsonl \
  --test-manifest /path/to/stt_pilot/test.jsonl \
  --output-dir /path/to/sara_cpu_run \
  --model-name openai/whisper-tiny --device cpu --lora-scope decoder \
  --batch-size 1 --gradient-accumulation-steps 2 \
  --max-steps 128 --stop-after-steps 5 --save-steps 5 \
  --learning-rate 0.0001 --cpu-threads 4 --eval-samples 16 \
  --generation-max-new-tokens 440 --skip-oversized-labels \
  --allow-weak-labels --merge-model
```

Use `--revision <exact_model_commit>` to pin a known base revision explicitly;
otherwise the trainer resolves and records the actual revision. `--model-cache`
and `--feature-cache-dir` can direct caches to suitable local storage.

`--skip-oversized-labels` records and excludes a whole clip whose transcript
exceeds Whisper's decoder token limit. Without that option, such a clip is an
error. Neither path silently truncates a target transcript.

Inspect the measured time, finite losses, nonzero gradient checks, and saved
checkpoint before choosing a longer schedule for another experiment. A CPU
Whisper-tiny run is a small-model experiment. It is not equivalent to training a
larger model on a GPU, and its duration must be measured on the actual machine.

## 5. Resume the same run

After the example benchmark, repeat the same command with the same data and
training settings, **remove `--stop-after-steps 5`**, and add:

```text
--resume /path/to/sara_cpu_run/checkpoint-000005
```

Keep the planned `--max-steps` unchanged. The trainer checks the model revision,
data and selection hashes, adapter configuration, and training schedule before
resuming optimizer, scheduler, random-number, and sampler state. A model export
alone is not an exact training-resume checkpoint. Resume with the same device
type and precision; CPU-to-CUDA optimizer/scaler-state migration is not supported
by this workflow.

Use only checkpoints produced by this workflow. Tensor state is loaded with
`weights_only=True`; sampler and other metadata are JSON. The output directory
will not silently start a new run over an existing experiment.

The GPU notebook can resume an interrupted compatible CUDA run or start a
separate Whisper-small experiment. **A Whisper-tiny adapter cannot resume on
Whisper-small**: their architectures and parameter shapes differ. Keep the saved
run directory, including `runtime.json` and a complete checkpoint, together when
moving between compatible CUDA notebook sessions. A new GPU experiment needs
its own output directory and schedule; use the prepared dataset again to start
it from the selected base model.

## 6. Read the results

The run directory records the configuration, selected-data fingerprints,
environment versions, training log, checkpoints, and `run_result.json`.

| Output | Meaning |
|---|---|
| `run_result.json` with `paused_after_steps` | Actual steps ran, but the configured target was not completed. Resume its checkpoint. |
| `run_result.json` with `completed_target_steps` | The configured step budget completed; it does not itself establish recognition quality. |
| `evaluation_comparison.json` | Base and final-model measurements on the same deterministic, limited held-out subsets. |
| `checkpoint-XXXXXX/` | Adapter, processor, and full optimizer/scheduler/sampler/RNG state for an interrupted run. |
| `final_adapter/` | Adapter safetensors, exact base reference, processor, generation settings, and SARA metadata. |
| `final_merged_model/` | Optional standalone model, produced with `--merge-model`; it includes the base weights and is larger. |

With automatic captions, WER and CER describe **agreement with those weak
references**, not independently measured recognition accuracy. Compare base and
adapted predictions on manually corrected held-out speech before claiming an
improvement. A lower training loss alone is insufficient. Podcast evaluation is
also not a substitute for testing short device commands, background noise, new
speakers, and the intended microphone.

Checkpoints are local files until copied to durable storage. Notebook runtimes can
end; save the notebook outputs privately, use an appropriate mounted persistent
destination, or download the checkpoint/export archive. The notebook does not
promise uninterrupted or free GPU access.

## 7. Transcribe a short clip

For a standalone merged model:

```bash
.venv/bin/python training/transcribe.py \
  --model-dir /path/to/sara_cpu_run/final_merged_model \
  --audio /path/to/short_clip.wav --device cpu --format json
```

For an adapter:

```bash
.venv/bin/python training/transcribe.py \
  --model-dir /path/to/sara_cpu_run/final_adapter \
  --audio /path/to/short_clip.m4a --device cpu --language hindi --format text
```

The adapter loader uses its recorded model ID and immutable base commit. If that
base is not cached, it downloads that exact public checkpoint; add
`--local-files-only` to prohibit downloads. An older adapter without a recorded
base revision requires `--base-revision <exact_commit>`. Local merged exports do
not need the base-model download.

By default, `text` and plain-text output use Roman Hinglish. Select
`--output-script native` for the original recognized script. JSON always retains
`raw_text` so the display conversion can be checked independently of recognition.
The formatter uses the CPU and makes no network requests during conversion.

The command decodes audio to mono 16 kHz, supports at most 30 seconds, and rejects
longer input rather than silently transcribing only its beginning. It requests
transcription; the model can still make omissions or unwanted language changes.
Romanization cannot recover words the recognizer missed or translated.
Its JSON output flags generation that ends without
an end-of-transcript token. Review generated text, particularly for silence or
noise; the command does not implement streaming, wake-word detection, or device
actions.

## Primary references

- [Whisper model and processor documentation](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/whisper)
- [Whisper-tiny model card](https://huggingface.co/openai/whisper-tiny)
- [PEFT checkpoint format](https://huggingface.co/docs/peft/en/developer_guides/checkpoint)
- [PyTorch installation and version choices](https://pytorch.org/get-started/previous-versions/)
