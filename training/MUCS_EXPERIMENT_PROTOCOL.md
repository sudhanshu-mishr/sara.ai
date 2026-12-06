# SARA speech experiment 2: corrected supervision and Hindi–English speech

Protocol frozen on 7 December 2026 (Asia/Kolkata), before candidate predictions.
This is a bounded acoustic-model adaptation experiment. It is not a claim of
conversational Hinglish quality or of training a foundation model from scratch.

## Question

Can a correctly prompted Whisper Base checkpoint improve Hindi–English
transcription after adaptation to licensed, independently sourced speech?
The previous Tiny run had a confirmed training-label prefix defect; its
adapter and its feature cache are excluded from this experiment.

## Fixed data and provenance

- 512 training clips and 32 validation clips from MUCS Hindi–English training
  data, using different tutorial-recording groups.
- 32 final evaluation clips from the separately released MUCS blind set.
- Seeded selection is frozen by the importer before predictions. Only audio
  validity, duration, transcript length, and declared split/deduplication rules
  may reject an example. Predictions must not influence selection.
- Normalized exact reference duplicates and recording groups may not cross
  the selected splits. The publisher's ordinary test set is not used.
- Training/validation references are publisher narrator scripts, with known
  possible alignment and verbatim-transcription errors. They are not marked
  as reviewed by us. The blind references were validated by the publisher;
  the Hugging Face mirror has not been independently compared with the archive.
- Tutorial IDs are not verified physical speaker identities. These are
  recording-separated splits, not proven speaker-separated splits.
- Preserve upstream CC BY-SA 4.0 attribution, despite the mirrors' CC BY 4.0
  metadata. Record mirror revisions, source row indices, audio hashes, and
  manifest hashes. Signed delivery URLs are not durable provenance.

Sources: <https://openslr.trmal.net/104/>,
<https://navana-tech.github.io/MUCS2021/MUCS-21-Paper.pdf>.

## Starting checkpoint selection

Compare these two fixed candidates on the 32 validation clips only:

| Candidate | Exact revision |
| --- | --- |
| `openai/whisper-base` | `e37978b90ca9030d5170a5c07aadb050351a65bb` |
| `collabora/whisper-base-hindi` | `d2ec6a0cc6f6c2412391f0ddf7e50dddaa1d7a34` |

Select the lower normalized validation WER; use CER as a tie-breaker. The
publisher's scores on other datasets are not our benchmark. The blind subset
must not select the starting checkpoint or change the schedule.

## Fixed adaptation schedule

- Decoder query/value LoRA, rank 16, alpha 32, dropout 0.05.
- 512 optimizer updates, batch size 1, accumulation 2: 1,024 training-example
  presentations, or two passes over 512 examples.
- AdamW, peak learning rate `5e-5`, weight decay 0.01, 32 warmup updates,
  linear decay, gradient clipping at 1.0, seed 42.
- CPU float32, 8 threads; no paid API or additional compute purchase.
- Checkpoint every 128 updates. The fixed final update is the candidate;
  no selection by the blind test and no opportunistic schedule extension.
- Actual training tokens must begin with start-of-transcript, Hindi,
  transcribe, and no-timestamps control tokens, and end with EOS.
- Trainer v2 must reject stale feature-cache labels and v1 checkpoint resumes.
- Record gradient activity, actual adapter hashes before/after, examples seen,
  source code hashes, package versions, and wall-clock training duration.

## Evaluation and promotion

Use identical greedy Hindi/transcribe inference for both pretrained candidates
and the adapted checkpoint: one beam, no sampling, 256 new-token limit, no
timestamps. Do not change decoding parameters after seeing results.

Report unnormalized and normalized WER/CER, per-clip edits, output lengths,
generation-limit flags, and repeated n-gram diagnostics. Normalization is NFC,
casefolding, Unicode punctuation replaced by spaces, and whitespace collapse;
it does not silently translate or romanize Hindi. WER is an edit-distance
measure and can exceed 100%; `100 − WER` is not an accuracy score.

Evaluate the selected starting checkpoint and its final adapted checkpoint on
the same untouched blind subset after training. Run the generic baseline on
the blind subset as a fixed deployment comparator, without adapting to those
predictions. A model can replace the live recognizer only if:

1. On both validation and blind data it reduces normalized WER by at least
   5% relative to the generic Base comparator, does not increase CER, and does
   not increase repetition or generation-limit flags.
2. The trained checkpoint is preferred over its starting checkpoint only if
   it reduces validation WER by at least 5% relative and blind WER by at least
   2 percentage points, without worsening CER, repetition, or limit flags.
   Otherwise retain the better independently evaluated starting checkpoint;
   preserve and report the trained experiment honestly.
3. If neither candidate clears the comparator gate, preserve the existing
   live model. Training loss alone is never a deployment criterion.
4. Any browser export passes transcript parity checks on the fixed validation
   subset before release. A successful training run does not establish that
   quantization or the browser runtime works correctly.

This small technical-tutorial sample cannot establish everyday conversational,
user-voice, noisy-microphone, or accent robustness. The current user sample has
text but no matching recording, so it cannot provide supervised acoustic
training. Further progress needs broader, matched speech and transcripts;
synthetic text generated by an assistant cannot substitute for that audio.
