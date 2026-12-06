# SARA decoder repair: standard non-speech suppression

Frozen on 7 December 2026 (Asia/Kolkata), after the original experiment completed
and before any repair-policy predictions or additional-holdout decoding.

## Why another evaluation is necessary

The original, frozen 512-update experiment completed successfully as training,
but its trained checkpoint failed its predefined blind-improvement gate:
validation WER improved from 78.93258% to 57.58427%, while blind WER worsened
from 104.20168% to 124.08964%. Preserve these results unchanged. The trained
weights were not approved for deployment by that experiment.

One trained blind output was 256 separated equals signs. The selected Collabora
checkpoint's generation configuration has an empty `suppress_tokens` list; the
trained exports inherited it. The pinned generic Whisper Base checkpoint has
88 suppressed token IDs, including `=` (28) and space-prefixed `=` (6585).
OpenAI Whisper's published non-speech-token policy suppresses both variants.
Restoring the complete standard list is a general decoder repair, not a filter
tailored to the reference sentence. It does not prevent every form of repetition.

The original generic comparison included a decoder-policy difference in addition
to weight differences. The Hindi starting checkpoint and trained checkpoint did
share the empty policy, so their failed comparison remains meaningful.

## Fixed change

Use the exact 88-token suppression list from `openai/whisper-base` revision
`e37978b90ca9030d5170a5c07aadb050351a65bb`, identified by its generation-config
SHA256 in the policy receipt. Apply that same list to all three candidates.
Keep the original Hindi/transcribe prefix, greedy single-beam decoding, no
sampling, no timestamps, and 256-new-token cap. Change no model weights,
training examples, learning rate, update count, or other decoding parameter.

Candidates are the pinned generic Base, pinned Collabora Hindi Base, and the
fixed 512-update trained checkpoint with adapter tensor digest
`40b426da0ea79de9d5e0446fab6aa764167d8a95ec39518bcd3d939004b6c9f6`.

Sources:

- <https://huggingface.co/openai/whisper-base/blob/e37978b90ca9030d5170a5c07aadb050351a65bb/generation_config.json>
- <https://github.com/openai/whisper/blob/main/whisper/tokenizer.py>
- <https://github.com/openai/whisper/blob/main/whisper/decoding.py>

## Data and independence limits

Re-evaluate all 32 original validation clips with the repaired policy. The old
blind set is now a diagnostic set; do not present it as untouched confirmation
for the repair or overwrite its predictions.

Use 32 additional, never-decoded blind utterances selected in the remaining
order of the original frozen candidate queue, with the same seed and mechanical
audio eligibility rules. Exclude original blind IDs and normalized references,
as well as training/validation recordings and normalized reference duplicates.
Use only predetermined reserve candidates for invalid audio or duration.

The proposed membership digest is
`89ec8f504322bf31bec092960b97b64964aad75bf9f881ab74802d9196b5cd6d`.
Record final membership/manifests/audio hashes before inference. The proposed
32 examples cover 32 tutorial recordings; **29 recordings also occur in the
old blind set and only three recording groups are new**. This is additional
held-out utterance evidence, not an independent new-speaker or new-recording
benchmark. All limitations of the original corpus still apply. Upstream model
pretraining overlap has not been audited.

## Fixed release criteria

Apply the original numerical gates without weakening them:

1. A replacement must reduce normalized WER by at least 5% relative to generic
   Base on both repaired-policy validation and additional holdout. CER,
   repetition flags, and generation-cap flags must not increase on either split.
2. Prefer the trained checkpoint over its Hindi starting checkpoint only if it
   reduces validation WER by at least 5% relative and additional-holdout WER by
   at least two percentage points, with the same nonworsening conditions.
3. Otherwise prefer the independently qualifying Hindi starting checkpoint;
   retain the current live model if neither qualifies.
4. Export the eligible candidate with the repaired generation configuration,
   preserve source weights, and verify the browser export on fixed validation
   audio before release. Report numerical effects of quantization and actual
   browser smoke checks. Export success is not recognition success.

Use shared WER/CER normalization and unchanged repetition diagnostics. Report
all examples, failures, caps, per-clip edit deltas, and exact English-spelling
retention diagnostics. Do not remove the symbol failure from the original
scores, tune on the additional holdout, or convert WER into an accuracy score.
