# Whisper label-prefix correction

## Evidence from the first training run

The `whisper_tiny_hinglish_v1` run used Transformers 4.57.6 and
`WhisperTokenizerFast`. Its loader passed `language="hi"` and `task="transcribe"`
to `WhisperProcessor.from_pretrained`, but those Python attributes did not update
the serialized Rust tokenizer post-processor.

An offline audit found that all of the first 100 inspected feature-cache entries
started with `[50258, 50363]`:

```text
<|startoftranscript|><|notimestamps|>transcript<|endoftext|>
```

For example, cache `b43077dcc1fcac8f2a8de038f89dfb37c4757057379570054ed0d068f2ac0072.pt`
started with `[50258, 50363, 46758, 21981, ...]`. Loading the exported processor
with Hindi/transcribe arguments reproduced the mismatch: `prefix_tokens`
reported four tokens, while a real text encoding still emitted only the two
special tokens above.

Calling `tokenizer.set_prefix_tokens(language="hi", task="transcribe",
predict_timestamps=False)` rebuilt the backend template. Actual encodings then
began with `[50258, 50276, 50359, 50363]`:

```text
<|startoftranscript|><|hi|><|transcribe|><|notimestamps|>transcript<|endoftext|>
```

This is a verified training-target defect: v1 teacher forcing omitted two
tokens that inference supplied. It offers a concrete explanation for a
training/inference mismatch. It does **not** establish that this was the sole
cause of poor recognition, and it cannot explain failures of an unchanged
pretrained model. Recognition gains require a new controlled experiment.

## Trainer changes

The v2 trainer explicitly synchronizes the tokenizer backend, checks actual
encoded IDs, and does so before filtering transcripts against the decoder token
limit. The two restored tokens count toward that limit.

Feature-cache keys now include their v2 schema, the actual label-prefix IDs,
and the EOS ID. Existing v1 keys are not reused. Every loaded cache entry and
newly encoded label is checked for the expected prefix and EOS; a stale or
malformed entry causes a clear failure instead of silently entering training.

Run configuration records the label-prefix policy, token IDs, token spellings,
EOS ID, and cache schema. Runtime provenance includes the trainer source SHA256.
The checkpoint schema is now `sara.whisper_lora_training.v2`; v1 checkpoints are
rejected for resume because their supervision policy differs. New experiments
should start from the pretrained base with a fresh output directory.

## Offline regression coverage

`tests/test_training_tokenizer.py` builds a tiny in-memory vocabulary with the
real fast-tokenizer backend. It reproduces the stale template, verifies the
repair and save/reload behavior, checks the decoder length boundary, rejects
the observed old cache prefix, and confirms that checking only Python prefix
attributes is insufficient. It requires no model weights or network access.

```bash
python -m unittest tests.test_training_tokenizer tests.test_training_metrics
```

The fast-tokenizer cases require the optional training dependencies; the label
validation checks also run in a standard-library-only environment.
