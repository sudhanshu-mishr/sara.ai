# CPU fine-tuning for Roman Hinglish word spelling

This is a small **text transliteration** experiment: a pretrained IndicXlit model
reads one Hindi word in Devanagari and predicts a Roman spelling. It updates
neural model weights. Audio recognition is outside this experiment, and this
model does not replace SARA's default STT model or default Roman formatter.

The curated corpus in [training/roman_style_data/v1](training/roman_style_data/v1)
contains 228 assistant-reviewed spelling preferences: 184 training words and
44 held-out words. Equal lowercase targets and NFC/nukta-equivalent native
spellings stay in one split. Ten explicitly declared style anchors stay in
training. These labels are spelling choices, not human-verified audio references.
The holdout is separate from this adaptation training; the upstream model may
have seen those words during pretraining.

## Reproduce the compatible environment

Use an isolated **Python 3.10** environment on Linux with a C/C++ compiler.
The tested runtime is Python 3.10.22, Torch 1.13.1 CPU and Fairseq 0.12.2.
Use the versions in this recipe: newer Python releases encounter legacy
Fairseq/Hydra import issues, and newer pip versions can reject the old dependency
metadata. Keep existing STT environments unchanged.

```bash
python3.10 -m venv .venv-romanizer
.venv-romanizer/bin/python -m pip install pip==23.3.2 setuptools==68.2.2 wheel==0.41.3 Cython==0.29.37 numpy==1.23.5
.venv-romanizer/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==1.13.1+cpu torchaudio==0.13.1+cpu
.venv-romanizer/bin/python -m pip install --no-build-isolation -r requirements-romanizer-training.txt
.venv-romanizer/bin/python -m pip check
```

The requirements use the official Fairseq v0.12.2 Git commit
`4a388e64cd646ed7d7ad8de8fae55df2b8eea91d`, because its PyPI source distribution
omits `fairseq/clib/libbase/balanced_assignment.cpp` and fails to compile.
The source archive SHA256 is
`131c106573c9f6635120f286958906dbe7847576036d53d8e64d6ec3ce403ccc`.
The tested setup occupies about 1.4 GiB, plus checkpoints and temporary build space.

## Obtain and verify the official model assets

Download AI4Bharat's [IndicXlit native-to-Roman v1.0 release](https://github.com/AI4Bharat/IndicXlit/releases/download/v1.0/indicxlit-indic-en-v1.0.zip)
and extract it under `model_assets/indicxlit`. The release tag resolves to
`042cda8cf6f07450adbd0d00ff74cd40a759154a`. The ZIP contains `corpus-bin/`
dictionaries and `transformer/indicxlit.pt` directly, without an enclosing folder.

| Asset | SHA256 |
| --- | --- |
| Release ZIP, 124,533,637 bytes | `420d23a13cfa953edfb47644bc805de06e97134f25e6d182303a29f55b5a3322` |
| `transformer/indicxlit.pt`, 135,825,281 bytes | `45ffecef88d990ae12f915939b91267a3fc8f69f26331baa59f7932005976f28` |
| `lang_list.txt` | `9f5f2ae3c3eab13746f0874612940a37d0a1603966e35d88d8d7a2aa805c14c2` |

Obtain `lang_list.txt` from this [pinned official source](https://raw.githubusercontent.com/AI4Bharat/IndicXlit/802803ee0afc7a8703815bb3eb79f99f061797a1/app/ai4bharat/transliteration/transformer/models/indic2en/lang_list.txt),
placing it beside `corpus-bin`. The program accepts explicit local asset paths
and does not download anything. The model/code are released under MIT; preserve
the [upstream license and attribution](https://github.com/AI4Bharat/IndicXlit).
Fairseq checkpoints use pickle: load only the hash-verified official release or
checkpoints you created and trust.

## Run the frozen experiment

```bash
.venv-romanizer/bin/python training/train_romanizer_indicxlit.py train \
  --checkpoint model_assets/indicxlit/transformer/indicxlit.pt \
  --data-dir model_assets/indicxlit/corpus-bin \
  --lang-list model_assets/indicxlit/lang_list.txt \
  --train training/roman_style_data/v1/train.jsonl \
  --holdout training/roman_style_data/v1/holdout.jsonl \
  --output-dir runs/roman_style_v1 \
  --max-steps 100 --learning-rate 0.00002 --batch-size 16 \
  --cpu-threads 8 --seed 42 --beam 4 --max-train-seconds 480
```

The fixed protocol uses Adam, betas `(0.9, 0.98)`, epsilon `1e-8`, no weight decay,
constant learning rate, FP32, gradient clipping at 1.0, and the original dropout
0.5. The loss is mean character cross entropy, including EOS and excluding pad.
All 11,295,232 original learned parameters are trainable. Fairseq registers another
4,732,416 duplicate encoder cache parameters; the experiment freezes them and
keeps their already-ineligible fast path disabled. This distinction is recorded
in the protocol instead of calling the duplicated caches new pretrained weights.

Before baseline evaluation, `protocol.json` records the exact data, dictionary,
model, script hashes, package versions and decoder settings. Unknown source or
target tokens are rejected. Baseline and final predictions use the same beam-4
decoder and all 184/44 words. No checkpoint or hyperparameter is selected from
held-out results. Training records finite nonzero gradients, parameter changes,
actual update count, wall time and per-row usage. A time-budget stop is marked
incomplete and does not export a completed model.

`checkpoint_latest.pt` contains optimizer/RNG/data-order state. To resume, repeat
the exact command and add `--resume runs/roman_style_v1/checkpoint_latest.pt`.
The frozen protocol, code, data and model must match. Resuming a completed run
can finish final evaluation/export. Rolling back behind logged updates is
rejected; preserve a separate consistent run directory if doing intentional
recovery. Only the latest resumable checkpoint is retained.

## Use the exported model

`indicxlit_roman_style_final.pt` is an inference checkpoint without optimizer
tensors. Its hash is in `training_summary.json`. Word prediction stays a pure
model operation, independent of the style dictionary:

```bash
.venv-romanizer/bin/python training/train_romanizer_indicxlit.py predict \
  --checkpoint runs/roman_style_v1/indicxlit_roman_style_final.pt \
  --data-dir model_assets/indicxlit/corpus-bin \
  --lang-list model_assets/indicxlit/lang_list.txt \
  --word नमस्ते --word कंप्यूटर
```

For full text, optional `format` mode applies SARA's existing word/phrase
preferences first and uses the neural model only for unknown Hindi words.
Latin text, URLs, separators and original line endings pass through. The model
is not used to rewrite already-English words or repair recognition errors:

```bash
.venv-romanizer/bin/python training/train_romanizer_indicxlit.py format \
  --checkpoint runs/roman_style_v1/indicxlit_roman_style_final.pt \
  --data-dir model_assets/indicxlit/corpus-bin \
  --lang-list model_assets/indicxlit/lang_list.txt \
  --input transcript_native.txt --output transcript_roman.txt \
  --metadata roman_format_metadata.json
```

`--text` is also accepted. Input and output must be different paths. This optional
mode does not affect the 44-word model-only holdout metrics or change the default
STT/formatting backend. A better score against one preferred spelling does not
establish broad Hindi transliteration quality or speech-recognition accuracy.
