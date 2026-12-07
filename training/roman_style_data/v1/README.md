# Roman Hinglish style pairs v1

These 228 native-Hindi/Roman word pairs are assistant-reviewed output preferences
for a small text-transliteration experiment. They are not audio-backed STT labels,
independently human-validated references, or an exhaustive list of valid Roman
spellings. No complete private transcript or recording is included.

The original 148 formatter preferences and 80 separately reviewed additions form
this corpus. Targets use casual spellings such as `mei`, `nahi`, and `rehta`, and
conventional spellings for recognizable English loans such as `software`.
`roman` is lowercase for the pretrained model's character vocabulary;
`display_roman` retains configured display casing such as `MRP`.

## Fixed split

- `train.jsonl`: 184 word pairs.
- `holdout.jsonl`: 44 word pairs, excluded from optimizer updates.
- `pairs.jsonl`: all 228 pairs, with split and provenance fields.
- `corpus_manifest.json`: hashes, grouping rules, and the freeze record.

Equal lowercase targets and native spellings equivalent after nukta removal are
grouped before the deterministic split. Ten explicit house-style targets are
declared training anchors. The first 44 eligible groups in the seeded hash order
are held aside. Native word forms and target spellings do not overlap between
training and holdout; related inflections can still occur across groups. This is
disjointness within this adaptation corpus, not a claim about upstream pretraining.

The separate frozen sentence-format diagnostic did not supply these labels and
must not be used to expand this corpus after its results are observed. These word
targets also appear in the rule-based formatter, so this word holdout is suitable
for the separately trained neural model, not for testing the lookup formatter.

## Use and interpretation

See [ROMANIZER_TRAINING.md](../../../ROMANIZER_TRAINING.md) for the isolated CPU
experiment. Compare the pretrained and final neural checkpoints with the same
decoder and unchanged holdout. Exact target agreement measures fit to these
specific preferences; other spellings may be acceptable. Do not interpret it as
speech-recognition accuracy or proof that arbitrary unseen words are correct.

Phrase rules are excluded from isolated-word training. Context-dependent words
such as `सेव`, `यू`, and `टू` should not acquire one global English interpretation
from a phrase example. Existing Latin text, identifiers, and URLs remain the
responsibility of the transcript-preserving formatter.
