# Roman Hinglish STT output

SARA can render a Hindi transcript in casual Roman Hinglish. The conversion is
local and works on CPU. It changes the writing system; it does not translate,
paraphrase, correct recognition errors, or make an unreliable recognizer accurate.
Keep the original transcript alongside the converted text.

## Install

Use Python 3.10 or later, from the repository root:

```bash
python -m pip install -r requirements-romanization.txt
```

The requirements pin `uroman==1.3.1.1` and its `regex` dependency. After installation,
the conversion runs offline using the package's bundled data. It does not need a
GPU, an API key, model downloads, or an inference service. The uroman engine loads
on the first word that needs it and is reused within the process.

## Convert text

```bash
python -m stt.romanize --text "कोई बात नहीं भाई, होता रहता है"
```

Output:

```text
koi baat nahi bhai, hota rehta hai
```

Another supported spelling example:

```text
दुनिया ऐसी चलती है, दुनिया में डिक्टेशन पर रखा है
duniya aisi chalti hai, duniya mei dictation par rakha hai
```

The conversion handles new combinations of words, not a list of complete example
sentences:

```text
कल सुबह बैठक १० बजे है, WhatsApp पर message कर देना।
kal subah baithak 10 baje hai, WhatsApp par message kar dena.
```

For UTF-8 files or standard input:

```bash
python -m stt.romanize --input transcript.txt --output transcript_roman.txt
python -m stt.romanize < transcript.txt > transcript_roman.txt
```

The standalone CLI does not add a newline or normalize existing line endings. It
rejects using the same path for `--input` and `--output`, preserving the original
transcript.

In Python:

```python
from stt.romanize import romanize_text

roman = romanize_text("WhatsApp पर message कर देना।")
assert roman == "WhatsApp par message kar dena."
```

### Optional experimental model integration

The Python API can use a caller-supplied word model for words missing from the
configured preferences:

```python
# predict_word is a callable supplied by the model integration.
roman = romanize_text(transcript, word_fallback=predict_word)
```

`word_fallback` is keyword-only. It receives one canonical Devanagari word at a
time, with NFC normalization and internal Indic joiners removed. Source phrases
and explicit word preferences take priority. Existing Latin text, URLs, email
addresses, numbers and punctuation never reach the callback.

The callback must return one nonempty token containing ASCII letters only. Its
casing and spelling are retained exactly: the formatter does not apply the uroman
`c → ch` profile to model output. Invalid results raise `RomanizationError`; a
noncallable argument raises `TypeError` at API entry. This callback path does not
load uroman and is not cached by the formatter.

This is an integration hook, not default neural conversion or a claim that a
trained model is accurate. Omitting the callback, or passing `None`, retains the
existing cached word-preference/uroman behavior. Model loading and prediction are
the caller's responsibility; the standalone CLI keeps the default behavior.

## Preservation rules

- Existing Latin text is copied exactly, including `WhatsApp`, `Instagram`,
  spelling, capitalization and combining accents. Existing Roman Hindi is not
  rewritten.
- URLs and email addresses are preserved in full, including Unicode paths or
  address characters. Other scripts, existing numbers, whitespace, emoji and
  punctuation are preserved.
- Devanagari digits become ASCII digits. Danda `।` and double danda `॥` become
  periods. Other existing punctuation is unchanged.
- Hindi words are converted in place without sentence rewriting or word deletion.
  Profanity is treated as text and is not censored.
- Canonical normalization and removal of Indic joiners happen only inside a
  Devanagari word, never across the existing Latin transcript.

## Spellings and limits

`stt/roman_hinglish_words.json` contains 228 explicit whole-word preferences.
Examples include `में → mei`, `मैं → main`, `नहीं → nahi`,
`भाई → bhai`, `रहता → rehta` and the conventional loanword spelling
`डिक्टेशन → dictation`. These are output-style choices, not a universal Roman Hindi
standard. To change one preference, edit its individual entry.

The word list also covers common technical loans, such as `फोन → phone`,
`सॉफ्टवेयर → software`, `डाउनलोड → download` and `रिकॉर्डिंग → recording`.
Those are preferred spellings of existing borrowed words, not translations of
Hindi synonyms. Alternative native spellings such as `theek/thik` and
`kyunki/kyonki` remain valid; the configured choices describe the requested style.

### Small source-phrase preferences

`stt/roman_hinglish_phrases.json` stores six explicit Devanagari source phrases:

| Source | Output |
|---|---|
| डे टू डे | day to day |
| थैंक यू | thank you |
| यू आर | you are |
| फॉर मी | for me |
| फ़ाइल सेव करो | file save karo |
| फाइल सेव करो | file save karo |

These rules disambiguate familiar phrases without globally turning `यू` into
`you`, `टू` into `to`, or `सेव` into `save`. For example, isolated `सेव` can also
name a food. The rules run on source text before single-word fallback; they do
not rewrite existing Latin text.

Matches require complete Devanagari tokens and cannot cross punctuation, URLs or
email addresses, or start/end inside a mixed identifier such as `abcथैंक यू` or
`थैंक यूxyz`. NFC-equivalent nukta forms and internal Indic joiners match the same
phrase. If rules overlap, the longest exact source-token sequence wins.

Each original whitespace separator is copied unchanged: `थैंक\tयू` becomes
`thank\tyou`, where `\t` denotes the original tab. Source and target keep the same
token count. Phrase configuration requires a JSON object, single spaces between
configuration tokens, Devanagari-only source words, and ASCII-letter target words.
Invalid counts, punctuation-bearing targets and duplicate/canonically equivalent
sources raise an error. Configuration is cached within a process; restart the
process after changing a word or phrase preference.

The preferences are assistant-reviewed spelling suggestions, not human-verified
speech references. Names and questionable source fragments are not silently
corrected, and rare alternative readings of even a common phrase remain possible.

Words outside the list use the official uroman engine with Hindi language code
`hin`. It handles unseen Devanagari and nukta spellings, but its generic output can
look less casual: for example, `क़िला` becomes `qilaa` and `सूक्ष्मदर्शी` becomes
`suukssmadarshii`. Names, rare words, vowel length and ambiguous spellings still
need review. Both composed and decomposed nukta forms are handled equivalently.
There is no blanket `aa → a` replacement or other global shortening that could
damage words or existing English text. If a token cannot be converted safely to
ASCII letters, the function raises an error rather than silently dropping it.

The fallback applies one explicit phonetic spelling profile: uroman's bundled
Devanagari table uses `c` for `च` and `ch` for `छ`, which this module renders as
`ch` and `chh`. For example, unseen `चमकदार` and `छतरी` become `chamakadaar` and
`chhatarii`. This applies only to newly generated fallback words. Existing Latin
text and preferred lexicon spellings such as `dictation` remain unchanged. Other
vowels and consonants retain uroman's fallback spelling unless an individual word
has an explicit preference; this profile is not a promise of perfect casual
spelling for arbitrary names or words.

Romanization does not recover English brand spellings from every Hindi phonetic
spelling. Existing `WhatsApp` stays `WhatsApp`; an unseen Devanagari spelling of a
brand receives a phonetic fallback unless an explicit, reviewed preference is
added. Converted captions are still draft captions until a person checks them
against the audio. Script conversion alone does not authorize data use or move a
validation clip into training.

## Focused checks

```bash
python -m unittest discover -s tests -p 'test_romanize.py' -v
```

The checks cover the requested spelling examples, an unseen sentence, fallback
words, equivalent nukta forms, English/URL/email preservation, numbers, punctuation,
profanity and file/stdin handling. Phrase checks cover token boundaries, exact
whitespace, longest-match precedence, Indic joiners and invalid configuration.
They do not measure speech-recognition accuracy.

## Dependency provenance and acknowledgement

- [Official isi-nlp/uroman repository](https://github.com/isi-nlp/uroman)
- [Pinned uroman 1.3.1.1 distribution](https://pypi.org/project/uroman/1.3.1.1/)
- [Upstream licence text](https://github.com/isi-nlp/uroman/blob/master/LICENSE.txt)

The package metadata labels an Apache classifier, but the shipped licence text
contains MIT-style permission language plus an explicit project-acknowledgement
condition. Use the actual licence text when redistributing the dependency; retain
its notices. This repository imports the installed package and does not vendor
its implementation or data.

This project uses the universal romanizer software 'uroman' written by Ulf
Hermjakob, USC Information Sciences Institute (2015-2020).
