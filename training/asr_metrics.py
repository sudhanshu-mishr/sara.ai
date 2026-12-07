"""Small dependency-free ASR agreement metrics that preserve Indic scripts.

These numbers describe agreement with the supplied references. Automatic
captions are not a human-verified accuracy benchmark.
"""
from __future__ import annotations

import unicodedata
from typing import Iterable, Sequence


NORMALIZATION = "NFC; casefold; Unicode punctuation to spaces; collapse whitespace"


def normalize_text(text: str) -> str:
    """Preserve letters, combining marks, numbers and symbols in every script."""
    text = unicodedata.normalize("NFC", text).casefold()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())


def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    """Levenshtein distance with O(min(n, m)) auxiliary memory."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        current = [i]
        for j, hyp in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ref != hyp)))
        previous = current
    return previous[-1]


def _rates(references: list[str], hypotheses: list[str]) -> dict:
    word_count = sum(len(s.split()) for s in references)
    char_count = sum(len(s) for s in references)
    word_edits = sum(edit_distance(r.split(), h.split()) for r, h in zip(references, hypotheses))
    char_edits = sum(edit_distance(r, h) for r, h in zip(references, hypotheses))

    def percent(edits: int, denominator: int):
        if denominator:
            return 100.0 * edits / denominator
        return 0.0 if edits == 0 else None

    return {"wer_percent": percent(word_edits, word_count),
            "cer_percent": percent(char_edits, char_count),
            "word_edits": word_edits, "reference_words": word_count,
            "character_edits": char_edits, "reference_characters": char_count}


def score_predictions(references: Iterable[str], hypotheses: Iterable[str]) -> dict:
    references, hypotheses = list(references), list(hypotheses)
    if len(references) != len(hypotheses):
        raise ValueError("Reference and hypothesis counts differ")
    return {"samples": len(references), "normalization": NORMALIZATION,
            "cer_unit": "Unicode code points, including normalized word spaces",
            "orthographic": _rates(references, hypotheses),
            "normalized": _rates([normalize_text(s) for s in references],
                                 [normalize_text(s) for s in hypotheses])}
