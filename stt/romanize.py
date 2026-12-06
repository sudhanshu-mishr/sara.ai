"""Convert Devanagari Hindi to casual Roman Hinglish without editing Latin text.

The small word lexicon supplies explicit spelling preferences. Unknown words use
the local, lazily loaded uroman engine. This is script conversion, not translation
or transcript correction. Original non-Devanagari characters are copied exactly.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import sys
import unicodedata


_ASCII_WORD = re.compile(r"[A-Za-z]+\Z")
_JOINERS = frozenset(("\u200c", "\u200d"))
# Preserve complete URLs and email addresses, including Unicode path/local-part
# characters. Their spelling identifies a resource and must not be romanized.
_PROTECTED = re.compile(
    r"(?:[A-Za-z][A-Za-z0-9+.-]*://|www\.)[^\s<>\"']+"
    r"|[^\s<>\"'@]+@[^\s<>\"'@]+\.[^\s<>\"'@]+",
    re.IGNORECASE,
)


class RomanizationError(ValueError):
    """A word could not be converted without silently discarding characters."""


def _devanagari_word_character(character: str) -> bool:
    codepoint = ord(character)
    in_block = 0x0900 <= codepoint <= 0x097F or 0xA8E0 <= codepoint <= 0xA8FF
    return in_block and unicodedata.category(character).startswith(("L", "M"))


@lru_cache(maxsize=1)
def _lexicon() -> dict[str, str]:
    path = Path(__file__).with_name("roman_hinglish_words.json")
    source = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise RomanizationError("The Roman Hinglish word lexicon must be a JSON object.")
    normalized = {}
    for key, value in source.items():
        if (not isinstance(key, str) or not key or
                not all(_devanagari_word_character(c) for c in key) or
                not isinstance(value, str) or not _ASCII_WORD.fullmatch(value)):
            raise RomanizationError("Lexicon entries must map one Devanagari word to ASCII letters.")
        key = unicodedata.normalize("NFC", key)
        if key in normalized and normalized[key] != value:
            raise RomanizationError("Conflicting spellings for canonically equivalent lexicon entries.")
        normalized[key] = value
    return normalized


@lru_cache(maxsize=1)
def _engine():
    try:
        from uroman import Uroman
    except ImportError as error:
        raise RuntimeError(
            "General Hindi romanization needs the local uroman dependency. "
            "Install it with: python -m pip install -r requirements-romanization.txt"
        ) from error
    return Uroman()


@lru_cache(maxsize=4096)
def _romanize_word(word: str) -> str:
    # Normalize only the Devanagari word. Normalizing the whole transcript would
    # also change existing Latin text, URLs or combining-accent spellings.
    canonical = unicodedata.normalize("NFC", "".join(c for c in word if c not in _JOINERS))
    preferred = _lexicon().get(canonical)
    if preferred is not None:
        return preferred
    converted = _engine().romanize_string(canonical, lcode="hin")
    if not isinstance(converted, str) or not _ASCII_WORD.fullmatch(converted):
        raise RomanizationError(
            "uroman could not safely express a Devanagari word using ASCII letters. "
            "Review the original text or add a specific spelling to roman_hinglish_words.json."
        )
    # uroman's bundled Devanagari table maps च -> c and छ -> ch. A casual
    # Hindi spelling profile renders those as ch/chh. Apply this only to newly
    # generated fallback text, never to existing Latin or explicit loanwords.
    return converted.lower().replace("c", "ch")


def _convert_unprotected(text: str) -> str:
    converted = []
    index = 0
    while index < len(text):
        character = text[index]
        if _devanagari_word_character(character):
            end = index + 1
            while end < len(text):
                if _devanagari_word_character(text[end]):
                    end += 1
                elif (text[end] in _JOINERS and end + 1 < len(text) and
                      _devanagari_word_character(text[end + 1])):
                    end += 1
                else:
                    break
            converted.append(_romanize_word(text[index:end]))
            index = end
            continue
        if "\u0966" <= character <= "\u096f":
            converted.append(chr(ord("0") + ord(character) - 0x0966))
        elif character in ("\u0964", "\u0965"):
            converted.append(".")
        else:
            converted.append(character)
        index += 1
    return "".join(converted)


def romanize_text(text: str) -> str:
    """Return Roman Hinglish while preserving pre-existing Latin text exactly.

    Devanagari words are romanized, Devanagari digits become ASCII digits, and
    danda/double danda become periods. URLs/email addresses are protected in full.
    All other scripts, casing, punctuation and whitespace are copied unchanged.
    Unknown Hindi spellings are approximations from uroman, not translated words.
    """
    if not isinstance(text, str):
        raise TypeError("romanize_text expects a str.")
    result = []
    start = 0
    for match in _PROTECTED.finditer(text):
        result.append(_convert_unprotected(text[start:match.start()]))
        result.append(match.group(0))
        start = match.end()
    result.append(_convert_unprotected(text[start:]))
    return "".join(result)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Convert Hindi text to Roman Hinglish locally on CPU.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Text to convert; quote it as one shell argument.")
    source.add_argument("--input", type=Path, help="UTF-8 input file; otherwise read stdin.")
    parser.add_argument("--output", type=Path, help="UTF-8 output file; otherwise write stdout.")
    args = parser.parse_args(argv)
    if args.input and args.output and args.input.resolve() == args.output.resolve():
        parser.error("Use a separate --output file to retain the original transcript.")
    if args.text is not None:
        original = args.text
    elif args.input:
        original = args.input.read_bytes().decode("utf-8")
    else:
        if sys.stdin.isatty():
            parser.error("Provide --text, --input, or pipe UTF-8 text through stdin.")
        original = sys.stdin.buffer.read().decode("utf-8")
    result = romanize_text(original)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(result.encode("utf-8"))
    else:
        sys.stdout.buffer.write(result.encode("utf-8"))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, UnicodeError, RomanizationError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
