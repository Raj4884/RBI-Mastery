"""Text helpers used by chunking, the extractive generator and the verifier."""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'“\[])")
_TOKEN = re.compile(r"[a-z0-9]+")
_EXTRA_STOP = {"shall", "must", "may", "per", "also", "within", "least"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) | _EXTRA_STOP


def split_sentences(text: str) -> list[str]:
    parts = _SENT_SPLIT.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _stem(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def content_terms(text: str) -> set[str]:
    """Lowercased, lightly stemmed words without stop words. Numbers are kept."""
    out = set()
    for tok in tokens(text):
        if tok in STOP_WORDS:
            continue
        if len(tok) <= 2 and not tok.isdigit():
            continue
        out.add(_stem(tok))
    return out
