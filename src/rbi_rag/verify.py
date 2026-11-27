"""Claim verifier: keep an answer sentence only if the sources it cites support it.

A sentence is dropped when it
  1. has no citation,
  2. cites a source label that was not retrieved,
  3. contains a number that does not appear in the cited text, or
  4. shares too few content words with the cited text.

This is a lexical check. It catches invented figures and unsupported sentences, but it cannot
tell whether a supported-looking sentence reverses a rule (for example "must" vs "must not").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rbi_rag.generate import REFUSAL
from rbi_rag.models import Hit
from rbi_rag.textutils import content_terms, split_sentences

_CITE = re.compile(r"\[S(\d+)\]")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_MARKER_BEFORE_PUNCT = re.compile(r"([.!?])\s*((?:\[S\d+\]\s*)+)")


@dataclass(frozen=True)
class Claim:
    text: str
    labels: tuple[int, ...]


@dataclass(frozen=True)
class DroppedClaim:
    text: str
    reason: str


@dataclass
class VerifiedAnswer:
    text: str
    claims: list[Claim] = field(default_factory=list)
    dropped: list[DroppedClaim] = field(default_factory=list)
    abstained: bool = False


def _numbers(text: str) -> set[str]:
    return {m.group(0).replace(",", "").rstrip(".") for m in _NUMBER.finditer(text)}


def verify_answer(raw: str, hits: list[Hit], min_support: float = 0.6) -> VerifiedAnswer:
    by_label = {i: h.chunk.text for i, h in enumerate(hits, start=1)}
    normalised = _MARKER_BEFORE_PUNCT.sub(lambda m: f" {m.group(2).strip()}{m.group(1)} ", raw)
    claims: list[Claim] = []
    dropped: list[DroppedClaim] = []

    for sentence in split_sentences(normalised):
        labels = tuple(dict.fromkeys(int(n) for n in _CITE.findall(sentence)))
        text = re.sub(r"\s+", " ", _CITE.sub("", sentence)).strip()
        text = re.sub(r"\s+([.!?])", r"\1", text)
        if not text:
            continue
        if text.lower().rstrip(".") == REFUSAL.lower().rstrip("."):
            continue
        if not labels:
            dropped.append(DroppedClaim(text, "no citation"))
            continue
        unknown = [n for n in labels if n not in by_label]
        if unknown:
            dropped.append(DroppedClaim(text, f"cites unknown source S{unknown[0]}"))
            continue
        cited_text = " ".join(by_label[n] for n in labels)
        missing = _numbers(text) - _numbers(cited_text)
        if missing:
            dropped.append(DroppedClaim(text, f"number not in cited source: {sorted(missing)[0]}"))
            continue
        claim_terms = content_terms(text)
        if claim_terms:
            support = len(claim_terms & content_terms(cited_text)) / len(claim_terms)
            if support < min_support:
                dropped.append(DroppedClaim(text, f"low support in cited source ({support:.2f})"))
                continue
        claims.append(Claim(text, labels))

    if not claims:
        return VerifiedAnswer(text=REFUSAL, claims=[], dropped=dropped, abstained=True)
    answer = " ".join(f"{c.text} {''.join(f'[S{n}]' for n in c.labels)}" for c in claims)
    return VerifiedAnswer(text=answer, claims=claims, dropped=dropped, abstained=False)
