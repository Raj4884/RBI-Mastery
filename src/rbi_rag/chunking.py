"""Sentence-aware chunking. A chunk never crosses a page boundary, so every retrieved
chunk maps to exactly one page and retrieval can be scored against page-level labels."""

from __future__ import annotations

from rbi_rag.models import Chunk, Page
from rbi_rag.textutils import split_sentences


def _split_long(sentence: str, max_words: int) -> list[str]:
    words = sentence.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def chunk_page(
    page: Page, target_words: int = 200, overlap_words: int = 40, min_words: int = 5
) -> list[Chunk]:
    if target_words <= 0:
        raise ValueError("target_words must be positive")
    if not 0 <= overlap_words < target_words:
        raise ValueError("overlap_words must be >= 0 and smaller than target_words")

    units: list[str] = []
    for sentence in split_sentences(page.text):
        if len(sentence.split()) > target_words:
            units.extend(_split_long(sentence, target_words))
        else:
            units.append(sentence)

    texts: list[str] = []
    current: list[str] = []
    count = 0
    for unit in units:
        w = len(unit.split())
        if current and count + w > target_words:
            texts.append(" ".join(current))
            tail: list[str] = []
            tail_words = 0
            for prev in reversed(current):
                pw = len(prev.split())
                if tail_words + pw > overlap_words:
                    break
                tail.insert(0, prev)
                tail_words += pw
            if tail_words + w > target_words:  # overlap would overflow the next chunk
                tail, tail_words = [], 0
            current, count = tail, tail_words
        current.append(unit)
        count += w
    if current:
        texts.append(" ".join(current))

    chunks = []
    for text in texts:
        if len(text.split()) < min_words:
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{page.doc_id}:p{page.page}:c{len(chunks)}",
                doc_id=page.doc_id,
                page=page.page,
                text=text,
            )
        )
    return chunks


def chunk_pages(pages: list[Page], target_words: int = 200, overlap_words: int = 40) -> list[Chunk]:
    out: list[Chunk] = []
    for page in pages:
        out.extend(chunk_page(page, target_words, overlap_words))
    return out
