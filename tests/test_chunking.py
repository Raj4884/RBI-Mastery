import pytest

from rbi_rag.chunking import chunk_page, chunk_pages
from rbi_rag.models import Page


def _page(text: str, number: int = 3) -> Page:
    return Page(doc_id="doc", page=number, text=text)


def test_short_page_is_one_chunk():
    chunks = chunk_page(_page("The bank must keep records. Records last five years."))
    assert len(chunks) == 1
    assert chunks[0].page == 3
    assert chunks[0].chunk_id == "doc:p3:c0"


def test_chunks_respect_target_size():
    sentences = [f"Sentence number {i} has exactly seven words." for i in range(40)]
    chunks = chunk_page(_page(" ".join(sentences)), target_words=30, overlap_words=0)
    assert len(chunks) > 5
    assert all(c.n_words <= 30 for c in chunks)


def test_overlap_repeats_trailing_sentence():
    sentences = [f"Alpha{i} beta gamma delta epsilon." for i in range(12)]
    chunks = chunk_page(_page(" ".join(sentences)), target_words=15, overlap_words=5)
    assert len(chunks) >= 3
    first_tail = chunks[0].text.split(". ")[-1]
    assert first_tail.rstrip(".") in chunks[1].text


def test_no_overlap_means_no_repeated_sentence():
    sentences = [f"Alpha{i} beta gamma delta epsilon." for i in range(12)]
    chunks = chunk_page(_page(" ".join(sentences)), target_words=15, overlap_words=0)
    joined = " ".join(c.text for c in chunks)
    assert all(joined.count(f"Alpha{i} ") == 1 for i in range(12))


def test_very_long_sentence_is_split():
    long_sentence = " ".join(f"word{i}" for i in range(250)) + "."
    chunks = chunk_page(_page(long_sentence), target_words=100, overlap_words=0)
    assert len(chunks) == 3
    assert all(c.n_words <= 100 for c in chunks)


def test_tiny_fragments_are_dropped():
    assert chunk_page(_page("Annex.")) == []


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_page(_page("Some text here for the test."), target_words=10, overlap_words=10)


def test_chunks_never_cross_pages_and_ids_are_unique():
    pages = [
        Page("d", 1, "First page sentence one. First page sentence two."),
        Page("d", 2, "Second page sentence one. Second page sentence two."),
    ]
    chunks = chunk_pages(pages, target_words=100, overlap_words=10)
    assert {c.page for c in chunks} == {1, 2}
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(("First" in c.text) != ("Second" in c.text) for c in chunks)
