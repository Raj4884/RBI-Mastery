"""Index building and the question-answering pipeline (retrieve, generate, verify)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from rbi_rag.chunking import chunk_pages
from rbi_rag.config import Settings
from rbi_rag.embeddings import Embedder, get_embedder
from rbi_rag.generate import Generator, get_generator
from rbi_rag.index import VectorIndex
from rbi_rag.ingest import load_pages
from rbi_rag.models import Hit
from rbi_rag.retrieve import Retriever, build_retriever
from rbi_rag.verify import Claim, DroppedClaim, verify_answer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceRef:
    label: int
    chunk_id: str
    doc_id: str
    page: int
    score: float
    text: str


@dataclass
class AnswerResult:
    question: str
    answer: str
    abstained: bool
    claims: list[Claim] = field(default_factory=list)
    dropped: list[DroppedClaim] = field(default_factory=list)
    sources: list[SourceRef] = field(default_factory=list)


def to_sources(hits: list[Hit]) -> list[SourceRef]:
    return [
        SourceRef(i, h.chunk.chunk_id, h.chunk.doc_id, h.chunk.page, h.score, h.chunk.text)
        for i, h in enumerate(hits, start=1)
    ]


class RagPipeline:
    def __init__(self, retriever: Retriever, generator: Generator, top_k: int = 5) -> None:
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        return self.retriever.search(query, k or self.top_k)

    def answer(self, question: str, top_k: int | None = None) -> AnswerResult:
        hits = self.search(question, top_k)
        if not hits:
            verified = verify_answer("", hits)
            return AnswerResult(question, verified.text, True)
        raw = self.generator.generate(question, hits)
        verified = verify_answer(raw, hits)
        return AnswerResult(
            question=question,
            answer=verified.text,
            abstained=verified.abstained,
            claims=verified.claims,
            dropped=verified.dropped,
            sources=to_sources(hits),
        )


def build_index(
    settings: Settings,
    pages_path: Path | None = None,
    index_dir: Path | None = None,
    embedder: Embedder | None = None,
) -> VectorIndex:
    """Chunk the ingested pages, embed them, and save the index to disk."""
    pages = load_pages(pages_path or settings.pages_path)
    chunks = chunk_pages(pages, settings.chunk_words, settings.chunk_overlap)
    if not chunks:
        raise ValueError("no chunks produced; check that ingestion extracted text")
    embedder = embedder or get_embedder(settings.embedder, settings.st_model)
    log.info("embedding %d chunks with %s", len(chunks), embedder.name)
    matrix = embedder.embed([c.text for c in chunks])
    meta = {
        "embedder": settings.embedder,
        "st_model": settings.st_model,
        "chunk_words": settings.chunk_words,
        "chunk_overlap": settings.chunk_overlap,
        "n_chunks": len(chunks),
        "n_docs": len({c.doc_id for c in chunks}),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    index = VectorIndex(matrix, chunks, meta)
    index.save(index_dir or settings.index_dir)
    return index


def load_pipeline(settings: Settings, index_dir: Path | None = None) -> RagPipeline:
    """Load a saved index and wire up the retriever and generator from settings."""
    index = VectorIndex.load(index_dir or settings.index_dir)
    # Queries must be embedded by the same model that embedded the chunks.
    embedder = get_embedder(
        index.meta.get("embedder", settings.embedder),
        index.meta.get("st_model", settings.st_model),
    )
    retriever = build_retriever(settings.retriever, index.chunks, embedder, index)
    generator = get_generator(settings.generator, settings.gemini_model, settings.gemini_api_key)
    return RagPipeline(retriever, generator, settings.top_k)
