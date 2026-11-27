"""Retrievers: TF-IDF (sparse baseline), dense embeddings, and hybrid (reciprocal rank fusion)."""

from __future__ import annotations

from typing import Protocol

from sklearn.feature_extraction.text import TfidfVectorizer

from rbi_rag.embeddings import Embedder
from rbi_rag.index import VectorIndex
from rbi_rag.models import Chunk, Hit


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[Hit]: ...


class TfidfRetriever:
    """Sparse baseline: TF-IDF over unigrams and bigrams with cosine similarity."""

    name = "tfidf"

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english")
        self._matrix = self._vec.fit_transform([c.text for c in chunks])

    def search(self, query: str, k: int) -> list[Hit]:
        if not self.chunks:
            return []
        q = self._vec.transform([query])
        scores = (self._matrix @ q.T).toarray().ravel()
        order = scores.argsort()[::-1][: max(1, k)]
        return [
            Hit(chunk=self.chunks[i], score=float(scores[i]), rank=r)
            for r, i in enumerate(order, start=1)
        ]


class DenseRetriever:
    name = "dense"

    def __init__(self, embedder: Embedder, index: VectorIndex) -> None:
        self.embedder = embedder
        self.index = index

    def search(self, query: str, k: int) -> list[Hit]:
        qv = self.embedder.embed([query])[0]
        found = self.index.search(qv, k)
        return [
            Hit(chunk=self.index.chunks[i], score=s, rank=r)
            for r, (i, s) in enumerate(found, start=1)
        ]


class HybridRetriever:
    """Reciprocal rank fusion of a dense and a sparse retriever.

    fused_score(chunk) = sum over retrievers of 1 / (rrf_k + rank). Rank fusion needs no
    score calibration between the two retrievers.
    """

    name = "hybrid"

    def __init__(
        self, dense: Retriever, sparse: Retriever, pool: int = 50, rrf_k: int = 60
    ) -> None:
        self.dense = dense
        self.sparse = sparse
        self.pool = pool
        self.rrf_k = rrf_k

    def search(self, query: str, k: int) -> list[Hit]:
        pool = max(self.pool, k)
        fused: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        for retriever in (self.dense, self.sparse):
            for hit in retriever.search(query, pool):
                cid = hit.chunk.chunk_id
                chunks[cid] = hit.chunk
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + hit.rank)
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[: max(1, k)]
        return [Hit(chunk=chunks[cid], score=s, rank=r) for r, (cid, s) in enumerate(ranked, 1)]


RETRIEVER_KINDS = ("tfidf", "dense", "hybrid")


def build_retriever(kind: str, chunks: list[Chunk], embedder: Embedder, index: VectorIndex):
    """Build one retriever from an already-built index (so embeddings are computed once)."""
    if kind not in RETRIEVER_KINDS:
        raise ValueError(f"unknown retriever {kind!r}; choose from {RETRIEVER_KINDS}")
    if kind == "tfidf":
        return TfidfRetriever(chunks)
    dense = DenseRetriever(embedder, index)
    if kind == "dense":
        return dense
    return HybridRetriever(dense, TfidfRetriever(chunks))
