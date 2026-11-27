"""Embedders. All return L2-normalised float32 matrices so dot product equals cosine."""

from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np

from rbi_rag.textutils import STOP_WORDS, tokens


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder (unigrams and bigrams).

    It needs no model download, so tests, CI and the offline demo can run anywhere. It is
    lexical, so do not report its numbers as dense-retrieval results.
    """

    name = "hash"

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = [t for t in tokens(text) if t not in STOP_WORDS]
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
            for feat in feats:
                h = zlib.crc32(feat.encode("utf-8"))
                sign = 1.0 if (h >> 31) & 1 else -1.0
                out[i, h % self.dim] += sign
            out[i] = np.sign(out[i]) * np.log1p(np.abs(out[i]))
        return _l2_normalise(out)


class SentenceTransformerEmbedder:
    """Dense embeddings from a sentence-transformers model (downloaded on first use)."""

    name = "sentence-transformers"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run: pip install 'rbi-rag[dense]'"
            ) from exc
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 256,
        )
        return np.asarray(vectors, dtype=np.float32)


def get_embedder(name: str, st_model: str = "sentence-transformers/all-MiniLM-L6-v2") -> Embedder:
    if name == "hash":
        return HashingEmbedder()
    if name == "sentence-transformers":
        return SentenceTransformerEmbedder(st_model)
    raise ValueError(f"unknown embedder: {name!r} (use 'hash' or 'sentence-transformers')")
