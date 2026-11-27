"""Exact (brute-force) cosine-similarity vector index stored as .npy + .jsonl.

The corpus is a few thousand chunks, so exact search is fast and has no recall loss.
A FAISS index can replace `search` without touching the rest of the code.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rbi_rag.models import Chunk


class VectorIndex:
    def __init__(self, embeddings: np.ndarray, chunks: list[Chunk], meta: dict | None = None):
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise ValueError("embeddings must be a 2-D matrix with one row per chunk")
        self.embeddings = embeddings.astype(np.float32, copy=False)
        self.chunks = chunks
        self.meta = meta or {}

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        if len(self) == 0:
            return []
        k = max(1, min(k, len(self)))
        scores = self.embeddings @ query_vec.astype(np.float32)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        (directory / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> VectorIndex:
        if not (directory / "embeddings.npy").exists():
            raise FileNotFoundError(f"no index in {directory}. Run `rbi-rag index` first.")
        embeddings = np.load(directory / "embeddings.npy")
        with (directory / "chunks.jsonl").open(encoding="utf-8") as fh:
            chunks = [Chunk.from_dict(json.loads(line)) for line in fh if line.strip()]
        meta_path = directory / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return cls(embeddings, chunks, meta)
