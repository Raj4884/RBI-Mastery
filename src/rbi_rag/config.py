"""Runtime settings, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    embedder: str = "sentence-transformers"  # or "hash" (offline, for tests and demos)
    st_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    gemini_model: str = "gemini-2.5-flash"
    gemini_api_key: str | None = None
    chunk_words: int = 200
    chunk_overlap: int = 40
    top_k: int = 5
    retriever: str = "hybrid"  # tfidf | dense | hybrid
    generator: str = "extractive"  # extractive | gemini

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def pages_path(self) -> Path:
        return self.data_dir / "processed" / "pages.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    def with_(self, **changes) -> Settings:
        return replace(self, **changes)

    @classmethod
    def from_env(cls) -> Settings:
        key = os.getenv("GEMINI_API_KEY") or None
        default_generator = "gemini" if key else "extractive"
        return cls(
            data_dir=Path(os.getenv("RBI_RAG_DATA_DIR", "data")),
            embedder=os.getenv("RBI_RAG_EMBEDDER", "sentence-transformers"),
            st_model=os.getenv("RBI_RAG_ST_MODEL", cls.st_model),
            gemini_model=os.getenv("GEMINI_MODEL", cls.gemini_model),
            gemini_api_key=key,
            chunk_words=int(os.getenv("RBI_RAG_CHUNK_WORDS", "200")),
            chunk_overlap=int(os.getenv("RBI_RAG_CHUNK_OVERLAP", "40")),
            top_k=int(os.getenv("RBI_RAG_TOP_K", "5")),
            retriever=os.getenv("RBI_RAG_RETRIEVER", "hybrid"),
            generator=os.getenv("RBI_RAG_GENERATOR", default_generator),
        )
