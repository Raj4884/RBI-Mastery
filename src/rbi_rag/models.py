"""Small data types shared across the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Page:
    """One page of a source document. `page` is 1-based and matches the PDF viewer."""

    doc_id: str
    page: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A span of text that never crosses a page boundary."""

    chunk_id: str
    doc_id: str
    page: int
    text: str

    @property
    def n_words(self) -> int:
        return len(self.text.split())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        return cls(
            chunk_id=data["chunk_id"],
            doc_id=data["doc_id"],
            page=int(data["page"]),
            text=data["text"],
        )


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk with its score and 1-based rank."""

    chunk: Chunk
    score: float
    rank: int
