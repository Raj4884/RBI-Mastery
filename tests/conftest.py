from __future__ import annotations

from pathlib import Path

import pytest

from rbi_rag.config import Settings
from rbi_rag.ingest import ingest_directory, load_pages
from rbi_rag.pipeline import build_index

ROOT = Path(__file__).resolve().parents[1]
DEMO_CORPUS = ROOT / "examples" / "demo_corpus"
DEMO_GOLD = ROOT / "examples" / "demo_gold.jsonl"


@pytest.fixture(scope="session")
def demo_pages(tmp_path_factory):
    out = tmp_path_factory.mktemp("pages") / "pages.jsonl"
    ingest_directory(DEMO_CORPUS, out)
    return load_pages(out)


@pytest.fixture()
def demo_settings(tmp_path):
    """Settings that use the offline hash embedder and a temporary data folder."""
    settings = Settings(
        data_dir=tmp_path,
        embedder="hash",
        chunk_words=60,
        chunk_overlap=12,
        retriever="hybrid",
        generator="extractive",
    )
    ingest_directory(DEMO_CORPUS, settings.pages_path)
    build_index(settings)
    return settings
