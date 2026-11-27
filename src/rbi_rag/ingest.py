"""PDF (and plain text) ingestion: extract text page by page and clean it.

Page numbers are the PDF page index (1-based), the same number a PDF viewer shows.
They can differ from the page numbers printed on the page itself.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from rbi_rag.models import Page

log = logging.getLogger(__name__)

_PAGE_NUM = re.compile(r"^\s*(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\s*$", re.IGNORECASE)
_SUPPORTED = {".pdf", ".txt"}


def strip_repeated_lines(pages_lines: list[list[str]]) -> list[list[str]]:
    """Remove short lines that repeat on at least half of the pages (headers, footers).

    Only applied to documents with 4 or more pages, so short documents are never over-trimmed.
    """
    n_pages = len(pages_lines)
    if n_pages < 4:
        return pages_lines
    counts: Counter[str] = Counter()
    for lines in pages_lines:
        counts.update({ln for ln in lines if len(ln) <= 100})
    threshold = max(3, n_pages // 2)
    repeated = {ln for ln, c in counts.items() if c >= threshold}
    return [[ln for ln in lines if ln not in repeated] for lines in pages_lines]


def clean_lines(lines: list[str]) -> str:
    """Join lines of one page into a single whitespace-normalised string."""
    kept = [ln for ln in lines if ln and not _PAGE_NUM.match(ln)]
    text = " ".join(kept)
    return re.sub(r"\s+", " ", text).strip()


def normalise_pages(raw_pages: list[str]) -> list[str]:
    """Clean raw page text. Returns one string per input page (possibly empty)."""
    pages_lines: list[list[str]] = []
    for raw in raw_pages:
        raw = raw.replace("­", "")
        raw = re.sub(r"(\w)-\n(\w)", r"\1\2", raw)  # re-join words hyphenated across lines
        pages_lines.append([ln.strip() for ln in raw.splitlines() if ln.strip()])
    pages_lines = strip_repeated_lines(pages_lines)
    return [clean_lines(lines) for lines in pages_lines]


def read_pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    out = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            out.append(page.extract_text() or "")
        except Exception as exc:  # a single bad page should not stop ingestion
            log.warning("%s page %d: text extraction failed (%s)", path.name, i, exc)
            out.append("")
    return out


def read_text_pages(path: Path) -> list[str]:
    """Plain text files use a form feed character (\\f) as the page separator."""
    return path.read_text(encoding="utf-8").split("\f")


def ingest_file(path: Path) -> list[Page]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        raw = read_pdf_pages(path)
    elif suffix == ".txt":
        raw = read_text_pages(path)
    else:
        raise ValueError(f"unsupported file type: {path}")
    doc_id = path.stem.lower()
    cleaned = normalise_pages(raw)
    return [Page(doc_id=doc_id, page=i, text=t) for i, t in enumerate(cleaned, start=1)]


@dataclass
class IngestStats:
    n_docs: int = 0
    n_pages: int = 0
    n_empty_pages: int = 0
    likely_scanned: list[str] = field(default_factory=list)


def ingest_directory(raw_dir: Path, out_path: Path) -> IngestStats:
    """Extract every PDF/TXT in `raw_dir` and write non-empty pages to a JSONL file."""
    files = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in _SUPPORTED)
    if not files:
        raise FileNotFoundError(f"no .pdf or .txt files found in {raw_dir}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = IngestStats()
    with out_path.open("w", encoding="utf-8") as fh:
        for path in files:
            pages = ingest_file(path)
            empty = sum(1 for p in pages if not p.text)
            stats.n_docs += 1
            stats.n_pages += len(pages)
            stats.n_empty_pages += empty
            if pages and empty / len(pages) > 0.5:
                stats.likely_scanned.append(path.name)
            for p in pages:
                if p.text:
                    fh.write(json.dumps(p.__dict__, ensure_ascii=False) + "\n")
    return stats


def load_pages(path: Path) -> list[Page]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `rbi-rag ingest` first.")
    pages = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                pages.append(Page(doc_id=d["doc_id"], page=int(d["page"]), text=d["text"]))
    return pages
