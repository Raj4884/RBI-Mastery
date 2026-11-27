import pytest

from rbi_rag.ingest import (
    clean_lines,
    ingest_directory,
    ingest_file,
    load_pages,
    normalise_pages,
    strip_repeated_lines,
)


def test_clean_lines_drops_page_numbers_and_joins():
    lines = ["Para one", "continues here", "12", "Page 3 of 40", "End."]
    assert clean_lines(lines) == "Para one continues here End."


def test_hyphenated_line_breaks_are_rejoined():
    pages = normalise_pages(["The institu-\ntion must comply."])
    assert pages == ["The institution must comply."]


def test_repeated_headers_removed_only_for_longer_documents():
    header = "Master Direction - Demo"
    raw = [f"{header}\nBody of page {i} has unique text {i}." for i in range(6)]
    cleaned = normalise_pages(raw)
    assert all(header not in p for p in cleaned)
    assert "unique text 2" in cleaned[2]

    short = normalise_pages(raw[:3])
    assert all(header in p for p in short)


def test_strip_repeated_lines_keeps_long_lines():
    long_line = "x " * 80
    pages = [[long_line, f"unique {i}"] for i in range(6)]
    out = strip_repeated_lines(pages)
    assert all(long_line in p for p in out)


def test_txt_pages_use_form_feed(tmp_path):
    f = tmp_path / "Doc One.txt"
    f.write_text("page one text\fpage two text", encoding="utf-8")
    pages = ingest_file(f)
    assert [p.page for p in pages] == [1, 2]
    assert pages[0].doc_id == "doc one"


def test_pdf_ingest_round_trip(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    pdf = tmp_path / "sample.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(72, 750, "Banks must retain records for five years.")
    c.showPage()
    c.drawString(72, 750, "Penalties apply for late reporting.")
    c.showPage()
    c.save()
    pages = ingest_file(pdf)
    assert len(pages) == 2
    assert "retain records for five years" in pages[0].text
    assert pages[1].page == 2


def test_ingest_directory_writes_jsonl_and_flags_scanned(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "good.txt").write_text("Real text on this page.\fMore real text here.", encoding="utf-8")
    (raw / "scan.txt").write_text("\f\f\fonly one", encoding="utf-8")
    out = tmp_path / "pages.jsonl"
    stats = ingest_directory(raw, out)
    assert stats.n_docs == 2
    assert stats.likely_scanned == ["scan.txt"]
    pages = load_pages(out)
    assert {p.doc_id for p in pages} == {"good", "scan"}
    assert all(p.text for p in pages)


def test_empty_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_directory(tmp_path, tmp_path / "out.jsonl")
