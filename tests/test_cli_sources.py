from rbi_rag.cli import main
from rbi_rag.sources import parse_listing, read_manifest, write_manifest

from .conftest import DEMO_CORPUS, DEMO_GOLD

LISTING = """
<table>
 <tr><td>Reserve Bank of India (Commercial Banks - Governance) Directions, 2025
  <a
   href="https://rbidocs.rbi.org.in/rdocs/notification/PDFs/166MD.PDF">PDF Download 652 kb</a>
 </td></tr>
 <tr><td>
  <a href="https://rbidocs.rbi.org.in/rdocs/notification/PDFs/169MD.PDF">
   Know Your Customer</a></td></tr>
 <tr><td><a href="https://example.com/other.pdf">Not an RBI file</a></td></tr>
 <tr><td><a href="https://rbidocs.rbi.org.in/rdocs/notification/PDFs/166MD.PDF">duplicate</a></td></tr>
 <tr><td><a href="/scripts/page.aspx">Detail page</a></td></tr>
</table>
"""


def test_parse_listing_filters_dedupes_and_titles():
    rows = parse_listing(LISTING)
    assert [r["doc_id"] for r in rows] == ["166md", "169md"]
    assert rows[0]["title"].startswith("Reserve Bank of India (Commercial Banks - Governance)")
    assert "PDF Download" not in rows[0]["title"]
    assert rows[1]["title"] == "Know Your Customer"


def test_manifest_round_trip(tmp_path):
    path = tmp_path / "m.csv"
    write_manifest(parse_listing(LISTING), path)
    rows = read_manifest(path)
    assert [r["doc_id"] for r in rows] == ["166md", "169md"]


def test_cli_demo_flow(tmp_path, capsys):
    data = str(tmp_path / "data")
    base = ["--data-dir", data, "--embedder", "hash"]
    assert main([*base, "ingest", "--raw", str(DEMO_CORPUS)]) == 0
    assert main([*base, "index", "--chunk-words", "60"]) == 0
    assert main([*base, "grep", "root cause analysis"]) == 0
    assert "demo_outsourcing  page 3" in capsys.readouterr().out
    assert main([*base, "ask", "How often must the floating rate be reset?"]) == 0
    assert "quarter" in capsys.readouterr().out
    out_dir = str(tmp_path / "results")
    baseline = str(tmp_path / "baseline.json")
    eval_args = [
        *base, "eval", "--gold", str(DEMO_GOLD), "--split", "all", "--out", out_dir,
        "--chunk-sizes", "60", "--retrievers", "tfidf", "hybrid",
    ]  # fmt: skip
    assert main([*eval_args, "--save-baseline", baseline]) == 0
    assert main([*eval_args, "--baseline", baseline]) == 0
    assert (tmp_path / "results" / "EVAL.md").exists()


def test_cli_reports_missing_files_with_exit_code_2(tmp_path, capsys):
    code = main(["--data-dir", str(tmp_path), "--embedder", "hash", "ask", "anything"])
    assert code == 2
    assert "error:" in capsys.readouterr().err
