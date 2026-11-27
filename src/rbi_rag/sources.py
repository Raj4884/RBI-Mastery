"""Finding and downloading RBI Master Direction PDFs.

The listing page lives at https://rbi.org.in/scripts/bs_viewmasterdirections.aspx and links to
PDFs hosted on rbidocs.rbi.org.in. The page layout can change, so `discover` writes a manifest
CSV that you should open and trim before downloading. Please keep requests polite (the
downloader waits between files) and do not commit the PDFs to your repository.
"""

from __future__ import annotations

import csv
import logging
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

LISTING_URL = "https://rbi.org.in/scripts/bs_viewmasterdirections.aspx"
USER_AGENT = "rbi-rag/0.1 (portfolio research project; polite downloader)"
MANIFEST_FIELDS = ["doc_id", "url", "title"]
_PDF_LABEL = re.compile(r"PDF\s*Download.*$", re.IGNORECASE)


def parse_listing(html: str, base_url: str = LISTING_URL) -> list[dict]:
    """Extract PDF links hosted on rbidocs.rbi.org.in from the listing page HTML."""
    soup = BeautifulSoup(html, "html.parser")
    seen: set[str] = set()
    rows: list[dict] = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if "rbidocs.rbi.org.in" not in href.lower() or not href.lower().endswith(".pdf"):
            continue
        url = urljoin(base_url, href)
        if url in seen:
            continue
        seen.add(url)
        title = a.get_text(" ", strip=True)
        if not title or _PDF_LABEL.match(title):
            container = a.find_parent(["tr", "td", "li", "p", "div"])
            title = container.get_text(" ", strip=True) if container else ""
        title = _PDF_LABEL.sub("", title).strip()[:200]
        rows.append({"doc_id": Path(url).stem.lower(), "url": url, "title": title})
    return rows


def write_manifest(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in MANIFEST_FIELDS})


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("url", "").strip()]
    if not rows:
        raise ValueError(f"no rows with a url in {path}")
    for r in rows:
        r["doc_id"] = (r.get("doc_id") or Path(r["url"]).stem).strip().lower()
    return rows


def discover(url: str = LISTING_URL, timeout: int = 30) -> list[dict]:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    return parse_listing(resp.text, base_url=url)


def download_all(
    rows: list[dict], out_dir: Path, delay: float = 1.5, timeout: int = 60
) -> dict[str, list[str]]:
    """Download each PDF in the manifest. Existing files are skipped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[str]] = {"downloaded": [], "skipped": [], "failed": []}
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for i, row in enumerate(rows):
        target = out_dir / f"{row['doc_id']}.pdf"
        if target.exists() and target.stat().st_size > 0:
            result["skipped"].append(row["doc_id"])
            continue
        try:
            resp = session.get(row["url"], timeout=timeout)
            resp.raise_for_status()
            if not resp.content.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            target.write_bytes(resp.content)
            result["downloaded"].append(row["doc_id"])
        except Exception as exc:
            log.warning("failed to download %s: %s", row["url"], exc)
            result["failed"].append(row["doc_id"])
        if i < len(rows) - 1:
            time.sleep(delay)
    return result
