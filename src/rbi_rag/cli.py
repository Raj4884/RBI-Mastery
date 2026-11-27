"""Command line interface: `rbi-rag <command>`."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rbi_rag.config import Settings


def _settings(args: argparse.Namespace) -> Settings:
    s = Settings.from_env()
    if getattr(args, "data_dir", None):
        s = s.with_(data_dir=Path(args.data_dir))
    if getattr(args, "embedder", None):
        s = s.with_(embedder=args.embedder)
    return s


def cmd_discover(args: argparse.Namespace) -> int:
    from rbi_rag.sources import discover, write_manifest

    rows = discover()
    if args.limit:
        rows = rows[: args.limit]
    write_manifest(rows, Path(args.out))
    print(f"Wrote {len(rows)} PDF links to {args.out}. Open it, delete rows you do not want.")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    from rbi_rag.sources import download_all, read_manifest

    s = _settings(args)
    result = download_all(read_manifest(Path(args.manifest)), s.raw_dir, delay=args.delay)
    for key, ids in result.items():
        print(f"{key}: {len(ids)}")
    return 1 if result["failed"] else 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from rbi_rag.ingest import ingest_directory

    s = _settings(args)
    raw = Path(args.raw) if args.raw else s.raw_dir
    stats = ingest_directory(raw, s.pages_path)
    print(
        f"Documents: {stats.n_docs} | pages: {stats.n_pages} | empty pages: {stats.n_empty_pages}"
    )
    if stats.likely_scanned:
        print("Warning: these files look scanned (mostly empty text); OCR them first:")
        for name in stats.likely_scanned:
            print(f"  {name}")
    print(f"Wrote {s.pages_path}")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    from rbi_rag.pipeline import build_index

    s = _settings(args)
    if args.chunk_words:
        s = s.with_(chunk_words=args.chunk_words, chunk_overlap=args.chunk_words // 5)
    index = build_index(s, pages_path=Path(args.pages) if args.pages else None)
    print(f"Indexed {len(index)} chunks from {index.meta['n_docs']} documents -> {s.index_dir}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from rbi_rag.pipeline import load_pipeline

    s = _settings(args)
    if args.retriever:
        s = s.with_(retriever=args.retriever)
    if args.generator:
        s = s.with_(generator=args.generator)
    pipeline = load_pipeline(s)
    result = pipeline.answer(args.question, args.top_k)
    print(result.answer)
    for d in result.dropped:
        print(f"  [dropped: {d.reason}] {d.text}")
    print()
    for src in result.sources:
        print(f"[S{src.label}] {src.doc_id} p.{src.page}  score={src.score:.3f}")
        if args.show_sources:
            print(f"     {src.text[:300]}")
    return 0


def cmd_grep(args: argparse.Namespace) -> int:
    """Find which page a phrase is on. Use it to write the gold set."""
    from rbi_rag.ingest import load_pages

    s = _settings(args)
    needle = args.phrase.lower()
    found = 0
    for page in load_pages(s.pages_path):
        pos = page.text.lower().find(needle)
        if pos >= 0:
            found += 1
            start = max(0, pos - 80)
            snippet = page.text[start : pos + len(needle) + 80]
            print(f"{page.doc_id}  page {page.page}: ...{snippet}...")
    if not found:
        print("no match")
    return 0 if found else 1


def cmd_eval(args: argparse.Namespace) -> int:
    from rbi_rag.embeddings import get_embedder
    from rbi_rag.evaluate import (
        check_baseline,
        load_gold,
        run_grid,
        save_baseline,
        write_report,
    )
    from rbi_rag.ingest import load_pages

    s = _settings(args)
    pages = load_pages(Path(args.pages) if args.pages else s.pages_path)
    gold = load_gold(Path(args.gold), split=args.split)
    embedder = get_embedder(s.embedder, s.st_model)
    ks = sorted(set(args.ks))
    rows = run_grid(pages, gold, embedder, args.chunk_sizes, args.retrievers, ks)
    n_docs = len({p.doc_id for p in pages})
    print(write_report(rows, ks, Path(args.out), embedder.name, n_docs))
    if args.save_baseline:
        save_baseline(rows, ks, Path(args.save_baseline))
        print(f"Saved baseline to {args.save_baseline}")
    if args.baseline:
        problems = check_baseline(rows, ks, Path(args.baseline), args.tolerance)
        if problems:
            print("Regression against baseline:")
            for p in problems:
                print(f"  {p}")
            return 1
        print("No regression against baseline.")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("rbi_rag.api:app", host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rbi-rag", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--data-dir", help="data folder (default: ./data or $RBI_RAG_DATA_DIR)")
    p.add_argument("--embedder", choices=["sentence-transformers", "hash"])
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("discover", help="list PDF links from the RBI Master Directions page")
    d.add_argument("--out", default="data/manifest.csv")
    d.add_argument("--limit", type=int)
    d.set_defaults(func=cmd_discover)

    d = sub.add_parser("download", help="download the PDFs listed in a manifest CSV")
    d.add_argument("--manifest", default="data/manifest.csv")
    d.add_argument("--delay", type=float, default=1.5, help="seconds between downloads")
    d.set_defaults(func=cmd_download)

    d = sub.add_parser("ingest", help="extract text from PDFs/TXT into pages.jsonl")
    d.add_argument("--raw", help="folder with PDFs (default: <data>/raw)")
    d.set_defaults(func=cmd_ingest)

    d = sub.add_parser("index", help="chunk, embed and save the search index")
    d.add_argument("--pages")
    d.add_argument("--chunk-words", type=int)
    d.set_defaults(func=cmd_index)

    d = sub.add_parser("ask", help="ask a question")
    d.add_argument("question")
    d.add_argument("--retriever", choices=["tfidf", "dense", "hybrid"])
    d.add_argument("--generator", choices=["extractive", "gemini"])
    d.add_argument("--top-k", type=int, default=5)
    d.add_argument("--show-sources", action="store_true")
    d.set_defaults(func=cmd_ask)

    d = sub.add_parser("grep", help="find the page a phrase is on (to build the gold set)")
    d.add_argument("phrase")
    d.set_defaults(func=cmd_grep)

    d = sub.add_parser("eval", help="measure retrieval quality against a gold set")
    d.add_argument("--gold", default="eval/gold_set.jsonl")
    d.add_argument("--pages")
    d.add_argument("--split", default="test", choices=["dev", "test", "all"])
    d.add_argument("--chunk-sizes", type=int, nargs="+", default=[120, 200, 300])
    d.add_argument("--retrievers", nargs="+", default=["tfidf", "dense", "hybrid"])
    d.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5])
    d.add_argument("--out", default="results")
    d.add_argument("--baseline", help="fail (exit 1) if scores drop below this baseline JSON")
    d.add_argument("--tolerance", type=float, default=0.02)
    d.add_argument("--save-baseline", help="write the current scores to this JSON file")
    d.set_defaults(func=cmd_eval)

    d = sub.add_parser("serve", help="run the FastAPI service")
    d.add_argument("--host", default="127.0.0.1")
    d.add_argument("--port", type=int, default=8000)
    d.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
