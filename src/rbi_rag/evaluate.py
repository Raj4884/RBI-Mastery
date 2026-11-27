"""Retrieval evaluation: hit@k and MRR against a hand-written, page-level gold set.

Gold file format (JSON Lines), one question per line:
  {"id": "q001", "question": "...", "doc_id": "169md", "pages": [12], "split": "test",
   "category": "numeric"}

A retrieved chunk is relevant when it comes from the gold document and from one of the gold
pages. Chunks never cross page boundaries, so this check is exact.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rbi_rag.chunking import chunk_pages
from rbi_rag.embeddings import Embedder
from rbi_rag.index import VectorIndex
from rbi_rag.models import Chunk, Hit, Page
from rbi_rag.retrieve import RETRIEVER_KINDS, Retriever, build_retriever

MIN_RECOMMENDED_QUESTIONS = 30


@dataclass(frozen=True)
class GoldItem:
    id: str
    question: str
    doc_id: str
    pages: tuple[int, ...]
    split: str = "test"
    category: str = ""


def load_gold(path: Path, split: str = "all") -> list[GoldItem]:
    if not path.exists():
        raise FileNotFoundError(f"gold set not found: {path}")
    items: list[GoldItem] = []
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                item = GoldItem(
                    id=str(d["id"]),
                    question=d["question"],
                    doc_id=str(d["doc_id"]).lower(),
                    pages=tuple(int(p) for p in d["pages"]),
                    split=d.get("split", "test"),
                    category=d.get("category", ""),
                )
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{n}: bad gold line ({exc!r})") from exc
            if not item.pages:
                raise ValueError(f"{path}:{n}: 'pages' must not be empty")
            if split == "all" or item.split == split:
                items.append(item)
    if not items:
        raise ValueError(f"no gold questions found in {path} for split={split!r}")
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("gold question ids must be unique")
    return items


def is_relevant(chunk: Chunk, gold: GoldItem) -> bool:
    return chunk.doc_id == gold.doc_id and chunk.page in gold.pages


def first_relevant_rank(hits: list[Hit], gold: GoldItem) -> int | None:
    for hit in hits:
        if is_relevant(hit.chunk, gold):
            return hit.rank
    return None


def bootstrap_ci(
    values: list[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def score_ranks(ranks: list[int | None], ks: list[int]) -> dict:
    n = len(ranks)
    out: dict = {"n_questions": n}
    for k in ks:
        flags = [1.0 if r is not None and r <= k else 0.0 for r in ranks]
        out[f"hit@{k}"] = sum(flags) / n
        if k == max(ks):
            out[f"hit@{k}_ci"] = bootstrap_ci(flags)
    rr = [1.0 / r if r is not None and r <= max(ks) else 0.0 for r in ranks]
    out["mrr"] = sum(rr) / n
    out["mrr_ci"] = bootstrap_ci(rr)
    return out


def evaluate_retriever(retriever: Retriever, gold: list[GoldItem], ks: list[int]) -> dict:
    kmax = max(ks)
    ranks = [first_relevant_rank(retriever.search(g.question, kmax), g) for g in gold]
    result = score_ranks(ranks, ks)
    result["ranks"] = ranks
    return result


def run_grid(
    pages: list[Page],
    gold: list[GoldItem],
    embedder: Embedder,
    chunk_sizes: list[int],
    kinds: list[str],
    ks: list[int],
) -> list[dict]:
    """Evaluate every (chunk size, retriever) pair. Overlap is 20% of the chunk size."""
    for kind in kinds:
        if kind not in RETRIEVER_KINDS:
            raise ValueError(f"unknown retriever {kind!r}")
    rows: list[dict] = []
    for size in chunk_sizes:
        chunks = chunk_pages(pages, size, size // 5)
        matrix = embedder.embed([c.text for c in chunks])
        index = VectorIndex(matrix, chunks)
        for kind in kinds:
            retriever = build_retriever(kind, chunks, embedder, index)
            result = evaluate_retriever(retriever, gold, ks)
            result.pop("ranks")
            rows.append({"chunk_words": size, "retriever": kind, "n_chunks": len(chunks), **result})
    return rows


def _fmt_ci(value: float, ci: tuple[float, float]) -> str:
    return f"{value:.3f} ({ci[0]:.3f} to {ci[1]:.3f})"


def to_markdown(rows: list[dict], ks: list[int], embedder_name: str, n_docs: int) -> str:
    kmax = max(ks)
    header = (
        ["Chunk words", "Retriever", "Chunks"]
        + [f"hit@{k}" for k in ks[:-1]]
        + [f"hit@{kmax} (95% CI)", "MRR (95% CI)"]
    )
    lines = [
        f"Questions: {rows[0]['n_questions']} | Documents: {n_docs} | "
        f"Dense embedder: {embedder_name}",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for r in rows:
        cells = [str(r["chunk_words"]), r["retriever"], str(r["n_chunks"])]
        cells += [f"{r[f'hit@{k}']:.3f}" for k in ks[:-1]]
        cells += [_fmt_ci(r[f"hit@{kmax}"], r[f"hit@{kmax}_ci"]), _fmt_ci(r["mrr"], r["mrr_ci"])]
        lines.append("| " + " | ".join(cells) + " |")
    if rows[0]["n_questions"] < MIN_RECOMMENDED_QUESTIONS:
        lines += [
            "",
            f"Warning: only {rows[0]['n_questions']} questions. "
            f"Use at least {MIN_RECOMMENDED_QUESTIONS} before quoting these numbers.",
        ]
    return "\n".join(lines) + "\n"


def write_report(rows: list[dict], ks: list[int], out_dir: Path, embedder_name: str, n_docs: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    markdown = to_markdown(rows, ks, embedder_name, n_docs)
    (out_dir / "EVAL.md").write_text(markdown, encoding="utf-8")
    return markdown


def _key(row: dict) -> str:
    return f"{row['chunk_words']}/{row['retriever']}"


def save_baseline(rows: list[dict], ks: list[int], path: Path) -> None:
    kmax = max(ks)
    data = {_key(r): {"mrr": r["mrr"], f"hit@{kmax}": r[f"hit@{kmax}"]} for r in rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def check_baseline(rows: list[dict], ks: list[int], path: Path, tolerance: float) -> list[str]:
    """Return one message per metric that fell more than `tolerance` below the baseline."""
    baseline = json.loads(path.read_text(encoding="utf-8"))
    kmax = max(ks)
    problems = []
    for r in rows:
        base = baseline.get(_key(r))
        if base is None:
            continue
        for metric in ("mrr", f"hit@{kmax}"):
            if metric in base and r[metric] < base[metric] - tolerance:
                problems.append(
                    f"{_key(r)} {metric}: {r[metric]:.3f} < baseline {base[metric]:.3f} "
                    f"- {tolerance}"
                )
    return problems
