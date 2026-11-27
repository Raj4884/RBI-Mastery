# rbi-rag

Question answering over RBI Master Directions. Every answer sentence carries a citation, a verifier removes any sentence its cited sources do not support, and retrieval quality is measured on a hand-written gold set instead of being assumed.

The project answers one question: **which retrieval setup finds the right page of the right direction most often, and how sure are we?** It compares chunk sizes (120, 200, 300 words) and three retrievers (TF-IDF, dense embeddings, hybrid) and reports hit@k and MRR with bootstrap confidence intervals.

## How it works

```
 RBI PDFs ──► ingest ──► chunk ──► embed ──► index (numpy, exact cosine)
 (download)   pypdf      sentence-  sentence-    │
              + clean    aware,     transformers │
                         per page                ▼
 question ──► retrieve (tfidf | dense | hybrid RRF) ──► top-k chunks
                                                          │
                                  generate (Gemini or extractive)
                                                          │
                                  verify (drop unsupported claims)
                                                          ▼
                              cited answer, or an explicit refusal
```

Design choices worth knowing:

- **Chunks never cross a page.** Every retrieved chunk maps to one PDF page, so retrieval can be scored exactly against page-level labels.
- **Hybrid uses reciprocal rank fusion**, which needs no score calibration between TF-IDF and dense scores.
- **The verifier is a lexical check.** It drops sentences with no citation, a citation to a source that was not retrieved, a number that is not in the cited text, or too little word overlap with the cited text. It cannot catch a sentence that reverses a rule ("must" versus "must not"). See Limits.
- **The model may refuse.** If nothing survives verification the API returns an explicit "not enough information" answer.
- **Exact search, not FAISS.** The corpus is a few thousand chunks, so brute-force cosine search is fast and has no recall loss. `VectorIndex.search` is the one place to swap in FAISS.

## Quick start (offline demo, no downloads, no API key)

The demo uses a small **fictional** corpus in `examples/demo_corpus`. It exists to check that the code runs. Its scores are not a result: the corpus is tiny, so every retriever scores 1.000.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test
make demo
```

## Run it on the real RBI documents

```bash
pip install -e ".[dev,dense,llm]"
cp .env.example .env            # add GEMINI_API_KEY, then load it:
set -a; source .env; set +a

# 1. Choose documents. `discover` lists PDF links from the RBI Master Directions page.
#    Open data/manifest.csv and keep 10 to 15 rows. A starter list is in data/manifest.seed.csv.
rbi-rag discover --out data/manifest.csv
rbi-rag download --manifest data/manifest.csv

# 2. Extract text, then chunk, embed and index
rbi-rag ingest
rbi-rag index --chunk-words 200

# 3. Ask questions
rbi-rag ask "What is the time limit to complete customer identification?" --show-sources

# 4. Serve the API
rbi-rag serve                    # http://127.0.0.1:8000/docs
```

If `ingest` warns that a file looks scanned, the PDF has no text layer and needs OCR first.

Answers use Gemini when `GEMINI_API_KEY` is set. Without a key the extractive generator is used: it returns the best-matching source sentences verbatim, which is useful for debugging retrieval.

## Measure retrieval

1. Write 40 to 60 questions from the documents you indexed. Follow `eval/GOLD_SET_GUIDE.md`. Use `rbi-rag grep "phrase"` to find page numbers.
2. Save them as `eval/gold_set.jsonl`. Mark about half `"split": "dev"` for tuning and half `"split": "test"` for the numbers you report.
3. Run the comparison:

```bash
rbi-rag eval --gold eval/gold_set.jsonl --split test --chunk-sizes 120 200 300 \
             --retrievers tfidf dense hybrid --out results
```

This writes `results/EVAL.md` and `results/eval_results.json`. Save a baseline with `--save-baseline eval/baseline.json`; later runs with `--baseline eval/baseline.json` exit with code 1 if a score falls more than 0.02 below it, so a change to chunking or prompts cannot quietly make retrieval worse.

### Results

Paste your own table from `results/EVAL.md` here once you have run it on real documents and a real gold set. State the number of questions, the number of documents and the embedding model next to it.

| Chunk words | Retriever | hit@1 | hit@5 | MRR |
| --- | --- | --- | --- | --- |
| _run `rbi-rag eval` and fill in_ | | | | |

Do not copy numbers from the demo run.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Status and whether the index is loaded |
| `POST /search` | `{"query": "...", "k": 5}` returns the top chunks with document, page and score |
| `POST /ask` | `{"question": "..."}` returns the verified answer, kept claims, dropped claims with reasons, and sources |

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How long must transaction records be kept?"}'
```

Docker: build the index locally first, then `docker compose up --build` (the `data/` folder is mounted into the container).

## Project layout

```
src/rbi_rag/
  ingest.py     PDF/TXT text extraction and cleaning (headers, footers, page numbers)
  chunking.py   sentence-aware chunking, never crossing a page
  embeddings.py sentence-transformers and an offline hashing embedder
  index.py      exact cosine index saved as .npy + .jsonl
  retrieve.py   TF-IDF, dense and hybrid (reciprocal rank fusion) retrievers
  generate.py   Gemini and extractive generators, prompt with [S#] citations
  verify.py     claim verifier
  pipeline.py   index building and the retrieve-generate-verify pipeline
  evaluate.py   gold set loading, hit@k, MRR, bootstrap CIs, baseline gate
  sources.py    discover and download RBI PDFs
  api.py        FastAPI service
  cli.py        `rbi-rag` command
tests/          47 tests (unit, pipeline, API, CLI)
examples/       fictional demo corpus and demo gold set
eval/           gold set guide, template, demo baseline
```

## Limits

- The verifier is lexical. It checks citations, numbers and word overlap. It does not understand negation or conditions, so a sentence can pass while changing a rule's meaning. The retrieval numbers say nothing about answer correctness; measure that separately on a labelled set before claiming it.
- Page labels use the PDF page index, not the page number printed on the page.
- Retrieval is scored at page level. A chunk from the right page counts as correct even if it is not the exact paragraph.
- Scanned PDFs need OCR. Tables are flattened to text.
- The RBI publishes updated versions of its directions. Re-run `download`, `ingest` and `index` to refresh, and re-check your gold set because page numbers can move.
- RBI documents are public but are not included in this repository. Download them with the scripts and cite RBI as the source.

## License

MIT. See `LICENSE`.
