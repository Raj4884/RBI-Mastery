# Writing the gold set

The gold set is the only thing that makes the evaluation honest, so write it carefully and write it yourself.

## Format

One JSON object per line in `eval/gold_set.jsonl`:

```json
{"id": "q001", "question": "...", "doc_id": "169md", "pages": [12], "split": "test", "category": "numeric"}
```

- `doc_id` is the lowercase PDF file name without the extension (`169MD.PDF` becomes `169md`).
- `pages` is a list of PDF page numbers (the number your PDF viewer shows) that contain the answer. Use more than one only when the answer genuinely spans pages.
- `split` is `dev` or `test`. Tune chunk size, prompts and retrievers on `dev`. Report only `test`. If you tune on the questions you report, the numbers are optimistic.
- `category` is free text. Useful values: `numeric`, `yes_no`, `procedure`, `scope`, `cross_reference`.

## Process

1. Read the document. Pick a paragraph that states a rule: a time limit, an amount, a duty, an exception.
2. Write the question as a compliance officer would ask it, not by copying the paragraph's words. Aim for at least a third of the questions to use different vocabulary from the text. Those are the ones that separate dense from keyword retrieval.
3. Find the page with `rbi-rag grep "key phrase"` and confirm it in the PDF.
4. Spread questions over every document you indexed, not just the first few.

## Size

Write at least 40 questions (the tool warns below 30). With 50 questions a hit@5 of 0.80 has a confidence interval of roughly plus or minus 0.11, so small differences between setups are noise. The report prints the interval for exactly this reason.

## Checks before you trust the numbers

- No two questions have the same answer sentence.
- No question was written after looking at which retriever got it right.
- The `test` split was not used for any decision.
