"""Answer generators. Both cite sources as [S1], [S2], ... in retrieval order."""

from __future__ import annotations

import math
from typing import Protocol

from rbi_rag.models import Hit
from rbi_rag.textutils import content_terms, split_sentences

REFUSAL = "The provided documents do not contain enough information to answer this question."


class Generator(Protocol):
    name: str

    def generate(self, question: str, hits: list[Hit]) -> str: ...


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(
        f"[S{i}] ({h.chunk.doc_id}, page {h.chunk.page})\n{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    )
    return (
        "You answer questions about Reserve Bank of India directions "
        "using only the sources below.\n"
        "Rules:\n"
        "- Use only facts stated in the sources. Do not add outside knowledge.\n"
        "- End every sentence with the label of the source it comes from, like [S2].\n"
        "- Copy numbers, durations and amounts exactly as written in the source.\n"
        f'- If the sources do not answer the question, reply exactly: "{REFUSAL}"\n'
        "- Keep the answer to a few sentences.\n\n"
        f"Sources:\n{sources}\n\n"
        f"Question: {question}\n\nAnswer:"
    )


class ExtractiveGenerator:
    """Offline generator: returns the source sentences that best match the question.

    It needs no API key and copies text verbatim, so its answers always pass the verifier.
    Use it for demos, tests and CI. Use GeminiGenerator for fluent answers.
    """

    name = "extractive"

    def __init__(self, max_sentences: int = 2, min_overlap: int = 2) -> None:
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap

    def generate(self, question: str, hits: list[Hit]) -> str:
        q_terms = content_terms(question)
        if not q_terms:
            return REFUSAL
        needed = min(self.min_overlap, len(q_terms))
        scored: list[tuple[int, int, int, str]] = []  # (-overlap, rank, order, text)
        order = 0
        for label, hit in enumerate(hits, start=1):
            for sentence in split_sentences(hit.chunk.text):
                overlap = len(q_terms & content_terms(sentence))
                if overlap >= needed:
                    scored.append((-overlap, label, order, f"{sentence} [S{label}]"))
                order += 1
        if not scored:
            return REFUSAL
        scored.sort()
        # Keep only sentences that match nearly as well as the best one, so a loose second
        # match does not drag unrelated rules into the answer.
        best = -scored[0][0]
        cutoff = max(needed, math.ceil(0.75 * best))
        kept = [s for s in scored if -s[0] >= cutoff]
        return " ".join(s[3] for s in kept[: self.max_sentences])


class GeminiGenerator:
    """Generates answers with the Gemini API. Needs GEMINI_API_KEY and `pip install '.[llm]'`."""

    name = "gemini"

    def __init__(self, model: str, api_key: str | None) -> None:
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "google-genai is not installed. Run: pip install 'rbi-rag[llm]'"
            ) from exc
        self._client = genai.Client(api_key=api_key)
        self._types = types
        self.model = model

    def generate(self, question: str, hits: list[Hit]) -> str:
        response = self._client.models.generate_content(
            model=self.model,
            contents=build_prompt(question, hits),
            config=self._types.GenerateContentConfig(temperature=0.0),
        )
        return (response.text or "").strip()


def get_generator(name: str, gemini_model: str = "", gemini_api_key: str | None = None):
    if name == "extractive":
        return ExtractiveGenerator()
    if name == "gemini":
        return GeminiGenerator(gemini_model, gemini_api_key)
    raise ValueError(f"unknown generator {name!r} (use 'extractive' or 'gemini')")
