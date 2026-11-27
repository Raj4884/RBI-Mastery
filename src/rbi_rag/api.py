"""FastAPI service: /health, /search and /ask."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from rbi_rag import __version__
from rbi_rag.config import Settings
from rbi_rag.pipeline import RagPipeline, load_pipeline, to_sources


class SourceOut(BaseModel):
    label: int
    chunk_id: str
    doc_id: str
    page: int
    score: float
    text: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=50)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class ClaimOut(BaseModel):
    text: str
    labels: list[int]


class DroppedOut(BaseModel):
    text: str
    reason: str


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    claims: list[ClaimOut]
    dropped: list[DroppedOut]
    sources: list[SourceOut]


def create_app(pipeline: RagPipeline | None = None, settings: Settings | None = None) -> FastAPI:
    app = FastAPI(
        title="rbi-rag",
        version=__version__,
        description="Question answering over RBI Master Directions with cited, verified answers.",
    )
    app.state.pipeline = pipeline
    app.state.settings = settings or Settings.from_env()

    def get_pipeline(request: Request) -> RagPipeline:
        if request.app.state.pipeline is None:
            try:
                request.app.state.pipeline = load_pipeline(request.app.state.settings)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
        return request.app.state.pipeline

    @app.get("/health")
    def health(request: Request) -> dict:
        loaded = request.app.state.pipeline is not None
        return {"status": "ok", "version": __version__, "index_loaded": loaded}

    @app.post("/search", response_model=list[SourceOut])
    def search(body: SearchRequest, request: Request) -> list[SourceOut]:
        hits = get_pipeline(request).search(body.query, body.k)
        return [SourceOut(**s.__dict__) for s in to_sources(hits)]

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request) -> AskResponse:
        result = get_pipeline(request).answer(body.question, body.top_k)
        return AskResponse(
            question=result.question,
            answer=result.answer,
            abstained=result.abstained,
            claims=[ClaimOut(text=c.text, labels=list(c.labels)) for c in result.claims],
            dropped=[DroppedOut(text=d.text, reason=d.reason) for d in result.dropped],
            sources=[SourceOut(**s.__dict__) for s in result.sources],
        )

    return app


app = create_app()
