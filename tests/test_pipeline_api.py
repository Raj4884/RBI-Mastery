from fastapi.testclient import TestClient

from rbi_rag.api import create_app
from rbi_rag.config import Settings
from rbi_rag.generate import REFUSAL, ExtractiveGenerator
from rbi_rag.models import Chunk, Hit
from rbi_rag.pipeline import load_pipeline
from rbi_rag.retrieve import HybridRetriever, TfidfRetriever


def test_pipeline_answers_with_citation_and_correct_page(demo_settings):
    pipeline = load_pipeline(demo_settings)
    result = pipeline.answer(
        "How quickly must a provider notify the regulated entity of an incident?"
    )
    assert not result.abstained
    assert "four hours" in result.answer
    assert "[S" in result.answer
    assert any(s.doc_id == "demo_outsourcing" and s.page == 3 for s in result.sources)


def test_pipeline_abstains_when_documents_do_not_cover_question(demo_settings):
    pipeline = load_pipeline(demo_settings)
    result = pipeline.answer("What is the capital of France?")
    assert result.abstained
    assert result.answer == REFUSAL


def test_extractive_generator_copies_text_so_verifier_keeps_it():
    chunk = Chunk("d:p1:c0", "d", 1, "Reports are due within six hours. Fees are waived.")
    out = ExtractiveGenerator().generate("When are reports due within hours?", [Hit(chunk, 1, 1)])
    assert out.startswith("Reports are due within six hours.")
    assert out.endswith("[S1]")


def test_hybrid_returns_unique_chunks_in_rank_order():
    chunks = [Chunk(f"d:p{i}:c0", "d", i, f"topic{i} alpha beta gamma") for i in range(1, 6)]

    class Fixed:
        name = "fixed"

        def __init__(self, order):
            self.order = order

        def search(self, query, k):
            return [Hit(chunks[i], 1.0, r) for r, i in enumerate(self.order[:k], 1)]

    hybrid = HybridRetriever(Fixed([0, 1, 2]), Fixed([2, 0, 3]))
    hits = hybrid.search("q", 4)
    ids = [h.chunk.chunk_id for h in hits]
    assert len(ids) == len(set(ids))
    assert ids[0] in {"d:p1:c0", "d:p3:c0"}  # both retrievers rank these highly
    assert [h.rank for h in hits] == [1, 2, 3, 4]


def test_tfidf_prefers_the_matching_chunk():
    chunks = [
        Chunk("a", "a", 1, "interest rate on floating loans resets every quarter"),
        Chunk("b", "b", 1, "records must be retained for ten years"),
    ]
    hits = TfidfRetriever(chunks).search("how long are records retained", 2)
    assert hits[0].chunk.chunk_id == "b"


def test_api_health_search_and_ask(demo_settings):
    client = TestClient(create_app(settings=demo_settings))
    assert client.get("/health").json()["status"] == "ok"

    r = client.post("/search", json={"query": "floating rate reset", "k": 3})
    assert r.status_code == 200
    assert len(r.json()) == 3
    assert r.json()[0]["doc_id"] == "demo_lending"

    r = client.post("/ask", json={"question": "How often must high risk customers be reviewed?"})
    body = r.json()
    assert r.status_code == 200
    assert "two years" in body["answer"]
    assert body["sources"][0]["label"] == 1
    assert client.get("/health").json()["index_loaded"] is True


def test_api_validates_input(demo_settings):
    client = TestClient(create_app(settings=demo_settings))
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/search", json={"query": "x", "k": 0}).status_code == 422


def test_api_returns_503_when_no_index(tmp_path):
    settings = Settings(data_dir=tmp_path, embedder="hash", generator="extractive")
    client = TestClient(create_app(settings=settings))
    r = client.post("/ask", json={"question": "anything"})
    assert r.status_code == 503
    assert "index" in r.json()["detail"].lower()


def test_extractive_answer_does_not_pull_in_loosely_related_sentences(demo_settings):
    pipeline = load_pipeline(demo_settings)
    result = pipeline.answer(
        "What is the maximum spread over the benchmark for small business loans?"
    )
    assert "six percentage points" in result.answer
    assert "prepayment" not in result.answer.lower()
