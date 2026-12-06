from conftest import FakeLLM
from fastapi.testclient import TestClient

from secdocs_rag.api import app
from secdocs_rag.pipeline import RAGPipeline
from secdocs_rag.retrieval import BM25Retriever


class BrokenLLM:
    model = "broken"

    def chat(self, messages, temperature = 0.0):
        raise ConnectionError("backend down")


def make_client(chunks, llm) -> TestClient:
    app.state.pipeline = RAGPipeline(BM25Retriever(chunks), llm, k=2)
    return TestClient(app)


def test_health(chunks):
    with make_client(chunks, FakeLLM()) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_and_marks_cited_sources(chunks):
    with make_client(chunks, FakeLLM("Use bcrypt [1].")) as client:
        response = client.post("/ask", json={"question": "bcrypt work factor?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Use bcrypt [1]."
    assert body["refused"] is False
    assert body["sources"][0]["cited"] is True
    assert body["sources"][1]["cited"] is False


def test_ask_validates_input(chunks):
    with make_client(chunks, FakeLLM()) as client:
        assert client.post("/ask", json={"question": "hi"}).status_code == 422
        assert client.post("/ask", json={"question": "valid question", "k": 0}).status_code == 422


def test_backend_failure_returns_502(chunks):
    with make_client(chunks, BrokenLLM()) as client:
        response = client.post("/ask", json={"question": "bcrypt work factor?"})
    assert response.status_code == 502


