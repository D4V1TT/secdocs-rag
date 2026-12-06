"""HTTP API: POST /ask with a question, get an answer with cited sources.

Run with:  uvicorn secdocs_rag.api:app --port 8000
Docs:      http://localhost:8000/docs

The pipeline is created once at startup (loading the index and models is slow),
then reused for every request. Settings come from SECDOCS_* environment variables,
plus SECDOCS_CHUNK_SiZE, SECDOCS_RETRIEVER and SECDOCS_K for pipeline itself.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from secdocs_rag.config import Settings
from secdocs_rag.embeddings import make_embedder
from secdocs_rag.index import load_index
from secdocs_rag.llm import make_llm
from secdocs_rag.pipeline import RAGPipeline, build_retriever


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int | None = Field(default=None, ge=1, le=20, description="chunks given to the LLM")


class SourceOut(BaseModel):
    number: int
    header: str
    url: str
    score: float
    cited: bool


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[SourceOut]
    timings_ms: dict[str, float]


def pipeline_from_env() -> RAGPipeline:
    settings = Settings.from_env()
    chunk_size = int(os.environ.get("SECDOCS__CHUNK_SIZE", "300"))
    kind = os.environ.get("SECDOCS_RETRIEVER", "hybrid")
    k = int(os.environ.get("SECDOCS_K", "5"))
    index = load_index(settings.index_dir(chunk_size))
    embedder = make_embedder(settings) if kind != "bm25" else None
    return RAGPipeline(build_retriever(index, kind, embedder), make_llm(settings), k=k)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tests set app.state.pipeline themselves before startup;
    if getattr(app.state, "pipeline", None) is None:
        app.state.pipeline = pipeline_from_env()
    yield


app = FastAPI(title="secdocs-rag", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request) -> AskResponse:
    pipeline: RAGPipeline = request.app.state.pipeline
    try:
        answer = pipeline.ask(body.question, body.k)
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Model backend error: {error}") from error
    return AskResponse(
        answer=answer.text,
        refused=answer.refused,
        sources=[
            SourceOut(
                number=s.number,
                header=s.header,
                url=s.url,
                score=s.score,
                cited=s.number in answer.cited,
            )
            for s in answer.sources
        ],
        timings_ms=answer.timings_ms,
    )
