"""Wire the pieces together: question -> retrieve -> generate -> answer with sources.

'build_retriever' creates any of the three retrievers from a saved index, and
'RAGPipeline' is the object the CLI and API both use.
"""

from __future__ import annotations

import time

from secdocs_rag.embeddings import Embedder
from secdocs_rag.generation import Answer, generate_answer
from secdocs_rag.index import Index
from secdocs_rag.llm import LLM
from secdocs_rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievedChunk,
    Retriever,
)

RETRIEVERS = ("bm25", "dense", "hybrid")


def build_retriever(index: Index, kind: str, embedder: Embedder | None = None) -> Retriever:
    if kind not in RETRIEVERS:
        raise ValueError(f"Unknown retriever: {kind!r}: choose from {RETRIEVERS}")
    if kind == "bm25":
        return BM25Retriever(index.chunks)
    if index.embeddings is None or embedder is None:
        raise ValueError(
            f"Retriever {kind!r} needs embeddings. Build the index with an embedding model "
            "(without --no-embeddings) and make sure the embedding backend is running."
        )
    if index.meta.get("embed_model") != embedder.model:
        raise ValueError(
            f"Index was embedded with {index.meta.get('embed_model')!r} but the current "
            f"embedder is {embedder.model!r}. Rebuild the index or change SECDOCS_EMBED_MODEL."
        )
    dense = DenseRetriever(index.chunks, index.embeddings, embedder)
    if kind == "dense":
        return dense
    return HybridRetriever(BM25Retriever(index.chunks), dense)


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, k: int = 5) -> None:
        self.retriever = retriever
        self.llm = llm
        self.k = k

    def ask_with_context(
        self, question: str, k: int | None = None
    ) -> tuple[Answer, list[RetrievedChunk]]:
        """Answer the question and also return the chunks it was based on."""
        start = time.perf_counter()
        retrieved = self.retriever.retrieve(question, k or self.k)
        retrieved_at = time.perf_counter()
        answer = generate_answer(question, retrieved, self.llm)
        done  = time.perf_counter()
        answer.timings_ms = {
            "retrieval": round((retrieved_at - start) * 1000, 1),
            "generation": round((done - retrieved_at) * 1000, 1),
        }
        return answer, retrieved

    def ask(self, question: str, k: int | None = None) -> Answer:
        return self.ask_with_context(question, k)[0]