"""Turn text into vectors (embeddings) so that similar meanings end up close together.

Two backends, both called over plain HTTP so there is no hidden magic:

* OllamaEmbedder: a local model served by Ollama (default: nomic-embed-text).
* OpenAIEmbedder: any OpenAI-compatible /embaddings endpoint.

Vectors are L2-normalized, so the dot product of two vectors equals their cosine
similarity. that lets retrival be a single matrix multiplication.
"""

from __future__ import annotations

from typing import Protocol

import httpx
import numpy as np

from secdocs_rag.config import Settings


class Embedder(Protocol):
    model: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def _task_prefixes(model: str) -> tuple[str, str]:
    """Some embedding models are trained with task prefixes and work worse without them.

    nomic-embed-text expects "search_document: " for indexed text and "search_query: "
    for questions. Other models get no prefix.
    """
    if "nomic" in model:
        return "search_document: ", "search_query: "
    return "", ""


class _BaseEmbedder:
    batch_size = 32

    def __init__(self, model: str, timeout: float) -> None:
        self.model = model
        self._client = httpx.Client(timeout=timeout)
        self._doc_prefix, self._query_prefix = _task_prefixes(model)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return normalize(np.asarray(vectors, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self._doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self._query_prefix + text])[0]


class OllamaEmbedder(_BaseEmbedder):
    def __init__(self, model: str, base_url: str, timeout: float = 120.0) -> None:
        super().__init__(model, timeout)
        self.url = base_url.rstrip("/") + "/api/embed"

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = self._client.post(self.url, json={"model": self.model, "input": texts})
        response.raise_for_status()
        return response.json()["embeddings"]


class OpenAIEmbedder(_BaseEmbedder):
    def __init__(self, model: str, base_url: str, api_key: str, timeout: float = 120.0) -> None:
        super().__init__(model, timeout)
        self.url = base_url.rstrip("/") + "/embeddings"
        self.headers = {"Authorization": f"Bearer {api_key}"}

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = self._client.post(
            self.url, headers = self.headers, json={"model":self.model, "input": texts}
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in data]


def make_embedder(settings: Settings) -> Embedder:
    if settings.embed_provider == "ollama":
        return OllamaEmbedder(settings.embed_model, settings.ollama_url, settings.request_timeout)
    if settings.embed_provider == "openai":
        return OpenAIEmbedder(
            settings.embed_model,
            settings.openai_base_url,
            settings.openai_api_key,
            settings.request_timeout,
        )
    raise ValueError(f"Unknown embed provider: {settings.embed_provider!r}")
