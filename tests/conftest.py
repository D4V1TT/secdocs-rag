"""Shared test fixtures: a tiny corpus and fake models, so tests run offline in seconds."""

from __future__ import annotations

import zlib

import numpy as np
import pytest

from secdocs_rag.chunking import chunk_corpus
from secdocs_rag.corpus import Document
from secdocs_rag.embeddings import normalize
from secdocs_rag.retrieval import tokenize

PASSWORDS = """# Password Storage Cheat Sheet

## Introduction

Passwords must never be stored in plain text. Use a slow hashing algorithm.

## Password Hashing Algorithms

### bcrypt

Use bcrypt with a work factor of 10 or more, Inputs are limited to 72 bytes.

```python
# a heading-like line inside code must not start a new section
# Not a Heading
hashed = bcrypt.hash.hashpw(password, bcrypt.gensalt(rounds=12))
```
"""

CSRF = """# Cross-Site Request Forgery Prevention Cheat Sheet

## Introduction

CSRF tricks a logged-in user's browser into sending an unwanted request.

## Synchronizer Token Pattern

Stateful applications should use the synchronizer token pattern: a random token per session
checked on every state-changing request.
"""


@pytest.fixture
def documents() -> list[Document]:
    return [
        Document("Password_Storage_Cheat_Sheet", "Password Storage Cheat Sheet", PASSWORDS, "u1"),
        Document("CSRF_Cheat_Sheet", "Cross-Site Request Forgery Prevention Cheat Sheet", CSRF, "u2"),
    ]


@pytest.fixture
def chunks(documents):
    return chunk_corpus(documents, max_words=300, overlap_words=50)


class FakeEmbedder:
    """Deterministic bag-of-words embedding: each word is hashed into one of 256 slots.

    Not semantic at all, but texts sharing words get similar vectors, which is enough
    to test the dense retrieval plumbing without downloading a model.
    """

    model = "fake-embedder"
    dim = 256

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            v[zlib.crc32(token.encode()) % self.dim] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return normalize(self._vector(text))


class FakeLLM:
    """Returns a fixed reply and records the messages it was sent."""

    model = "fake-llm"

    def __init__(self, reply: str = "Use bcrypt with a work factor of 10 [1].") -> None:
        self.reply = reply
        self.calls: list[list[dict]] = []

    def chat(self, messages, temperature: float = 0.0) -> str:
        self.calls.append(messages)
        return self.reply


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()