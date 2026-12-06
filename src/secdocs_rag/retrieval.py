"""Find the chunks most relavant to a question. Three retrievers, one interface.

* BM25Retriever: keyword search. Scores chunks by shared words, weighting rare words
  more (IDF) and saturating repeated words (K1) with a length correction (b).
  Good at exact terms: "X-Content-Type-Options", "PBKDF2", "etcd".
* DenseRetriever: semantic search. Compares embedding vectors by cosine similarity.
  Goof at paraphrases: "store user passwords safely" matches "password hashing".
*HybridRetriever: runs both and merges the rankings with Reciprocal Rank Fusion.

All return list[RetrievedChunk] sorted best first
"""

from __future__ import annotations

import math
import re
import snowballstemmer
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from secdocs_rag.chunking import Chunk
from secdocs_rag.embeddings import Embedder

_STEMMER = snowballstemmer.stemmer("english")

_TOKEN = re.compile(r"[a-z0-9]+")
# A small stop-word list: words so common they carry no signal for search.
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it of on or should "
    "that the this to use what when where which who why with you your".split()
)


def tokenize(text: str) -> list[str]:
    tokens = [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
    return _STEMMER.stemWords(tokens)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]: ...


class BM25Retriever:
    """Okapi BM25, implemented directly so every number can be explained.

    score(q, d) = sum over query terms t of
         IDF(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * len(d) / avg_len))
    with IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5)).
    """

    def __init__(self, chunks: list[Chunk], k1: float= 1.5, b: float = 0.75 ) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        docs = [tokenize(c.search_text) for c in chunks]
        self.doc_lengths = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg_length = float(self.doc_lengths.mean()) if docs else 0.0

        # Inverted index: term -> list of (chunk index, term frequency in that chunk).
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.postings[term].append((i, tf))

        n = len(docs)
        self.idf = {
            term: math.log(1 + (n - len(p) +0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue # term never appears in the corpus
            for i, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_lengths[i] / self.avg_length)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        return _top_k(self.chunks, self.scores(query), k)


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, embedder: Embedder) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Need exactly one embedding per chunk")
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        query_vector = self.embedder.embed_query(query)
        # Rows and query are unit vectors, so the dor product is the cosine similarity
        return _top_k(self.chunks, self.embeddings @ query_vector, k)


def reciprocal_rank_fusion(
    rankings: list[list[RetrievedChunk]], k: int = 5, rrf_k: int = 60
) -> list[RetrievedChunk]:
    """Merge several rankings: each chunk gets sum of 1 / (rrf_k + rank) over the lists.

    Uses only ranks, not raw scores, because BM25 scores (0 to ~30) and cosine
    similarities (-1 to 1) are different scales and cannot be added directly.
    rrf_k = 60 is the value from the original paper; it stops the top rank of
    one list from dominating.
    """
    fused : dict[str, float] = defaultdict(float)
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item.chunk.chunk_id] += 1.0 / (rrf_k + rank)
            by_id[item.chunk.chunk_id] = item.chunk
    best = sorted(fused.items(), key=lambda pair: pair[1], reverse=True)[:k]
    return [RetrievedChunk(by_id[chunk_id], score) for chunk_id, score in best]


class HybridRetriever:
    def __init__(self, sparse: BM25Retriever, dense: DenseRetriever, candidates: int = 50) -> None:
        self.sparse = sparse
        self.dense = dense
        self.candidates = candidates # how deep to look in each list before fusing

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        return reciprocal_rank_fusion(
            [self.sparse.retrieve(query, self.candidates),
             self.dense.retrieve(query, self.candidates),
            ],
            k=k
        )


def _top_k(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[RetrievedChunk]:
    k = min(k, len(chunks))
    if k == 0:
        return []
    # argpartition finds the k largest in O(n); then we sort only those k
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [RetrievedChunk(chunks[i], float(scores[i])) for i in top]