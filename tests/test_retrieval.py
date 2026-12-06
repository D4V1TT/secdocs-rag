import pytest

from secdocs_rag.index import Index
from secdocs_rag.pipeline import build_retriever
from secdocs_rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievedChunk,
    reciprocal_rank_fusion,
    tokenize
)


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("How do I store the Passwords?") == ["store", "password"]


def test_bm25_ranks_matching_chunk_first(chunks):
    results = BM25Retriever(chunks).retrieve("bcrypt work factor", k=3)
    assert results[0].chunk.section.endswith("bcrypt")
    assert results[0].score > results[1].score


def test_bm25_unknown_words_give_zero_scores(chunks):
    scores = BM25Retriever(chunks).scores("kubernetes etcd")
    assert scores.max() == 0


def test_bm25_rare_term_has_higher_idf(chunks):
    retriever = BM25Retriever(chunks)
    # "cheat appears in every chunk header; "synchronizer in only one chunk.""
    rare = tokenize("synchronizer")[0]
    assert retriever.idf[rare] > retriever.idf["cheat"]


def test_dense_retriever_returns_k_sorted(chunks, fake_embedder):
    embeddings = fake_embedder.embed_documents([c.search_text for c in chunks])
    results = DenseRetriever(chunks, embeddings, fake_embedder).retrieve("synchronizer token", 2)
    assert len(results) ==2
    assert results[0].chunk.doc_id == "CSRF_Cheat_Sheet"
    assert results[0].score >= results[1].score


def test_rrf_rewards_agreement(chunks):
    a, b, c = chunks[0], chunks[1], chunks[2]
    list1 = [RetrievedChunk(a, 9), RetrievedChunk(b, 5)]
    list2 = [RetrievedChunk(b, 0.9), RetrievedChunk(c, 0.8)]
    fused = reciprocal_rank_fusion([list1, list2], k=3)
    # b is ranked in both lists, so it beats a and c, which appear in only one.
    assert fused[0].chunk.chunk_id == b.chunk_id
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)



def test_hybrid_combines_both(chunks, fake_embedder):
    embeddings = fake_embedder.embed_documents([c.search_text for c in chunks])
    hybrid = HybridRetriever(
        BM25Retriever(chunks), DenseRetriever(chunks, embeddings, fake_embedder)
    )
    assert hybrid.retrieve("bcrypt hashing", k=1)[0].chunk.doc_id == "Password_Storage_Cheat_Sheet"


def test_build_retriever_rejects_mismatched_embedding_model(chunks, fake_embedder):
    embeddings = fake_embedder.embed_documents([c.search_text for c in chunks])
    index = Index(chunks, embeddings, {"embed_model": "some-other-model"})
    with pytest.raises(ValueError, match="Rebuild the index"):
        build_retriever(index, "dense", fake_embedder)


def test_build_retriever_needs_embeddings_for_dense(chunks, fake_embedder):
    index = Index(chunks, None, {"embed_model": None})
    with pytest.raises(ValueError, match="needs embeddings"):
        build_retriever(index, "hybrid", fake_embedder)