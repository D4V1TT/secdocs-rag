from conftest import FakeLLM

from secdocs_rag.evaluation import (
    Question,
    evaluate_answers,
    evaluate_retrieval,
    hit_at_k,
    reciprocal_rank,
    unique_doc_ranking,
)
from secdocs_rag.generation import REFUSAL, build_messages, generate_answer, parse_citations
from secdocs_rag.pipeline import RAGPipeline
from secdocs_rag.retrieval import BM25Retriever, RetrievedChunk


def test_parse_citations_dedupes_in_order():
    assert parse_citations("A [2]. B [1][2]. C [3]") == [2, 1, 3]


def test_prompt_numbers_sources_and_contains_question(chunks):
    retrieved = [RetrievedChunk(c, 1.0) for c in chunks[:2]]
    messages = build_messages("How to store passwords?", retrieved)
    assert messages[0]["role"] == "system"
    assert REFUSAL in messages[0]["content"]
    assert "[1]" in messages[1]["content"] and "[2]" in messages[1]["content"]
    assert messages[1]["content"].endswith("Question: How to store passwords?")


def test_invalid_citations_are_detected(chunks):
    retrieved = [RetrievedChunk(c, 1.0) for c in chunks[:2]]
    answer = generate_answer("q", retrieved, FakeLLM("Claim [1]. Made-up claim [7]."))
    assert answer.cited == [1]
    assert answer.invalid_citations == [7]
    assert not answer.refused


def test_refusal_detected(chunks):
    retrieved = [RetrievedChunk(chunks[0], 1.0)]
    answer = generate_answer("q", retrieved, FakeLLM(REFUSAL))
    assert answer.refused


def test_ranking_metrics():
    ranked = ["A", "B", "C"]
    assert hit_at_k(ranked, {"B"}, 1) == 0.0
    assert hit_at_k(ranked, {"B"}, 2) == 1.0
    assert reciprocal_rank(ranked, {"C"}) == 1/3
    assert reciprocal_rank(ranked, {"Z"}) == 0.0


def test_unique_doc_ranking_keeps_first_occurrence(chunks):
    retrieved = [RetrievedChunk(c, 1.0) for c in [chunks[0], chunks[1], chunks[3], chunks[2]]]
    assert unique_doc_ranking(retrieved) == ["Password_Storage_Cheat_Sheet", "CSRF_Cheat_Sheet"]


def test_evaluate_retrieval_end_to_end(chunks):
    questions = [
        Question("q1", "bcrypt work factor", ("Password_Storage_Cheat_Sheet",), True),
        Question("q2", "synchronizer token", ("CSRF_Cheat_Sheet",), True),
        Question("u1", "football results", (), False), # skipped: not answerable
    ]
    metrics, records = evaluate_retrieval(BM25Retriever(chunks), questions, ks=(1,))
    assert metrics["hit@1"] == 1.0
    assert metrics["mrr@10"] == 1.0
    assert metrics["n_questions"] == 2


def test_evaluate_answers_counts_refusals(chunks):
    questions = [
        Question("q1", "bcrypt work factor", ("Password_Storage_Cheat_Sheet",), True),
        Question("u1", "who won the world cup", (), False),
    ]
    pipeline = RAGPipeline(BM25Retriever(chunks), FakeLLM(REFUSAL), k=2)
    metrics, _ = evaluate_answers(pipeline, questions)
    assert metrics["abstention_on_unanswerable"] == 1.0
    assert metrics["false_refusal_on_answerable"] == 1.0


def test_judge_verdict_is_parsed(chunks):
    questions = [Question("q1", "bcrypt work factor", ("Password_Storage_Cheat_Sheet",), True)]
    pipeline = RAGPipeline(BM25Retriever(chunks), FakeLLM("Use bcrypt [1]."), k=2)
    judge = FakeLLM('Sure! {"supported": true, "reason": "stated in source 1"}')
    metrics, records = evaluate_answers(pipeline, questions, judge)
    assert records[0]["judge"]["supported"] is True
    assert metrics["faithfulness_judge"] == 1.0
    assert metrics["gold_citation_rate"] == 1.0