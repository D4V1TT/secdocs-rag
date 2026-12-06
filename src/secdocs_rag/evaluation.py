"""Measure whether the system works, in two separate layers.

Retrieval evaluation:
    For each question we know which cheat sheet(s) contain the answer ("gold docs").
    * hit@k: share of questions where a gold doc appears in the top k results.
    * MRR@10: mean of 1/ (rank of the first gold doc), 0 if not in the top 10.
      Rewards putting the right document first, not just somewhere in the list.
    Metrics are computed at document level: several chunks can come from the same
    Cheat Sheet, so the ranked list is de-duplicated by document first.

 Answer evaluation:
     * abstention rate on unanswerable question: did it say "I don't know"?
     * false refusal rate on answerable questions: did it refuse when it should answer?
     * citation validity: share of answers whose citations all point to real sources.
     * gold citation rate: share of answered questions that cite gold document.
     * faithfulness: does a second LLm call find every claim
       supported by the cited sources?
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from secdocs_rag.generation import Answer, format_sources
from secdocs_rag.llm import LLM
from secdocs_rag.pipeline import RAGPipeline
from secdocs_rag.retrieval import RetrievedChunk, Retriever

DEFAULT_KS = (1, 3, 5, 10)

@dataclass(frozen=True)
class Question:
    id: str
    question: str
    gold_docs: tuple[str, ...]
    answerable: bool


def load_questions(path: Path) -> list[Question]:
    questions = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                questions.append(
                    Question(row["id"], row["question"], tuple(row["gold_docs"]), row["answerable"])
                )
    return questions


# ---------- retrival metrics ----------


def unique_doc_ranking(retrieved: list[RetrievedChunk]) -> list[str]:
    """Document ids in order of first appearance: [A, A, B, A, C] -> [A, B, C]]"""
    return list(dict.fromkeys(item.chunk.doc_id for item in retrieved))


def hit_at_k(ranked_docs: list[str], gold: set[str], k: int) -> float:
    return 1.0 if any(doc in gold for doc in ranked_docs[:k]) else 0.0


def reciprocal_rank(ranked_docs: list[str], gold: set[str], k: int = 10) -> float:
    for rank, doc in enumerate(ranked_docs[:k], start=1):
        if doc in gold:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
        retriever: Retriever,
        questions: list[Question],
        ks: tuple[int, ...] = DEFAULT_KS,
        depth: int = 30,
) -> tuple[dict[str, float], list[dict]]:
    """Return aggregate metrics and one record per question (for error analysis).

    'depth' chunks are retrieved so that, after de-duplicating by document, at
    least max(ks) distinct documents are usually available
    """
    answerable = [q for q in questions if q.answerable]
    records = []
    for q in answerable:
        ranked = unique_doc_ranking(retriever.retrieve(q.question, depth))
        gold = set(q.gold_docs)
        record = {"id": q.id, "question": q.question, "gold": list(gold), "top5": ranked[:5]}
        for k in ks:
            record[f"hit@{k}"] = hit_at_k(ranked, gold, k)
        record["rr@10"] = reciprocal_rank(ranked, gold, 10)
        records.append(record)

    metrics = {f"hit@{k}": statistics.mean(r[f"hit@{k}"] for r in records) for k in ks}
    metrics["mrr@10"] = statistics.mean(r["rr@10"] for r in records)
    metrics["n_questions"] = len(records)
    return metrics, records


# ---------- answer metrics ----------

JUDGE_PROMPT = """You check whether an answer is supported by its sources.

Sources:
{sources}

Answer:
{answer}

Is every factual claim in the answer supported by the sources? Reply with JSON only:
{{"supported": true or false, "reason": "<one sentence>"}}"""


def judge_faithfulness(answer: Answer, retrieved: list[RetrievedChunk], judge: LLM) -> dict:
    prompt = JUDGE_PROMPT.format(sources=format_sources(retrieved), answer=answer.text)
    raw = judge.chat([{"role": "user", "content": prompt}])
    try:
        start, end = raw.index("{"), raw.rindex("}") + 1
        verdict = json.loads(raw[start:end])
        return {"supported": bool(verdict["supported"]), "reason": str(verdict.get("reason"))}
    except (ValueError, KeyError, json.JSONDecodeError):
        return {"supported": None, "reason": f"Unparseable judge output: {raw[:200]}"}


def evaluate_answers(
        pipeline: RAGPipeline,
        questions: list[Question],
        judge: LLM | None = None,
) -> tuple[dict[str, float], list[dict]]:
    records = []
    for q in questions:
        answer, retrieved = pipeline.ask_with_context(q.question)
        record = {
            "id": q.id,
            "question": q.question,
            "answerable": q.answerable,
            "answer": answer.text,
            "refused": answer.refused,
            "cited_docs": answer.cited_doc_ids,
            "invalid_citations": answer.invalid_citations,
            "gold_cited": bool(set(answer.cited_doc_ids) & set(q.gold_docs)),
            "latency_ms": answer.timings_ms
        }
        if judge is not None and q.answerable and not answer.refused:
            record["judge"] = judge_faithfulness(answer, retrieved, judge)
        records.append(record)

    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    answered = [r for r in answerable if not r["refused"]]

    def share(rows: list[dict], key) -> float:
        return round(statistics.mean(1.0 if key(r) else 0.0 for r in rows), 3) if rows else float("nan")

    metrics = {
        "abstention_on_unanswerable": share(unanswerable, lambda r: r["refused"]),
        "false_refusal_on_answerable": share(answerable, lambda r: r["refused"]),
        "citation_validity": share(records, lambda r: not r["invalid_citations"]),
        "answered_with_citation": share(answered, lambda r: r["cited_docs"]),
        "gold_citation_rate": share(answered, lambda r: r["gold_cited"]),
        "median_generation_ms": statistics.median(r["latency_ms"]["generation"] for r in records),
    }
    judged = [r["judge"]["supported"] for r in records if r.get("judge", {}).get("supported") is not None]
    if judged:
        metrics["faithfulness_judge"] = round(statistics.mean(1.0 if s else 0.0 for s in judged), 3)
        metrics["n_judged"] = len(judged)
    return metrics, records
