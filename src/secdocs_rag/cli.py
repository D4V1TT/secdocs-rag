"""Command-line interface: 'secdocs <command>'. Run 'secdocs --help' for the list

Typical order:
    secdocs download                      # fetch the pinned OWASP cheat sheets
    secdocs index --chunk-size 300        # chunk + embed, saved under data/index/
    secdocs ask "How should I store passwords?"
    secdocs eval-retrieval                # compare retrievers and chunk sizes
    secdocs eval-answers --judge          # measure absentation, citations, faithfulness
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import httpx

from secdocs_rag.config import Settings
from secdocs_rag.corpus import download_corpus
from secdocs_rag.embeddings import make_embedder
from secdocs_rag.evaluation import  evaluate_answers, evaluate_retrieval, load_questions
from secdocs_rag.index import  build_index, load_index
from secdocs_rag.llm import make_llm
from secdocs_rag.pipeline import RETRIEVERS, RAGPipeline, build_retriever

DEFAULT_QUESTIONS = Path("data/eval/questions.jsonl")


def default_overlap(chunk_size: int) -> int:
    return min(50, chunk_size // 4)


def cmd_download(args: argparse.Namespace, settings: Settings) -> None:
    dest = settings.corpus_dir
    if args.source_dir:
        # Offline alternative: copy from a local clone of OWASP/CheatSheetSeries.
        dest.mkdir(parents=True, exist_ok=True)
        files = list(Path(args.soure_dir).glob("*.md"))
        for path in files:
            shutil.copy(path, dest / path.name)
        print(f"Copied {len(files)} cheat sheets to {dest}")
        return
    download_corpus(dest)
    print(f"Downloaded {len(list(dest.glob("*.md")))} cheat sheets to {dest}")


def ensure_index(settings: Settings, chunk_size: int, need_embeddings: bool, rebuild: bool = False):
    out_dir = settings.index_dir(chunk_size)
    if not rebuild and (out_dir / "chunks.jsonl").exists():
        index = load_index(out_dir)
        if index.embeddings is not None or not need_embeddings:
            return index
        print(f"Index in {out_dir} has no embeddings; rebuilding with embeddings.")
    embedder = make_embedder(settings) if need_embeddings else None
    print(f"Building index (chunk size {chunk_size}) in {out_dir} ...")
    index = build_index(
        settings.corpus_dir, out_dir, chunk_size, default_overlap(chunk_size), embedder
    )
    print(f" {index.meta['chunks']} chunks from {index.meta['documents']} documents")
    return index


def cmd_index(args: argparse.Namespace, settings: Settings) -> None:
    ensure_index(settings, args.chunk_size, need_embeddings=not args.no_embeddings, rebuild=True)


def make_pipeline(settings: Settings, chunk_size: int, retriever_kind: str, k: int) -> RAGPipeline:
    needs_embeddings = retriever_kind != "bm25"
    index = ensure_index(settings, chunk_size, needs_embeddings)
    embedder = make_embedder(settings) if needs_embeddings else None
    retriever = build_retriever(index, retriever_kind, embedder)
    return RAGPipeline(retriever, make_llm(settings), k=k)


def cmd_ask(args: argparse.Namespace, settings: Settings) -> None:
    pipeline = make_pipeline(settings, args.chunk_size, args.retriever, args.k)
    answer = pipeline.ask(args.question)
    print(answer.text)
    print("\nSources")
    for source in answer.sources:
        marker = "*" if source.number in answer.cited else " "
        print(f" {marker}[{source.number}] {source.header} ({source.url})")
    print(f"\n(* = cited) timings: {answer.timings_ms}")


def cmd_eval_retrieval(args: argparse.Namespace, settings: Settings) -> None:
    questions = load_questions(args.questions)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    needs_embeddings = any(r != "bm25" for r in args.retrievers)
    embedder = make_embedder(settings) if needs_embeddings else None

    rows = []
    for chunk_size in args.chunk_sizes:
        index = ensure_index(settings, chunk_size, needs_embeddings)
        for kind in args.retrievers:
            retriever = build_retriever(index, kind, embedder)
            metrics, records = evaluate_retrieval(retriever, questions)
            rows.append({"retriever": kind, "chunk_size": chunk_size, **metrics})
            detail = out_dir / f"retrieval_{kind}_{chunk_size}.jsonl"
            with detail.open("w", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(record) + "\n")

    csv_path = out_dir / "retrieval_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\n| retriever | chunk_size | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['retriever']} | {r['chunk_size']} | {r['hit@1']:.3f} | {r['hit@3']:.3f} "
            f"| {r['hit@5']:.3f} | {r['hit@10']:.3f} | {r['mrr@10']:.3f} |"
        )
    print(f"\nSaved {csv_path} and per-question files in {out_dir}/")


def cmd_eval_answers(args: argparse.Namespace, settings: Settings) -> None:
    questions = load_questions(args.questions)
    pipeline = make_pipeline(settings, args.chunk_size, args.retriever, args.k)
    judge = make_llm(settings) if args.judge else None
    metrics, records = evaluate_answers(pipeline, questions, judge)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_slug = settings.llm_model.replace(":", "-").replace("/", "-")
    name = f"answers_{args.retriever}_{args.chunk_size}_{model_slug}"
    payload = {
        "config": {
            "retriever": args.retriever,
            "chunk_size": args.chunk_size,
            "k": args.k,
            "llm_model": settings.llm_model,
            "judge": bool(args.judge)
        },
        "metrics": metrics,
        "records": records
    }
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="secdocs", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download the pinned OWASP cheat sheets")
    p.add_argument("--source-dir", help="copy from a local cheatsheets/ folder instead")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("index", help="chunk the corpus and compute embeddings")
    p.add_argument("--chunk-size", type=int, default=300, help="max words per chunk")
    p.add_argument("--no-embeddings", action="store_true", help="BM25-only index")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question")
    p.add_argument("--chunk-size", type=int, default=300)
    p.add_argument("--retriever", choices=RETRIEVERS, default="hybrid")
    p.add_argument("--k", type=int, default=5, help="number of chunks given to the LLM")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval-retrieval", help="compare retrievers and chunk sizes")
    p.add_argument("--chunk-sizes", type=int, nargs="+", default=[100, 300, 600])
    p.add_argument("--retrievers", choices=RETRIEVERS, nargs="+", default=list(RETRIEVERS))
    p.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    p.add_argument("--out-dir", default="reports")
    p.set_defaults(func=cmd_eval_retrieval)

    p = sub.add_parser("eval-answers", help="evaluate generated answers")
    p.add_argument("--chunk-size", type=int, default=300)
    p.add_argument("--retriever", choices=RETRIEVERS, default="hybrid")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--judge", action="store_true", help="also run the LLM-as-judge check")
    p.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    p.add_argument("--out-dir", default="reports")
    p.set_defaults(func=cmd_eval_answers)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    try:
        args.func(args, settings)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Error: {error}")
    except httpx.ConnectError:
        sys.exit(
            f"Error: could not connect to the model backend ({settings.ollama_url} for Ollama). "
            "Is Ollama running? Start it with 'ollama serve', or set SECDOCS_LLM_PROVIDER "
            "SECDOCS_EMBED_PROVIDER to use an API."
        )
    except httpx.HTTPStatusError as error:
        sys.exit(f"Error from model backend: {error.response.status_code} {error.response.text[:300]}")


if __name__ == "__main__":
    main()