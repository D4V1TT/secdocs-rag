"""Build, save and load an index: the chunks plus their embeddings.

On disk, one folder per chunk size:

    data/index/chunks_300/
        chunks.jsonl      one JSON object per chunk
        embeddings.npy    float32 matrix, one row per chunk (missing if built without)
        meta.json         chunk settings, embedding model, corpus commit

Embedding whole corpus takes a few minutes, so we do it once and reuse it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from secdocs_rag.chunking import Chunk, chunk_corpus
from secdocs_rag.corpus import CORPUS_COMMIT, load_documents
from secdocs_rag.embeddings import Embedder


@dataclass
class Index:
    chunks: list[Chunk]
    embeddings: np.ndarray | None
    meta: dict


def build_index(
    corpus_dir: Path,
    out_dir: Path,
    chunk_size: int,
    overlap: int,
    embedder: Embedder | None,
) -> Index:
    documents = load_documents(corpus_dir)
    chunks = chunk_corpus(documents, chunk_size, overlap)
    embeddings = embedder.embed_documents([c.search_text for c in chunks]) if embedder else None
    meta = {
        "corpus_commit": CORPUS_COMMIT,
        "documents": len(documents),
        "chunks": len(chunks),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "embed_model": embedder.model if embedder else None,
    }
    index = Index(chunks, embeddings, meta)
    save_index(index, out_dir)
    return index


def save_index(index: Index, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for chunk in index.chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    if index.embeddings is not None:
        np.save(out_dir / "embeddings.npy", index.embeddings)
    (out_dir / "meta.json").write_text(json.dumps(index.meta, indent=2), encoding="utf-8")


def load_index(out_dir: Path) -> Index:
    chunks_path = out_dir / "chunks.jsonl"
    if not chunks_path.exists():
        raise FileNotFoundError(f"No index in{out_dir}. Run 'secdocs index' first")
    with chunks_path.open(encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(line)) for line in f]
    embeddings_path = out_dir / "embeddings.npy"
    embeddings = np.load(embeddings_path) if embeddings_path.exists() else None
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    return Index(chunks, embeddings, meta)