"""Split documents into chunks small enough to retrieve precisely and fit in a prompt.

Strategy, in three steps:

1. Split each document into sections at its markdown headings, remembering the heading
   path (e.g. "Password Storage Cheat Sheet > Password Hashing Algorithms > bcrypt").
2. Split each section into blocks: paragraphs, list groups, or whole fenced code blocks
   (a code block is never cut in half).
3. Pack blocks into chunks of at most 'max_words' words. Consecutive chunks share up
   to 'overlap_words' words of trailing blocks, so a fact near a boundary appears in
   both chunks.

Word counts are a cheap stand-in for tokens (roughly 1 word ~ 1.3 tokens in English).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from secdocs_rag.corpus import Document

_HEADING = re.compile(r"^(#{1,6})\s+(.*)")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str # "<doc_id>#<number>", unique across the corpus
    doc_id: str
    title: str
    section: str # heading path below the title."" for text before the first heading
    text: str
    url: str

    @property
    def header(self) -> str:
        """Short description of where the chunk comes from, shown to the LLM."""
        return f"{self.title} > {self.section}" if self.section else self.title

    @property
    def search_text(self) -> str:
        """Text used for retrieval: the header is included so a chunk about 'bcrypt'
        under 'password Storage' can be found by a query that only says 'passwords'."""
        return f"{self.header}\n\n{self.text}"


def split_sections(doc: Document) -> list[tuple[str, str]]:
    """Return ``(heading_path, body)`` pairs. Headings inside code fences are ignored"""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[str, str]] = [] # (level, heading text) of the current path
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            # Level-1 heading is the document title; keep only the path below it.
            path = " > ".join(h for level, h in stack if int(level) > 1)
            sections.append((path, text))
        body.clear()

    for line in doc.text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and int(stack[-1][0]) >= level:
                stack.pop()
            stack.append((str(level), match.group(2).strip()))
        else:
            body.append(line)
    flush()
    return sections


def split_blocks(text: str) -> list[str]:
    """Split section text at blank lines, keeping fenced code blocks whole"""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False

    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)

    if current:
        blocks.append("\n".join(current))

    return blocks


def _word_count(text: str) -> int:
    return len(text.split())


def _split_long_block(block: str, max_words: int) -> list[str]:
    """Last resort for a single block longer than ``max words``: cut it by words. """
    words = block.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def pack_blocks(blocks: list[str], max_words: int, overlap_words: int) -> list[str]:
    """Greedily pack blocks into chunks of at most ``max_words`` words, with overlap"""
    pieces: list[str] = []
    for block in blocks:
        if _word_count(block) > max_words:
            pieces.extend(_split_long_block(block, max_words))
        else:
            pieces.append(block)

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for piece in pieces:
        n = _word_count(piece)
        if current and current_words + n > max_words:
            chunks.append("\n\n".join(current))
            # Start the next chunk with the trailing pieces that fit in the overlap budget
            tail: list[str] = []
            tail_words = 0
            for prev in reversed(current):
                w = _word_count(prev)
                if tail_words + w > overlap_words or tail_words + w + n > max_words:
                    break
                tail.insert(0, prev)
                tail_words += w
            current, current_words = tail, tail_words
        current.append(piece)
        current_words += n

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def chunk_document(doc: Document, max_words: int = 300, overlap_words: int = 50) -> list[Chunk]:
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")

    chunks: list[Chunk] = []

    for section, body in split_sections(doc):
        for text in pack_blocks(split_blocks(body), max_words, overlap_words):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{len(chunks)}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=section,
                    text=text,
                    url=doc.url,
                )
            )
    return chunks


def chunk_corpus(
        documents: list[Document], max_words: int = 300, overlap_words: int = 50
) -> list[Chunk]:
    return [c for doc in documents for c in chunk_document(doc, max_words, overlap_words)]