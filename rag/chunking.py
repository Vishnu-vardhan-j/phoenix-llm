"""Deterministic text chunking for the RAG ingestion pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    char_start: int
    char_end: int
    heading: str = ""


def split_paragraphs(text: str) -> list[tuple[int, str]]:
    """Return (absolute char offset, paragraph) pairs."""
    paragraphs: list[tuple[int, str]] = []
    offset = 0
    for block in re.split(r"\n\s*\n", text):
        start = text.find(block, offset)
        if start < 0:
            start = offset
        cleaned = re.sub(r"[ \t]+", " ", block).strip()
        if cleaned:
            paragraphs.append((start, cleaned))
        offset = max(offset, start + len(block))
    return paragraphs


def chunk_text(text: str, target_chars: int = 1600, overlap_chars: int = 200) -> list[Chunk]:
    if target_chars <= overlap_chars:
        raise ValueError("target_chars must be greater than overlap_chars")
    chunks: list[Chunk] = []
    buffer: list[str] = []
    start = 0
    end = 0
    for position, paragraph in split_paragraphs(text):
        if buffer and end - start + len(paragraph) > target_chars:
            content = "\n\n".join(buffer)
            chunks.append(Chunk(text=content, char_start=start, char_end=end))
            tail = content[-overlap_chars:] if overlap_chars else ""
            buffer = [tail, paragraph] if tail else [paragraph]
            start = end - len(tail) if tail else position
        else:
            if not buffer:
                start = position
            buffer.append(paragraph)
        end = position + len(paragraph)
    if buffer:
        chunks.append(Chunk(text="\n\n".join(buffer), char_start=start, char_end=end))
    return chunks
