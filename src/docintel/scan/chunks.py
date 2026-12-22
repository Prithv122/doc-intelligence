"""Chunk recovered text and say which part of the source each chunk came from."""

from __future__ import annotations

from dataclasses import replace

from docintel._vendor.rag.chunking import DEFAULT_MAX_CHARS, Chunk, chunk_heading
from docintel.contracts import Document, ScannedDocument


def chunk_scanned(
    scanned: ScannedDocument, document: Document, max_chars: int = DEFAULT_MAX_CHARS
) -> tuple[list[Chunk], dict[str, tuple[int, int]]]:
    """The chunks of one condition and, per chunk id, its [start, end) in `document.text`.

    A chunk made only of lines that matched no source line has span (-1, -1).
    """
    if scanned.condition == "markdown":
        chunks = chunk_heading(document, max_chars=max_chars)
        return chunks, {c.chunk_id: (c.start, c.end) for c in chunks}

    chunks = chunk_heading(replace(document, text=scanned.text), max_chars=max_chars)
    spans: dict[str, tuple[int, int]] = {}
    for chunk in chunks:
        sources = [
            line
            for line, (start, end) in zip(scanned.lines, scanned.line_offsets, strict=True)
            if start < chunk.end and end > chunk.start and line.source_start >= 0
        ]
        spans[chunk.chunk_id] = (
            (min(t.source_start for t in sources), max(t.source_end for t in sources))
            if sources
            else (-1, -1)
        )
    return chunks, spans
