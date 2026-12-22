"""Chunk recovered text and say which part of the source each chunk came from."""

from __future__ import annotations

from dataclasses import replace

from docintel._vendor.rag.chunking import (
    DEFAULT_MAX_CHARS,
    Block,
    Chunk,
    _pack,
    _split_paragraphs,
    chunk_heading,
)
from docintel.contracts import Document, ScannedDocument


def _chunk_plain(document: Document, max_chars: int) -> list[Chunk]:
    """Pack paragraphs with the same rules as `chunk_heading`, reading no markup.

    A page has no markup, so "# values.yaml" on it is a code comment. Parsed as markdown it
    would be taken for a heading and its whole paragraph would vanish from the index.
    """
    blocks = [
        Block("prose", raw.strip(), start + len(raw) - len(raw.lstrip()), start + len(raw), ())
        for raw, start in _split_paragraphs(document.text)
        if raw.strip()
    ]
    return _pack(
        document, blocks, max_chars=max_chars, overlap_chars=0, break_on_heading_change=True
    )


def chunk_scanned(
    scanned: ScannedDocument, document: Document, max_chars: int = DEFAULT_MAX_CHARS
) -> tuple[list[Chunk], dict[str, tuple[int, int]]]:
    """The chunks of one condition and, per chunk id, its [start, end) in `document.text`.

    A chunk made only of lines that matched no source line has span (-1, -1).
    """
    if scanned.condition == "markdown":
        chunks = chunk_heading(document, max_chars=max_chars)
        return chunks, {c.chunk_id: (c.start, c.end) for c in chunks}

    chunks = _chunk_plain(replace(document, text=scanned.text), max_chars)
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
