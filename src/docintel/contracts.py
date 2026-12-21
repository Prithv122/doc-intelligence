"""Shapes shared by every component. No logic beyond validation, no heavy imports.

`index_pipeline` and `query_pipeline` are separate processes. The only things they share
are these dataclasses, the access rules in `acl/` and the on-disk layout in `index_format`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Document:
    """One source document. Field-for-field the shape 24-production-rag writes."""

    doc_id: str
    tool: str
    path: str
    title: str
    url: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Document:
        return cls(**{name: data[name] for name in cls.__dataclass_fields__})


# -- access control -------------------------------------------------------
@dataclass(frozen=True)
class Principal:
    """Who is asking. Groups come from the server-side store, never from a token."""

    user_id: str
    groups: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ChunkACL:
    """Who may read one chunk. Both allow lists empty means nobody (default deny)."""

    chunk_id: str
    allow_groups: frozenset[str] = frozenset()
    allow_users: frozenset[str] = frozenset()
    label: str = ""

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "allow_groups": sorted(self.allow_groups),
            "allow_users": sorted(self.allow_users),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ChunkACL:
        return cls(
            chunk_id=data["chunk_id"],
            allow_groups=frozenset(data["allow_groups"]),
            allow_users=frozenset(data["allow_users"]),
            label=data.get("label", ""),
        )


# -- index ----------------------------------------------------------------
@dataclass(frozen=True)
class IndexManifest:
    version: str
    embed_model: str
    embed_version: str
    embed_dim: int
    chunker: str
    n_chunks: int
    source_sha: str
    """sha256 over the ordered (doc_id, text) pairs the index was built from."""
    built_at: str
    files: dict[str, str] = field(default_factory=dict)
    """Relative path -> sha256 of every other file in the version directory."""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> IndexManifest:
        return cls(**data)


# -- retrieval ------------------------------------------------------------
@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
    doc_id: str
    title: str
    url: str
    heading_path: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class QueryResult:
    user_id: str
    question: str
    arm: str
    k: int
    index_version: str
    hits: tuple[Hit, ...]
    candidate_ids: frozenset[str]
    """Every chunk that entered any ranking step. The zero-leak test asserts on this set,
    not only on `hits`. It is for audits and must never be returned to a user."""
    latency_s: float = 0.0


class QueryService(Protocol):
    """What the API and the evaluation code need from the query pipeline."""

    def query(
        self,
        question: str,
        principal: Principal,
        *,
        arm: str = "hybrid_score_weighted",
        k: int = 5,
        pin: str | None = None,
    ) -> QueryResult: ...

    def versions(self) -> list[IndexManifest]: ...

    def current_version(self) -> str: ...


# -- scans ----------------------------------------------------------------
@dataclass(frozen=True)
class TextLine:
    """One line of page text and the source characters it was rendered from.

    `source_start`/`source_end` are offsets into the original `Document.text`. They come
    from the renderer, through page geometry, and never from matching the recognised text
    against the source: a garbled line still knows where it came from. -1 means the line
    could not be tied to a rendered line.
    """

    text: str
    page: int
    box: tuple[float, float, float, float]
    """x0, y0, x1, y1 in undegraded page pixels."""
    source_start: int = -1
    source_end: int = -1
    confidence: float = 1.0


@dataclass(frozen=True)
class ScannedDocument:
    """A document's text as recovered under one condition (see `CONDITIONS`)."""

    doc_id: str
    condition: str
    lines: tuple[TextLine, ...]
    text: str
    """Lines joined into paragraphs. This is what gets chunked, or shown to a model."""
    line_offsets: tuple[tuple[int, int], ...]
    """For each line, its [start, end) in `text`."""


CONDITIONS = ("markdown", "textlayer", "ocr_s0", "ocr_s1", "ocr_s2", "ocr_s3")
"""markdown: the original file. textlayer: the rendered page's exact characters without
markup (what a born-digital PDF gives). ocr_s0..s3: recognised from page images at rising
damage, s0 being an undamaged render."""


class PageReader(Protocol):
    """An OCR engine. Returns lines in reading order, boxes in the image's own pixels."""

    @property
    def name(self) -> str: ...

    def read(self, image: np.ndarray) -> Sequence[TextLine]: ...
