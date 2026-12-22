"""Documents or chunks in, one complete index version out."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from docintel import index_format
from docintel._vendor.rag.bm25 import BM25Index
from docintel._vendor.rag.chunking import CHUNKERS, USES_BREADCRUMB, Chunk, chunk_corpus
from docintel._vendor.rag.dense import DenseIndex, Embedder, l2_normalise
from docintel.contracts import ChunkACL, Document, IndexManifest

AclsFor = Callable[[Sequence[Chunk]], Mapping[str, ChunkACL]]


def text_key(text: str) -> str:
    """Key of `precomputed`: the sha256 of the exact text that gets embedded."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_index(
    documents: Sequence[Document],
    acls_for: AclsFor,
    embedder: Embedder,
    version: str,
    index_dir: Path,
    *,
    embed_version: str,
    chunker: str = "heading",
    make_current: bool = True,
    precomputed: Mapping[str, np.ndarray] | None = None,
) -> IndexManifest:
    """Chunks `documents` with a named strategy and indexes the chunks."""
    index_format.check_new_version(index_dir, version)
    return _build(
        chunk_corpus(documents, chunker),
        acls_for,
        embedder,
        version,
        index_dir,
        embed_version=embed_version,
        chunker=chunker,
        make_current=make_current,
        precomputed=precomputed,
        source=[(d.doc_id, d.text) for d in documents],
    )


def build_index_from_chunks(
    chunks: Sequence[Chunk],
    acls_for: AclsFor,
    embedder: Embedder,
    version: str,
    index_dir: Path,
    *,
    embed_version: str,
    chunker: str = "heading",
    make_current: bool = True,
    precomputed: Mapping[str, np.ndarray] | None = None,
) -> IndexManifest:
    """For callers that make their own chunks. `chunker` is recorded in the manifest, and
    `source_sha` covers the chunk texts since there are no documents."""
    index_format.check_new_version(index_dir, version)
    return _build(
        chunks,
        acls_for,
        embedder,
        version,
        index_dir,
        embed_version=embed_version,
        chunker=chunker,
        make_current=make_current,
        precomputed=precomputed,
        source=[(c.doc_id, c.text) for c in chunks],
    )


def _build(
    chunks: Sequence[Chunk],
    acls_for: AclsFor,
    embedder: Embedder,
    version: str,
    index_dir: Path,
    *,
    embed_version: str,
    chunker: str,
    make_current: bool,
    precomputed: Mapping[str, np.ndarray] | None,
    source: list[tuple[str, str]],
) -> IndexManifest:
    ids = [c.chunk_id for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate chunk ids: two documents share a doc_id")
    given = acls_for(chunks)
    rules = [given.get(cid, ChunkACL(cid)) for cid in ids]
    if any(rule.chunk_id != cid for rule, cid in zip(rules, ids, strict=True)):
        raise ValueError("an access rule is filed under another chunk's id")

    breadcrumb = chunker in CHUNKERS and USES_BREADCRUMB[chunker]
    texts = [c.embed_text(with_breadcrumb=breadcrumb) for c in chunks]
    return index_format.write_index(
        index_dir,
        version=version,
        chunks=chunks,
        acls=rules,
        bm25=BM25Index.build(ids, texts),
        dense=DenseIndex(
            ids, _vectors(texts, embedder, precomputed or {}), model_name=embedder.name
        ),
        embed_version=embed_version,
        chunker=chunker,
        source_sha=index_format.source_sha(source),
        make_current=make_current,
    )


def _vectors(
    texts: Sequence[str], embedder: Embedder, precomputed: Mapping[str, np.ndarray]
) -> np.ndarray:
    keys = [text_key(t) for t in texts]
    known = {key: precomputed[key] for key in keys if key in precomputed}
    missing = {key: text for key, text in zip(keys, texts, strict=True) if key not in known}
    if missing:
        fresh = embedder.encode_documents(list(missing.values()))
        known.update(zip(missing, fresh, strict=True))
    if any(np.shape(v) != (embedder.dim,) for v in known.values()):
        raise ValueError(f"every vector must have {embedder.dim} values, as {embedder.name} does")
    return l2_normalise(np.asarray([known[key] for key in keys], dtype=np.float32))
