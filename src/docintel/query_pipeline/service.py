"""The `QueryService` over versioned index directories."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from docintel import index_format
from docintel._vendor.rag.dense import Embedder
from docintel.acl import (
    RESTRICTIONS_FILE,
    RestrictionStore,
    allowed_mask,
    restriction_mask,
)
from docintel.contracts import Hit, IndexManifest, Principal, QueryResult

from .ranking import ARMS, id_order, rank


@dataclass(frozen=True)
class _Version:
    index: index_format.LoadedIndex
    embedder: Embedder
    tie_order: np.ndarray
    row: dict[str, int]
    doc_ids: list[str]


class IndexQueryService:
    """Loaded versions are kept in a small cache. Access masks are never cached: they are
    recomputed on every query from the caller's groups and the live restrictions, which
    apply to pinned versions too."""

    def __init__(
        self,
        index_dir: Path,
        embedder_for: Callable[[IndexManifest], Embedder],
        *,
        cache_size: int = 2,
    ) -> None:
        self.index_dir = Path(index_dir)
        self._embedder_for = embedder_for
        self._cache_size = cache_size
        self._loaded: OrderedDict[str, _Version] = OrderedDict()
        self._lock = threading.Lock()
        self._loading: dict[str, threading.Lock] = {}
        self._restrictions = RestrictionStore(self.index_dir / RESTRICTIONS_FILE)

    def query(
        self,
        question: str,
        principal: Principal,
        *,
        arm: str = "hybrid_score_weighted",
        k: int = 5,
        pin: str | None = None,
    ) -> QueryResult:
        started = time.perf_counter()
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {sorted(ARMS)}")
        if k <= 0:
            raise ValueError("k must be positive")
        # Read first, so a broken file refuses the query whoever is asking.
        restrictions = self._restrictions.snapshot()
        version = self._version(self.current_version() if pin is None else pin)
        index = version.index
        ids = index.bm25.chunk_ids

        eligible = np.flatnonzero(
            allowed_mask(principal, ids, index.acls)
            & restriction_mask(principal, version.doc_ids, restrictions.rules)
        )
        ranked: list[tuple[str, float]] = []
        candidates: frozenset[str] = frozenset()
        if eligible.size:
            lexical, dense = ARMS[arm]
            ranked, candidates = rank(
                arm,
                ids,
                version.tie_order,
                index.bm25.scores(question) if lexical else None,
                index.dense.scores_for_vector(version.embedder.encode_query(question))
                if dense
                else None,
                eligible,
                k,
            )
        hits = []
        for chunk_id, score in ranked:
            c = index.chunks[version.row[chunk_id]]
            hits.append(Hit(chunk_id, score, c.doc_id, c.title, c.url, c.heading_path, c.text))
        return QueryResult(
            user_id=principal.user_id,
            question=question,
            arm=arm,
            k=k,
            index_version=index.manifest.version,
            hits=tuple(hits),
            candidate_ids=candidates,
            latency_s=time.perf_counter() - started,
        )

    def versions(self) -> list[IndexManifest]:
        return index_format.list_versions(self.index_dir)

    def current_version(self) -> str:
        return index_format.read_current(self.index_dir)

    def restrictions_fingerprint(self) -> str:
        """For keying cached answers. Changes when the live restrictions do."""
        return self._restrictions.snapshot().fingerprint

    def _version(self, name: str) -> _Version:
        with self._lock:
            if name in self._loaded:
                self._loaded.move_to_end(name)
                return self._loaded[name]
            gate = self._loading.setdefault(name, threading.Lock())
        # One lock per version: a slow load holds up only those waiting for that version.
        with gate:
            try:
                with self._lock:
                    if name in self._loaded:
                        return self._loaded[name]
                version = self._load(name)
                with self._lock:
                    self._loaded[name] = version
                    while len(self._loaded) > self._cache_size:
                        self._loaded.popitem(last=False)
                return version
            finally:
                with self._lock:
                    self._loading.pop(name, None)

    def _load(self, name: str) -> _Version:
        index = index_format.load_index(self.index_dir, name)
        manifest = index.manifest
        embedder = self._embedder_for(manifest)
        if (embedder.name, embedder.dim) != (manifest.embed_model, manifest.embed_dim):
            raise ValueError(
                f"version {name!r} was built with {manifest.embed_model} "
                f"({manifest.embed_dim}), not {embedder.name} ({embedder.dim})"
            )
        ids = index.bm25.chunk_ids
        return _Version(
            index,
            embedder,
            id_order(ids),
            {c: i for i, c in enumerate(ids)},
            [c.doc_id for c in index.chunks],
        )
