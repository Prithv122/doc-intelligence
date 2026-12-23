"""The `QueryService` over versioned index directories."""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from docintel import index_format
from docintel._vendor.rag.dense import Embedder, l2_normalise
from docintel.acl import (
    RESTRICTIONS_FILE,
    RestrictionsError,
    RestrictionStore,
    allowed_mask,
    restriction_mask,
)
from docintel.contracts import Hit, IndexManifest, Principal, QueryResult

from .lexical import lexical_scores
from .ranking import ARMS, id_order, rank

log = logging.getLogger(__name__)


def embed_on_one_thread() -> None:
    """For a process that answers questions. A question is one short sentence: more threads
    save nothing, and on a busy machine each step waits for the slowest of them."""
    try:
        import torch
    except ImportError:  # the `embed` extra is optional
        return
    torch.set_num_threads(1)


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
        version: str | None = None,
    ) -> None:
        """`version` answers from that version instead of the live one, to check it first."""
        self._fixed_version = version
        self.index_dir = Path(index_dir)
        self._embedder_for = embedder_for
        self._cache_size = cache_size
        self._loaded: OrderedDict[str, _Version] = OrderedDict()
        self._lock = threading.Lock()
        self._loading: dict[str, threading.Lock] = {}
        self._restrictions = RestrictionStore(self.index_dir / RESTRICTIONS_FILE)
        self._encoding = threading.Lock()  # embedding models are not safe to share
        self._rule_names: dict[tuple, frozenset[str]] = {}

    def warm(self) -> None:
        """Load the live version and embed one text, so the first question does not wait."""
        version = self._version(self.current_version())
        with self._encoding:
            version.embedder.encode_query("warm-up")

    def query(
        self,
        question: str,
        principal: Principal,
        *,
        arm: str = "hybrid_score_weighted",
        k: int = 5,
        pin: str | None = None,
    ) -> QueryResult:
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {sorted(ARMS)}")
        if k <= 0:
            raise ValueError("k must be positive")
        version = self._version(self.current_version() if pin is None else pin)
        # Read after a load, which can be slow, so a cut made meanwhile applies. A broken
        # file refuses the query whoever is asking.
        restrictions = self._restrictions.snapshot()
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
                lexical_scores(index.bm25, question, eligible) if lexical else None,
                self._dense_scores(version, question, eligible) if dense else None,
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
        )

    def versions(self) -> list[IndexManifest]:
        return index_format.list_versions(self.index_dir)

    def current_version(self) -> str:
        return self._fixed_version or index_format.read_current(self.index_dir)

    def restrictions_fingerprint(self) -> str:
        """For keying cached answers. Changes when the live restrictions do."""
        return self._restrictions.snapshot().fingerprint

    def named_users(self) -> frozenset[str]:
        """Every user any version's rules or the restrictions name, casefolded. A new
        account must not take one of these names and with it the access, so a rule file that
        cannot be read stops registration instead of being passed over."""
        names = {u for r in self._restrictions.snapshot().rules.values() for u in r.allow_users}
        for path in index_format.rule_files(self.index_dir):
            try:
                stat = path.stat()
                key = (path, stat.st_mtime_ns, stat.st_size)
                if key not in self._rule_names:
                    self._rule_names[key] = frozenset(
                        user
                        for line in path.read_bytes().splitlines()
                        for user in json.loads(line)["allow_users"]
                    )
                names |= self._rule_names[key]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise RestrictionsError(f"cannot read the names in {path}") from exc
        return frozenset(name.casefold() for name in names)

    def _dense_scores(self, version: _Version, question: str, eligible: np.ndarray) -> np.ndarray:
        with self._encoding:
            vector = version.embedder.encode_query(question)
        dense = version.index.dense
        # Multiplying the eligible rows alone: over the whole matrix, the position of a row
        # can change the last bit of its score, and position depends on forbidden rows.
        scores = np.zeros(len(dense.chunk_ids), dtype=np.float32)
        scores[eligible] = dense.vectors[eligible] @ l2_normalise(
            np.asarray(vector, dtype=np.float32).reshape(-1)
        )
        return scores

    def _warn_unmatched(self, name: str, doc_ids: list[str]) -> None:
        try:
            listed = set(self._restrictions.snapshot().rules)
        except RestrictionsError:
            return  # the query that asked for this load is about to refuse
        unmatched = sorted(listed - set(doc_ids))
        if unmatched:
            log.warning(
                "version %s: %d restricted ids match no document in it: %s",
                name,
                len(unmatched),
                unmatched[:10],
            )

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
                    self._evict(keep=name)
                return version
            finally:
                with self._lock:
                    self._loading.pop(name, None)

    def _evict(self, keep: str) -> None:
        """Oldest use first, but not the live version: anyone could push it out by asking
        old ones in turn, and everyone else would wait for it to load again."""
        try:
            live = self.current_version()
        except index_format.IndexFormatError:
            live = None
        for name in [n for n in self._loaded if n not in (keep, live)]:
            if len(self._loaded) <= self._cache_size:
                break
            del self._loaded[name]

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
        doc_ids = [c.doc_id for c in index.chunks]
        self._warn_unmatched(name, doc_ids)
        index.bm25.weights = index.bm25.weights.tocsr()  # by row: see lexical_scores
        return _Version(
            index,
            embedder,
            id_order(ids),
            {c: i for i, c in enumerate(ids)},
            doc_ids,
        )
