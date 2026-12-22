"""A semantic answer cache that cannot cross users, group sets, index versions or a change
of restrictions."""

from __future__ import annotations

import hashlib
import json
import threading

from docintel._vendor.rag.dense import Embedder
from docintel._vendor.rag.semcache import Hit, SemanticCache, SemanticStore
from docintel.contracts import Principal


def scope_of(principal: Principal, version: str, restrictions: str) -> str:
    """A cached answer is built from what one user could read in one version under one set
    of live restrictions."""
    payload = json.dumps([version, restrictions, sorted(principal.groups), principal.user_id])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ScopedAnswerCache:
    """`threshold` has no default: the vendored cache stays off until one is measured."""

    def __init__(self, embedder: Embedder, threshold: float) -> None:
        self._embedder = embedder
        self._threshold = threshold
        self._store = SemanticStore()
        self._lock = threading.Lock()  # the vendored cache is not thread-safe

    def lookup(
        self, question: str, principal: Principal, version: str, restrictions: str
    ) -> Hit | None:
        """`restrictions` is `IndexQueryService.restrictions_fingerprint()`."""
        with self._lock:
            return self._cache(principal, version, restrictions).lookup(question)

    def insert(
        self,
        question: str,
        principal: Principal,
        version: str,
        restrictions: str,
        answer: dict,
    ) -> bool:
        """Pass the fingerprint read before the query, and skip the insert if it has changed
        since: the answer may then belong to either set."""
        with self._lock:
            return self._cache(principal, version, restrictions).insert(question, answer)

    def _cache(self, principal: Principal, version: str, restrictions: str) -> SemanticCache:
        return SemanticCache(
            self._embedder,
            self._threshold,
            scope=scope_of(principal, version, restrictions),
            store=self._store,
        )
