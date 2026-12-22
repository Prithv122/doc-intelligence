"""The four retrieval arms over a set of eligible rows.

The caller decides who is eligible. Rows outside `eligible` are dropped before anything
is sorted, normalised or fused, so they cannot take a place in a pool. The scores passed in
must be worked out from the eligible rows alone (see `lexical.py`): dropping a row here
does not undo what it did to corpus statistics.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from docintel._vendor.rag.fuse import fuse

POOL = 50

ARMS = {
    "bm25": (True, False),
    "dense": (False, True),
    "hybrid": (True, True),
    "hybrid_score_weighted": (True, True),
}
"""arm -> (needs lexical scores, needs dense scores)."""

_FUSION = {
    "hybrid": ("rrf", None),
    # Lexical counts twice: the arm production-rag selected on its development questions.
    "hybrid_score_weighted": ("score", (2.0, 1.0)),
}


def id_order(chunk_ids: Sequence[str]) -> np.ndarray:
    """Position of each row in chunk id order, used to break ties the same way every time."""
    order = np.empty(len(chunk_ids), dtype=np.int64)
    order[sorted(range(len(chunk_ids)), key=chunk_ids.__getitem__)] = np.arange(len(chunk_ids))
    return order


def rank(
    arm: str,
    chunk_ids: Sequence[str],
    tie_order: np.ndarray,
    lexical: np.ndarray | None,
    dense: np.ndarray | None,
    eligible: np.ndarray,
    k: int,
) -> tuple[list[tuple[str, float]], frozenset[str]]:
    """Top `k` (chunk_id, score) pairs, and every chunk that entered a ranking."""
    pool = max(POOL, k)
    rankings: list[list[tuple[str, float]]] = []
    candidates: set[str] = set()

    def add(scores: np.ndarray, rows: np.ndarray) -> None:
        candidates.update(chunk_ids[i] for i in rows)
        top = rows[np.lexsort((tie_order[rows], -scores[rows]))[:pool]]
        rankings.append([(chunk_ids[i], float(scores[i])) for i in top])

    if lexical is not None:
        # A zero score means no shared term, which BM25 treats as not found at all.
        add(lexical, eligible[lexical[eligible] > 0.0])
    if dense is not None:
        add(dense, eligible)

    if arm in _FUSION:
        method, weights = _FUSION[arm]
        return fuse(rankings, method, k=k, weights=weights), frozenset(candidates)
    return rankings[0][:k], frozenset(candidates)
