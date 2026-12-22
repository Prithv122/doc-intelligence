"""MEASUREMENT ONLY. The wrong design, kept to price the right one. Never serve this.

It ranks every chunk, takes the top `k`, and only then removes what the user may not read.
Forbidden text enters the ranking, and the user can receive fewer than `k` passages. The
service does not import this module; `tests/test_boundaries.py` enforces that.
"""

from __future__ import annotations

import numpy as np

from docintel._vendor.rag.dense import Embedder
from docintel.acl import allowed_mask
from docintel.contracts import Principal
from docintel.index_format import LoadedIndex

from .lexical import lexical_scores
from .ranking import ARMS, id_order, rank


def post_filter_query(
    index: LoadedIndex,
    embedder: Embedder,
    question: str,
    principal: Principal,
    *,
    arm: str = "hybrid_score_weighted",
    k: int = 5,
) -> tuple[str, ...]:
    """Chunk ids only, so the output cannot be mistaken for a `QueryResult`."""
    ids = index.bm25.chunk_ids
    lexical, dense = ARMS[arm]
    everything = np.arange(len(ids))  # statistics over every chunk, as this design would
    ranked, _ = rank(
        arm,
        ids,
        id_order(ids),
        lexical_scores(index.bm25, question, everything) if lexical else None,
        index.dense.scores_for_vector(embedder.encode_query(question)) if dense else None,
        everything,
        k,
    )
    readable = {ids[i] for i in np.flatnonzero(allowed_mask(principal, ids, index.acls))}
    return tuple(chunk_id for chunk_id, _ in ranked if chunk_id in readable)
