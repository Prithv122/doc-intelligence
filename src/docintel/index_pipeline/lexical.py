"""The stored half of BM25: how much each term counts inside its own chunk, without IDF.

IDF depends on which chunks are searched, so it is worked out per query from the rows the
asker may read. A weight here depends on its own chunk's text and on nothing else.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

from docintel._vendor.rag.bm25 import K1, B, BM25Index, tokenize

AVGDL = 80.0
"""Rounded mean tokens per chunk of the shipped corpus. A constant on purpose: never
recompute it from data, or text a reader may not see would move their scores."""


def build_weights(chunk_ids: Sequence[str], texts: Sequence[str]) -> BM25Index:
    """The vendored container, for its layout on disk. Its own `scores` leaves IDF out."""
    if not chunk_ids:
        raise ValueError("cannot build an index over zero chunks")
    vocabulary: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    weights: list[float] = []
    for row, text in enumerate(texts):
        tokens = tokenize(text)
        norm = K1 * (1.0 - B + B * len(tokens) / AVGDL)
        for token, count in Counter(tokens).items():
            rows.append(row)
            cols.append(vocabulary.setdefault(token, len(vocabulary)))
            weights.append(count * (K1 + 1.0) / (count + norm))
    matrix = sp.csc_matrix(
        (np.asarray(weights, dtype=np.float32), (rows, cols)),
        shape=(len(chunk_ids), len(vocabulary)),
    )
    return BM25Index(chunk_ids, matrix, vocabulary)
