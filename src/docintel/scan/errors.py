"""Character and word error rates against the text that was on the page."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance between two sequences of hashable items, one row at a time."""
    codes: dict = {}
    left = np.array([codes.setdefault(x, len(codes)) for x in a], dtype=np.int64)
    right = np.array([codes.setdefault(x, len(codes)) for x in b], dtype=np.int64)
    if len(left) > len(right):
        left, right = right, left
    columns = np.arange(len(right) + 1)
    row = columns.copy()
    for i, item in enumerate(left, 1):
        best = np.empty_like(row)
        best[0] = i
        best[1:] = np.minimum(row[:-1] + (right != item), row[1:] + 1)
        # Runs of insertions: row[j] = min over k <= j of best[k] + (j - k).
        row = np.minimum.accumulate(best - columns) + columns
    return int(row[-1])


def _rate(pairs: Iterable[tuple[Sequence, Sequence]]) -> float:
    edits = length = 0
    for reference, hypothesis in pairs:
        edits += edit_distance(reference, hypothesis)
        length += len(reference)
    if length:
        return edits / length
    return float("inf") if edits else 0.0


def cer(pairs: Iterable[tuple[str, str]]) -> float:
    """Micro-averaged character error rate over (reference, hypothesis) documents."""
    return _rate((" ".join(r.split()), " ".join(h.split())) for r, h in pairs)


def wer(pairs: Iterable[tuple[str, str]]) -> float:
    """Micro-averaged word error rate over (reference, hypothesis) documents."""
    return _rate((r.split(), h.split()) for r, h in pairs)
