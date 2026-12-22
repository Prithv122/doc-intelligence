"""Percentile bootstrap intervals that respect how the questions depend on each other.

Questions about the same document rise and fall together when that document is damaged, so
they are not independent draws. Resampling is by cluster: a cluster is a connected component
of questions that share any evidence document (a question citing two documents links them).

Every difference is paired: one set of cluster draws is applied to both sides. The one
exception is the comparison between extraction F1 and retrieval recall, which are measured on
different items and are bootstrapped independently.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

N_DRAWS = 10_000
SEED = 48
_LEVEL = (2.5, 97.5)
# Recall values such as 1/3 leave differences of 1e-17 that would otherwise "exclude zero".
_DECIMALS = 12

Counts = Mapping[str, tuple[int, int, int]]
"""Per document: true positives, false positives, false negatives."""


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def document_clusters(evidence_docs: Mapping[str, Iterable[str]]) -> dict[str, str]:
    """Map each question id to a cluster id (the smallest question id in its component)."""
    parent = {qid: qid for qid in evidence_docs}

    def root(qid: str) -> str:
        while parent[qid] != qid:
            parent[qid] = parent[parent[qid]]
            qid = parent[qid]
        return qid

    first_with: dict[str, str] = {}
    for qid, docs in evidence_docs.items():
        docs = set(docs)
        if not docs:
            raise ValueError(f"question {qid!r} has no evidence document")
        for doc in docs:
            a, b = root(qid), root(first_with.setdefault(doc, qid))
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {qid: root(qid) for qid in evidence_docs}


def mean_interval(
    values: Mapping[str, float],
    clusters: Mapping[str, str],
    *,
    n_draws: int = N_DRAWS,
    seed: int = SEED,
) -> Interval:
    """Mean over questions with a cluster bootstrap interval."""
    qids = _same_ids(clusters, values)
    return _mean(_vector(values, qids), qids, clusters, n_draws, seed)


def noise_band(
    values: Mapping[str, float],
    clusters: Mapping[str, str],
    *,
    alpha: float = 0.05,
    n_draws: int = N_DRAWS,
    seed: int = SEED,
) -> float:
    """How far below its own mean a resample of these questions falls with probability alpha."""
    qids = _same_ids(clusters, values)
    vector = _vector(values, qids)
    draws = _mean_draws(vector, qids, clusters, n_draws, seed)
    return max(0.0, round(float(vector.mean() - np.quantile(draws, alpha)), _DECIMALS))


def paired_diff(
    a: Mapping[str, float],
    b: Mapping[str, float],
    clusters: Mapping[str, str],
    *,
    n_draws: int = N_DRAWS,
    seed: int = SEED,
) -> Interval:
    """Mean of ``a - b`` per question."""
    qids = _same_ids(clusters, a, b)
    return _mean(_vector(a, qids) - _vector(b, qids), qids, clusters, n_draws, seed)


def diff_of_diffs(
    a: Mapping[str, float],
    b: Mapping[str, float],
    c: Mapping[str, float],
    d: Mapping[str, float],
    clusters: Mapping[str, str],
    *,
    n_draws: int = N_DRAWS,
    seed: int = SEED,
) -> Interval:
    """Mean of ``(a - b) - (c - d)`` per question."""
    qids = _same_ids(clusters, a, b, c, d)
    va, vb, vc, vd = (_vector(x, qids) for x in (a, b, c, d))
    return _mean((va - vb) - (vc - vd), qids, clusters, n_draws, seed)


def micro_f1(counts: Counts) -> float:
    matrix = _count_matrix(counts, sorted(counts))
    return float(_f1(matrix.sum(axis=0)))


def f1_interval(counts: Counts, *, n_draws: int = N_DRAWS, seed: int = SEED) -> Interval:
    """Micro F1 with a bootstrap over documents."""
    matrix = _count_matrix(counts, sorted(counts))
    draws = _weights(len(matrix), n_draws, np.random.default_rng(seed)) @ matrix
    return _interval(_f1(matrix.sum(axis=0)), _f1(draws))


def f1_diff(a: Counts, b: Counts, *, n_draws: int = N_DRAWS, seed: int = SEED) -> Interval:
    """Micro F1 of ``a`` minus ``b``: a difference of ratios of sums, paired over documents."""
    docs = _same_ids(a, b)
    ma, mb = _count_matrix(a, docs), _count_matrix(b, docs)
    weights = _weights(len(docs), n_draws, np.random.default_rng(seed))
    return _interval(
        _f1(ma.sum(axis=0)) - _f1(mb.sum(axis=0)), _f1(weights @ ma) - _f1(weights @ mb)
    )


def relative_drop_comparison(
    f1_before: Counts,
    f1_after: Counts,
    recall_before: Mapping[str, float],
    recall_after: Mapping[str, float],
    clusters: Mapping[str, str],
    *,
    n_draws: int = N_DRAWS,
    seed: int = SEED,
) -> Interval:
    """Relative micro F1 drop minus relative mean recall drop.

    A relative drop is ``(before - after) / before``. The two sides are bootstrapped from
    independent random streams: F1 over documents, recall over question clusters.
    """
    f1_rng, recall_rng = np.random.default_rng(seed).spawn(2)

    docs = _same_ids(f1_before, f1_after)
    mb, ma = _count_matrix(f1_before, docs), _count_matrix(f1_after, docs)
    weights = _weights(len(docs), n_draws, f1_rng)
    f1_point = _relative_drop(_f1(mb.sum(axis=0)), _f1(ma.sum(axis=0)))
    f1_draws = _relative_drop(_f1(weights @ mb), _f1(weights @ ma))

    qids = _same_ids(clusters, recall_before, recall_after)
    before, after = _vector(recall_before, qids), _vector(recall_after, qids)
    sums, sizes = _by_cluster(np.stack([before, after], axis=1), qids, clusters)
    weights = _weights(len(sizes), n_draws, recall_rng)
    means = (weights @ sums) / (weights @ sizes)[:, None]
    recall_point = _relative_drop(before.mean(), after.mean())
    recall_draws = _relative_drop(means[:, 0], means[:, 1])

    return _interval(f1_point - recall_point, f1_draws - recall_draws)


def _relative_drop(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    if np.any(before <= 0):
        raise ValueError("relative drop is undefined: the starting value is 0 (in some draw)")
    return (before - after) / before


def _f1(totals: np.ndarray) -> np.ndarray:
    tp, fp, fn = totals[..., 0], totals[..., 1], totals[..., 2]
    denominator = 2 * tp + fp + fn
    if np.any(denominator == 0):
        raise ValueError("micro F1 is undefined: nothing expected and nothing returned")
    return 2 * tp / denominator


def _count_matrix(counts: Counts, docs: list[str]) -> np.ndarray:
    if not docs:
        raise ValueError("no documents")
    matrix = np.array([counts[d] for d in docs], dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != 3 or not np.all(matrix >= 0):
        raise ValueError("each document needs non-negative (tp, fp, fn) counts")
    return matrix


def _same_ids(first: Mapping[str, object], *others: Mapping[str, object]) -> list[str]:
    if not first:
        raise ValueError("empty input")
    for other in others:
        if other.keys() != first.keys():
            odd = sorted(first.keys() ^ other.keys())[:5]
            raise ValueError(f"inputs cover different ids, for example {odd}")
    return sorted(first)


def _vector(values: Mapping[str, float], qids: list[str]) -> np.ndarray:
    vector = np.array([values[q] for q in qids], dtype=float)
    if not np.all(np.isfinite(vector)):
        raise ValueError("values must be finite numbers")
    return vector


def _by_cluster(
    values: np.ndarray, qids: list[str], clusters: Mapping[str, str]
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster sums of `values` (first axis follows `qids`) and cluster sizes."""
    _, index = np.unique([clusters[q] for q in qids], return_inverse=True)
    sizes = np.bincount(index).astype(float)
    sums = np.zeros((len(sizes), *values.shape[1:]))
    np.add.at(sums, index, values)
    return sums, sizes


def _weights(n: int, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """How often each of n items appears in each resample of size n."""
    return rng.multinomial(n, np.full(n, 1 / n), size=n_draws).astype(float)


def _mean(
    values: np.ndarray,
    qids: list[str],
    clusters: Mapping[str, str],
    n_draws: int,
    seed: int,
) -> Interval:
    return _interval(values.mean(), _mean_draws(values, qids, clusters, n_draws, seed))


def _mean_draws(
    values: np.ndarray,
    qids: list[str],
    clusters: Mapping[str, str],
    n_draws: int,
    seed: int,
) -> np.ndarray:
    sums, sizes = _by_cluster(values, qids, clusters)
    weights = _weights(len(sizes), n_draws, np.random.default_rng(seed))
    return (weights @ sums) / (weights @ sizes)


def _interval(estimate: float, draws: np.ndarray) -> Interval:
    low, high = np.percentile(draws, _LEVEL)
    # `+ 0.0` turns -0.0 into 0.0 so reports do not print a negative zero.
    return Interval(*(round(float(x), _DECIMALS) + 0.0 for x in (estimate, low, high)))
