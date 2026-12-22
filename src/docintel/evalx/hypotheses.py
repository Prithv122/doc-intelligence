"""H1 to H4 of EVAL_PLAN section 5, decided from intervals and nothing else."""

from __future__ import annotations

from collections.abc import Mapping

from docintel.evalx import stats

ARM = "hybrid_score_weighted"
H1_MIN_EFFECT = 0.05
_TOLERANCE = 1e-12

Recall = Mapping[str, Mapping[str, Mapping[str, float]]]
"""``recall@5[condition][arm][qid]``."""

RULES = {
    "H1": "recall@5 markdown - ocr_s2: interval excludes 0 and estimate >= 0.05",
    "H2": "(markdown - textlayer) - (textlayer - ocr_s0) > 0, interval excludes 0",
    "H3": "(bm25 drop) - (dense drop), textlayer to ocr_s2, > 0, interval excludes 0",
    "H4": "relative F1 drop - relative recall@5 drop, markdown to ocr_s2, > 0, "
    "interval excludes 0 (independent bootstraps)",
}


def decide(recall: Recall, clusters: Mapping[str, str], f1_counts) -> list[dict]:
    """All four decisions. `f1_counts` is ``{condition: {doc_id: (tp, fp, fn)}}``."""
    return [*decide_retrieval(recall, clusters), decide_h4(recall, clusters, f1_counts)]


def decide_retrieval(recall: Recall, clusters: Mapping[str, str]) -> list[dict]:
    """H1 to H3, which need no extraction results."""

    def at(condition: str, arm: str = ARM) -> Mapping[str, float]:
        return recall[condition][arm]

    h1 = stats.paired_diff(at("markdown"), at("ocr_s2"), clusters)
    h2 = stats.diff_of_diffs(
        at("markdown"), at("textlayer"), at("textlayer"), at("ocr_s0"), clusters
    )
    h3 = stats.diff_of_diffs(
        at("textlayer", "bm25"),
        at("ocr_s2", "bm25"),
        at("textlayer", "dense"),
        at("ocr_s2", "dense"),
        clusters,
    )
    return [
        _decision("H1", h1, h1.excludes_zero and h1.estimate >= H1_MIN_EFFECT - _TOLERANCE),
        _decision("H2", h2, h2.low > 0),
        _decision("H3", h3, h3.low > 0),
    ]


def decide_h4(recall: Recall, clusters: Mapping[str, str], f1_counts) -> dict:
    h4 = stats.relative_drop_comparison(
        f1_counts["markdown"],
        f1_counts["ocr_s2"],
        recall["markdown"][ARM],
        recall["ocr_s2"][ARM],
        clusters,
    )
    return _decision("H4", h4, h4.low > 0)


def _decision(name: str, interval: stats.Interval, supported: bool) -> dict:
    return {
        "id": name,
        "estimate": interval.estimate,
        "low": interval.low,
        "high": interval.high,
        "supported": bool(supported),
        "rule": RULES[name],
    }
