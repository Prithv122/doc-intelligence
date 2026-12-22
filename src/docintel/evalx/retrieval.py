"""Gold chunks from source spans, and retrieval scores for one condition.

The rule is overlap only, in source coordinates: a chunk is gold for an evidence item when it
covers at least half of it, otherwise the single best-overlapping chunk is. The vendored
`gold_chunk_ids` also accepts a chunk that contains the quote verbatim. That clause is left
out here on purpose: recognised text is garbled by different amounts in each condition, so a
text match would fire in clean conditions and fail in damaged ones, and the definition of a
correct answer would change between the things being compared.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from docintel._vendor.rag.groundtruth import MIN_SPAN_OVERLAP, Evidence, Question
from docintel._vendor.rag.metrics import ndcg_at_k, recall_at_k
from docintel.contracts import Principal, QueryService
from docintel.evalx.stats import document_clusters


@dataclass(frozen=True)
class ChunkSpan:
    """Source characters one chunk was made from.

    A chunk built from several recognised lines has one entry per line, all with the same
    `chunk_id`; its span is their union. Entries with `start` -1 (a line that could not be
    placed) cover nothing.
    """

    chunk_id: str
    doc_id: str
    start: int
    end: int


def gold_for(
    question: Question,
    chunk_spans: Iterable[ChunkSpan],
    min_overlap: float = MIN_SPAN_OVERLAP,
) -> set[str]:
    """Gold chunk ids for a question. Empty when no chunk overlaps any of its evidence."""
    by_doc = _by_doc(chunk_spans)
    return set().union(*(_gold_for_item(e, by_doc, min_overlap) for e in question.evidence), set())


def score_condition(
    service: QueryService,
    principal: Principal,
    questions: Iterable[Question],
    spans: Iterable[ChunkSpan],
    arms: Sequence[str],
) -> list[dict]:
    """One row per answerable question and arm, all against one pinned index version.

    A question with no overlapping chunk at all scores 0 and is marked `unreachable`. An
    evidence item with none, in a question where other items have some, stays in the recall
    and nDCG denominators as a gold chunk that cannot be found, so damage that removes part
    of an answer never raises the score.
    """
    by_doc = _by_doc(spans)
    version = service.current_version()
    rows = []
    for question in questions:
        if not question.is_answerable:
            continue
        found = [_gold_for_item(e, by_doc, MIN_SPAN_OVERLAP) for e in question.evidence]
        unreachable = not any(found)
        gold = set().union(*found)
        gold |= {f"<lost evidence {i}>" for i, item in enumerate(found) if not item}
        for arm in arms:
            result = service.query(question.text, principal, arm=arm, k=10, pin=version)
            if result.index_version != version:
                raise ValueError(f"asked for index {version}, got {result.index_version}")
            ranked = [hit.chunk_id for hit in result.hits]
            rows.append(
                {
                    "qid": question.qid,
                    "arm": arm,
                    "recall@5": recall_at_k(ranked, gold, 5),
                    "recall@10": recall_at_k(ranked, gold, 10),
                    "ndcg@10": ndcg_at_k(ranked, gold, 10),
                    "unreachable": unreachable,
                    "index_version": version,
                }
            )
    return rows


def by_arm(rows: Iterable[dict], metric: str) -> dict[str, dict[str, float]]:
    """``{arm: {qid: value}}`` from score rows."""
    out: dict[str, dict[str, float]] = {}
    for row in rows:
        arm = out.setdefault(row["arm"], {})
        if row["qid"] in arm:
            raise ValueError(f"two rows for question {row['qid']!r} and arm {row['arm']!r}")
        arm[row["qid"]] = row[metric]
    return out


def clusters_for(questions: Iterable[Question]) -> dict[str, str]:
    """Bootstrap clusters for the answerable questions."""
    return document_clusters(
        {q.qid: [e.doc_id for e in q.evidence] for q in questions if q.is_answerable}
    )


_ByDoc = dict[str, dict[str, list[tuple[int, int]]]]


def _by_doc(spans: Iterable[ChunkSpan]) -> _ByDoc:
    out: _ByDoc = {}
    for span in spans:
        if span.start >= 0:
            out.setdefault(span.doc_id, {}).setdefault(span.chunk_id, []).append(
                (span.start, span.end)
            )
    return out


def _covered(intervals: list[tuple[int, int]], start: int, end: int) -> int:
    """Characters of [start, end) inside the union of `intervals`."""
    total, reached = 0, start
    for lo, hi in sorted(intervals):
        lo, hi = max(lo, reached), min(hi, end)
        if hi > lo:
            total += hi - lo
            reached = hi
    return total


def _gold_for_item(evidence: Evidence, by_doc: _ByDoc, min_overlap: float) -> set[str]:
    length = max(evidence.end - evidence.start, 1)
    shares = {
        chunk_id: _covered(intervals, evidence.start, evidence.end) / length
        for chunk_id, intervals in sorted(by_doc.get(evidence.doc_id, {}).items())
    }
    matched = {chunk_id for chunk_id, share in shares.items() if share >= min_overlap}
    if not matched and shares:
        best = max(shares, key=shares.__getitem__)
        if shares[best] > 0:
            matched.add(best)
    return matched
