"""Setting-name precision, recall and F1 against the hand labels, counted per document.

Rules, fixed before any run:

* A name counts once per document, after resolving aliases through the oracle.
* A failed extraction (invalid, unparseable, truncated) is an empty prediction.
* A row with no answer at all (provider error) is not scored: the run is refused, so an
  outage cannot turn into a low number.
* Nothing expected and nothing predicted contributes no counts.
* A name the labeller saw documented but the binary does not have is neither right nor wrong.
* A name the oracle does not know is a false positive. It is `garbled` if within edit
  distance 2 of a setting this document documents, otherwise `hallucinated`.
* `in_source` counts the `evidence` quotes found, whitespace aside, in the ORIGINAL
  document. Default quotes are left out: many are a table cell such as `false`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

from docintel._vendor.extract.extract import NO_ANSWER
from docintel._vendor.extract.schema import normalise_whitespace
from docintel._vendor.extract.score import FAILED, Oracle

GARBLE_DISTANCE = 2


@dataclass(frozen=True)
class DocumentCounts:
    doc_id: str
    tp: int
    fp: int
    fn: int
    hallucinated: int
    garbled: int
    quoted: int
    in_source: int
    failed: bool


@dataclass(frozen=True)
class Scores:
    """None where the ratio has nothing under it."""

    precision: float | None
    recall: float | None
    f1: float | None


def _ratio(top: int, bottom: int) -> float | None:
    return top / bottom if bottom else None


def micro_scores(counts: Iterable[DocumentCounts]) -> Scores:
    """Micro average. Takes any multiset of documents, so a bootstrap can pass a resample."""
    counts = list(counts)
    tp, fp, fn = (sum(getattr(c, name) for c in counts) for name in ("tp", "fp", "fn"))
    return Scores(_ratio(tp, tp + fp), _ratio(tp, tp + fn), _ratio(2 * tp, 2 * tp + fp + fn))


@dataclass(frozen=True)
class ConditionScore:
    condition: str
    documents: dict[str, DocumentCounts]
    unlabelled: tuple[str, ...]
    """Rows for documents with no hand label. Not scored."""

    def total(self, name: str) -> int:
        return sum(getattr(c, name) for c in self.documents.values())

    @property
    def scores(self) -> Scores:
        return micro_scores(self.documents.values())

    @property
    def evidence_in_source(self) -> float | None:
        return _ratio(self.total("in_source"), self.total("quoted"))

    def to_dict(self) -> dict:
        return {
            "condition": self.condition,
            **asdict(self.scores),
            "evidence_in_source": self.evidence_in_source,
            "hallucinated": self.total("hallucinated"),
            "garbled": self.total("garbled"),
            "failed": self.total("failed"),
            "documents": [asdict(c) for c in self.documents.values()],
            "unlabelled": list(self.unlabelled),
        }


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def _score_document(
    row: dict,
    labelled: Sequence[str],
    absent: Sequence[str],
    oracle: Oracle,
    original: str,
) -> DocumentCounts:
    def resolve(name: str) -> str:
        return oracle.resolve(name) or name.strip().lower()

    expected = {resolve(n) for n in labelled}
    settings = row["settings"]
    ignored = {n.lower() for n in absent}
    predicted = {resolve(s["name"]) for s in settings} - ignored
    unknown = {n for n in predicted if oracle.resolve(n) is None}
    # Every spelling of what the document documents, aliases included.
    spellings = [label for label, name in oracle.canonical.items() if name in expected]
    garbled = sum(any(edit_distance(n, s) <= GARBLE_DISTANCE for s in spellings) for n in unknown)
    source = normalise_whitespace(original)
    return DocumentCounts(
        doc_id=row["doc_id"],
        tp=len(predicted & expected),
        fp=len(predicted - expected),
        fn=len(expected - predicted),
        hallucinated=len(unknown) - garbled,
        garbled=garbled,
        quoted=len(settings),
        in_source=sum(normalise_whitespace(s["evidence"]) in source for s in settings),
        failed=row["outcome"] in FAILED,
    )


def score_condition(
    rows: Sequence[dict],
    hand_labels: Mapping[str, Sequence[str]],
    oracle: Oracle,
    originals: Mapping[str, str],
    absent_labels: Mapping[str, Sequence[str]] | None = None,
) -> ConditionScore:
    """Score one condition's rows. Every labelled document must have exactly one answered row."""
    conditions = {r["condition"] for r in rows}
    if len(conditions) != 1:
        raise ValueError(f"expected rows from one condition, got {sorted(conditions)}")
    by_doc = {r["doc_id"]: r for r in rows}
    if len(by_doc) != len(rows):
        raise ValueError("more than one row for a document")
    missing = sorted(set(hand_labels) - set(by_doc))
    if missing:
        raise ValueError(f"labelled documents without a row: {missing}")
    unanswered = sorted(d for d in hand_labels if by_doc[d]["outcome"] in NO_ANSWER)
    if unanswered:
        raise ValueError(f"no answer for {unanswered}; rerun before scoring")
    absent_labels = absent_labels or {}
    return ConditionScore(
        condition=conditions.pop(),
        # Sorted, so two conditions line up document for document in a paired bootstrap.
        documents={
            d: _score_document(
                by_doc[d], hand_labels[d], absent_labels.get(d, ()), oracle, originals[d]
            )
            for d in sorted(hand_labels)
        },
        unlabelled=tuple(sorted(set(by_doc) - set(hand_labels))),
    )
