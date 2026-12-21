"""Evaluation questions and the rule that turns an evidence span into gold chunks.

Cut down from production-rag's `groundtruth.py`: the question-writing and screening half
is not needed here.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .chunking import Chunk

QUESTIONS_PATH = Path("eval/questions.jsonl")

#: Minimum share of an evidence span a chunk must cover to count as gold.
#: Below this, a chunk that merely clips the edge of the answer would be scored
#: as a hit -- inflating every arm equally, but inflating them.
MIN_SPAN_OVERLAP = 0.5


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Evidence:
    """A character span in one document that answers a question."""

    doc_id: str
    start: int
    end: int
    quote: str
    """Verbatim text of the span, kept so the label can be re-verified after a
    re-ingest: if the quote no longer matches, the offsets moved and the label
    is stale rather than quietly wrong."""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Question:
    """One evaluation question."""

    qid: str
    text: str
    category: str
    evidence: tuple[Evidence, ...] = ()
    tools: tuple[str, ...] = ()
    source: str = ""
    """`llm:<model>` or `hand`."""

    verified: str = "unverified"
    """`unverified`, `accepted`, `edited` or `rejected`."""

    verifier: str = ""
    notes: str = ""
    proposed_category: str = ""
    """What the generating model claimed. Kept so the disagreement rate between
    the model's self-label and the computed category can be reported."""

    def as_dict(self) -> dict:
        data = asdict(self)
        data["evidence"] = [e.as_dict() for e in self.evidence]
        data["tools"] = list(self.tools)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Question:
        return cls(
            **{
                **data,
                "evidence": tuple(Evidence(**e) for e in data.get("evidence", ())),
                "tools": tuple(data.get("tools", ())),
            }
        )

    @property
    def is_answerable(self) -> bool:
        return bool(self.evidence)


def save_questions(questions: Sequence[Question], path: Path = QUESTIONS_PATH) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for question in questions:
            handle.write(json.dumps(question.as_dict(), ensure_ascii=False) + "\n")
    return len(questions)


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    with Path(path).open(encoding="utf-8") as handle:
        return [Question.from_dict(json.loads(line)) for line in handle if line.strip()]


# ---------------------------------------------------------------------------
# Spans -> gold chunks, per strategy
# ---------------------------------------------------------------------------
def index_chunks_by_doc(chunks: Iterable[Chunk]) -> dict[str, list[Chunk]]:
    by_doc: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc_id, []).append(chunk)
    return by_doc


def gold_chunk_ids(
    question: Question,
    by_doc: dict[str, list[Chunk]],
    *,
    min_overlap: float = MIN_SPAN_OVERLAP,
) -> set[str]:
    """Chunks of one strategy that carry this question's evidence.

    A chunk qualifies if it covers at least `min_overlap` of the evidence span,
    **or** if it contains the quote verbatim. The second rule is not redundant:
    a strategy whose chunk boundaries fall inside the span can leave every chunk
    below the overlap threshold while one of them still contains the entire
    answer sentence. Falling back to the single best-overlapping chunk when
    neither rule fires keeps a question from silently becoming unscoreable --
    which would drop it from that strategy's mean and make the strategies
    incomparable again.
    """
    gold: set[str] = set()
    for evidence in question.evidence:
        candidates = by_doc.get(evidence.doc_id, [])
        span = max(evidence.end - evidence.start, 1)
        # The fallback is decided per evidence item, not per question: a
        # cross-tool question with two spans in the same document must still get
        # a gold chunk for its *second* span, and checking `gold` globally would
        # let the first span's match suppress it.
        matched: set[str] = set()
        best: tuple[float, str] | None = None
        for chunk in candidates:
            overlap = min(chunk.end, evidence.end) - max(chunk.start, evidence.start)
            share = overlap / span
            if share >= min_overlap or (evidence.quote and evidence.quote in chunk.text):
                matched.add(chunk.chunk_id)
            if best is None or share > best[0]:
                best = (share, chunk.chunk_id)
        if not matched and best is not None and best[0] > 0:
            matched.add(best[1])
        gold |= matched
    return gold
