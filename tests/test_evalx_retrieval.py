import pytest

from docintel._vendor.rag.groundtruth import Evidence, Question
from docintel.contracts import Hit, Principal, QueryResult
from docintel.evalx import retrieval
from docintel.evalx.retrieval import ChunkSpan


def question(qid, *evidence):
    return Question(
        qid=qid,
        text=f"text {qid}",
        category="c",
        evidence=tuple(Evidence(doc, start, end, quote="answer") for doc, start, end in evidence),
    )


class FakeService:
    def __init__(self, rankings, version="v1"):
        self.rankings, self.version, self.calls = rankings, version, []

    def current_version(self):
        return self.version

    def versions(self):
        return []

    def query(self, question, principal, *, arm="hybrid_score_weighted", k=5, pin=None):
        self.calls.append((question, arm, k, pin))
        hits = tuple(
            Hit(cid, 1.0, "d", "t", "u", (), "x") for cid in self.rankings[(question, arm)][:k]
        )
        return QueryResult(
            principal.user_id, question, arm, k, pin or self.version, hits, frozenset()
        )


def test_gold_takes_chunks_covering_at_least_half_of_the_evidence():
    spans = [ChunkSpan("a", "d", 0, 50), ChunkSpan("b", "d", 50, 100), ChunkSpan("c", "x", 0, 99)]
    assert retrieval.gold_for(question("q", ("d", 0, 100)), spans) == {"a", "b"}
    assert retrieval.gold_for(question("q", ("d", 20, 60)), spans) == {"a"}


def test_gold_falls_back_to_the_best_overlapping_chunk():
    spans = [ChunkSpan("a", "d", 0, 30), ChunkSpan("b", "d", 30, 40)]
    assert retrieval.gold_for(question("q", ("d", 0, 100)), spans) == {"a"}


def test_gold_is_empty_without_any_overlap():
    spans = [ChunkSpan("a", "d", 0, 30), ChunkSpan("u", "d", -1, -1)]
    assert retrieval.gold_for(question("q", ("d", 30, 60)), spans) == set()


def test_quote_text_is_never_used():
    # ChunkSpan carries no text at all, so garbling cannot change the rule.
    assert not hasattr(ChunkSpan("a", "d", 0, 1), "text")


def test_a_chunk_span_is_the_union_of_its_line_spans():
    spans = [
        ChunkSpan("a", "d", 0, 30),
        ChunkSpan("a", "d", 10, 30),
        ChunkSpan("a", "d", 70, 90),
        ChunkSpan("b", "d", 30, 70),
    ]
    # a covers 50 of 100 characters once overlapping lines are counted once.
    assert retrieval.gold_for(question("q", ("d", 0, 100)), spans, min_overlap=0.5) == {"a"}
    assert retrieval.gold_for(question("q", ("d", 0, 100)), spans, min_overlap=0.51) == {"a"}
    assert retrieval.gold_for(question("q", ("d", 0, 100)), spans, min_overlap=0.4) == {"a", "b"}


def test_score_condition_scores_pins_and_marks_unreachable():
    spans = [ChunkSpan("a", "d", 0, 10), ChunkSpan("b", "d", 10, 20)]
    questions = [
        question("q1", ("d", 0, 10)),
        question("q2", ("gone", 0, 10)),
        question("q3"),
    ]
    order = ["z0", "z1", "z2", "z3", "z4", "a"]
    service = FakeService({("text q1", "bm25"): order, ("text q2", "bm25"): order})
    rows = retrieval.score_condition(service, Principal("u"), questions, spans, ["bm25"])
    assert [r["qid"] for r in rows] == ["q1", "q2"]
    assert rows[0]["recall@5"] == 0.0 and rows[0]["recall@10"] == 1.0
    assert 0 < rows[0]["ndcg@10"] < 1 and not rows[0]["unreachable"]
    assert rows[0]["index_version"] == "v1"
    assert rows[1]["unreachable"]
    assert rows[1]["recall@5"] == rows[1]["recall@10"] == rows[1]["ndcg@10"] == 0.0
    assert all(call[2:] == (10, "v1") for call in service.calls)


def test_a_lost_evidence_item_still_counts_in_the_denominator():
    spans = [ChunkSpan("a", "d", 0, 10)]
    service = FakeService({("text q", "dense"): ["a"]})
    rows = retrieval.score_condition(
        service,
        Principal("u"),
        [question("q", ("d", 0, 10), ("lost", 0, 10))],
        spans,
        ["dense"],
    )
    assert rows[0]["recall@5"] == 0.5 and not rows[0]["unreachable"]


def test_by_arm_and_clusters():
    rows = [
        {"qid": "q1", "arm": "bm25", "recall@5": 1.0},
        {"qid": "q1", "arm": "dense", "recall@5": 0.0},
    ]
    assert retrieval.by_arm(rows, "recall@5") == {"bm25": {"q1": 1.0}, "dense": {"q1": 0.0}}
    with pytest.raises(ValueError):
        retrieval.by_arm(rows + rows[:1], "recall@5")
    qs = [question("q1", ("d", 0, 1)), question("q2", ("d", 5, 6)), question("q3")]
    assert retrieval.clusters_for(qs) == {"q1": "q1", "q2": "q1"}
