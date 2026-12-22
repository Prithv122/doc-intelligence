import json
from pathlib import Path

import pytest

from docintel._vendor.rag.groundtruth import Evidence, Question
from docintel.contracts import ChunkACL, Hit, Principal, QueryResult
from docintel.evalx.nightly import run_nightly
from docintel.evalx.retrieval import ChunkSpan

FIXTURES = Path(__file__).parent / "fixtures" / "eval"
ARM = "hybrid_score_weighted"
# The same 20 questions as the baseline fixture.
QIDS = [f"q{i:02d}" for i in range(1, 21)]
QUESTIONS = [
    Question(qid=q, text=q, category="c", evidence=(Evidence(q, 0, 10, ""),)) for q in QIDS
]
SPANS = [ChunkSpan(f"{q}#{half}", q, 5 * half, 5 * half + 5) for q in QIDS for half in (0, 1)]
ACLS = {s.chunk_id: ChunkACL(s.chunk_id, frozenset({"staff"})) for s in SPANS}
READER = Principal("reader", frozenset({"staff"}))
OUTSIDER = Principal("outsider")


class FakeService:
    """Returns what the baseline fixture found, minus the questions in `lost`."""

    def __init__(self, lost=(), leak=False):
        self.lost, self.leak = set(lost), leak

    def current_version(self):
        return "v2"

    def versions(self):
        return []

    def query(self, question, principal, *, arm=ARM, k=5, pin=None):
        halves = 0 if question in self.lost or question in ("q19", "q20") else 2
        if question in ("q17", "q18"):
            halves = min(halves, 1)
        ids = [f"{question}#{h}" for h in range(halves)]
        if not principal.groups and not self.leak:
            ids = []
        hits = tuple(Hit(c, 1.0, question, "t", "u", (), "x") for c in ids)
        return QueryResult(principal.user_id, question, arm, k, "v2", hits, frozenset(ids))


def run(service, tmp_path, baseline=FIXTURES / "baseline.json", principals=(READER, OUTSIDER)):
    out = tmp_path / "nightly.json"
    code = run_nightly(
        service, READER, QUESTIONS, SPANS, baseline, out, principals=principals, acls=ACLS
    )
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_unchanged_recall_and_no_leak_passes(tmp_path):
    code, out = run(FakeService(), tmp_path)
    assert code == 0 and out["status"] == "pass"
    assert out["gate"]["delta"] == 0 and out["gate"]["n"] == 20
    assert out["audit"]["passed"] and out["audit"]["checked"] == 2 * 20 * 4 * 2
    assert out["candidate"]["index_version"] == "v2"
    assert out["candidate"]["recall"]["q17"] == 0.5


def test_regression_exits_1(tmp_path):
    code, out = run(FakeService(lost=QIDS[:7]), tmp_path)
    assert code == 1 and out["status"] == "regression" and not out["gate"]["passed"]


def test_a_leak_fails_even_with_perfect_recall(tmp_path):
    code, out = run(FakeService(leak=True), tmp_path)
    assert code == 1 and out["status"] == "leak"
    assert out["gate"]["passed"] and out["audit"]["candidate_leaks"] > 0


def test_a_leak_fails_even_when_recall_cannot_be_judged(tmp_path):
    code, out = run(FakeService(leak=True), tmp_path, baseline=tmp_path / "absent.json")
    assert code == 1 and out["status"] == "leak" and "absent.json" in out["error"]


def test_missing_baseline_is_could_not_evaluate(tmp_path):
    code, out = run(FakeService(), tmp_path, baseline=tmp_path / "absent.json")
    assert code == 2 and out["status"] == "error"
    assert len(out["candidate"]["recall"]) == 20  # kept, so it can be accepted


def test_an_audit_that_checked_nothing_is_not_a_pass(tmp_path):
    code, _ = run(FakeService(), tmp_path, principals=())
    assert code == 2


@pytest.mark.parametrize("failing", ["query", "current_version"])
def test_a_broken_service_is_could_not_evaluate(tmp_path, failing):
    service = FakeService()

    def boom(*args, **kwargs):
        raise RuntimeError("index unreadable")

    setattr(service, failing, boom)
    code, out = run(service, tmp_path)
    assert code == 2 and "index unreadable" in out["error"]
