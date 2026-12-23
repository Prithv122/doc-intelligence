import json
from dataclasses import replace
from pathlib import Path

import pytest

from docintel._vendor.rag.groundtruth import Evidence, Question
from docintel.acl.restrictions import Restriction
from docintel.contracts import ChunkACL, Hit, Principal, QueryResult
from docintel.evalx.gate import GateRecords
from docintel.evalx.nightly import GATED_ARMS, run_nightly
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

    def __init__(self, lost=(), leak=False, broken_arm=None):
        self.lost, self.leak, self.broken_arm = set(lost), leak, broken_arm

    def current_version(self):
        return "v2"

    def versions(self):
        return []

    def query(self, question, principal, *, arm=ARM, k=5, pin=None):
        halves = 0 if question in self.lost or question in ("q19", "q20") else 2
        if question in ("q17", "q18"):
            halves = min(halves, 1)
        if arm == self.broken_arm:
            halves = 0
        ids = [f"{question}#{h}" for h in range(halves)]
        if not principal.groups and not self.leak:
            ids = []
        hits = tuple(Hit(c, 1.0, question, "t", "u", (), "x") for c in ids)
        return QueryResult(principal.user_id, question, arm, k, "v2", hits, frozenset(ids))


def run(
    service, tmp_path, baseline=None, principals=(READER, OUTSIDER), arms=GATED_ARMS, withdrawn=()
):
    out = tmp_path / "nightly.json"
    if baseline is None:
        baseline = tmp_path / "baseline.json"
        one = GateRecords.load(FIXTURES / "baseline.json")
        GateRecords.save_all([replace(one, arm=arm) for arm in arms], baseline)
    code = run_nightly(
        service,
        READER,
        QUESTIONS,
        SPANS,
        baseline,
        out,
        principals=principals,
        acls=ACLS,
        restrictions={doc: Restriction() for doc in withdrawn},
    )
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_unchanged_recall_and_no_leak_passes(tmp_path):
    code, out = run(FakeService(), tmp_path)
    assert code == 0 and out["status"] == "pass"
    assert set(out["gates"]) == set(GATED_ARMS)
    assert all(g["delta"] == 0 and g["n"] == 20 for g in out["gates"].values())
    assert out["audit"]["passed"] and out["audit"]["checked"] == 2 * 20 * 4 * 2
    assert {c["arm"] for c in out["candidates"]} == set(GATED_ARMS)
    assert {c["index_version"] for c in out["candidates"]} == {"v2"}
    assert out["candidates"][0]["recall"]["q17"] == 0.5


def test_regression_exits_1(tmp_path):
    code, out = run(FakeService(lost=QIDS[:7]), tmp_path)
    assert code == 1 and out["status"] == "regression"
    assert not any(g["passed"] for g in out["gates"].values())


@pytest.mark.parametrize("arm", GATED_ARMS)
def test_one_broken_search_mode_fails_although_the_others_hold(tmp_path, arm):
    """Scrambled embeddings cost the combined search 1 point of recall on the real index."""
    code, out = run(FakeService(broken_arm=arm), tmp_path)
    assert code == 1 and out["status"] == "regression"
    assert [a for a, g in out["gates"].items() if not g["passed"]] == [arm]


def test_a_baseline_without_every_mode_is_not_a_pass(tmp_path):
    code, out = run(FakeService(), tmp_path, arms=GATED_ARMS[:1])
    assert code == 2 and "baseline" in out["error"]


def test_a_leak_fails_even_with_perfect_recall(tmp_path):
    code, out = run(FakeService(leak=True), tmp_path)
    assert code == 1 and out["status"] == "leak"
    assert all(g["passed"] for g in out["gates"].values()) and out["audit"]["candidate_leaks"] > 0


def test_a_leak_fails_even_when_recall_cannot_be_judged(tmp_path):
    code, out = run(FakeService(leak=True), tmp_path, baseline=tmp_path / "absent.json")
    assert code == 1 and out["status"] == "leak" and "absent.json" in out["error"]


def test_missing_baseline_is_could_not_evaluate(tmp_path):
    code, out = run(FakeService(), tmp_path, baseline=tmp_path / "absent.json")
    assert code == 2 and out["status"] == "error"
    assert all(len(c["recall"]) == 20 for c in out["candidates"])  # kept, so it can be accepted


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


def test_a_withdrawn_document_that_is_still_served_is_a_leak(tmp_path):
    code, out = run(FakeService(), tmp_path, withdrawn=["q01"])
    assert code == 1 and out["status"] == "leak"


def test_withdrawn_documents_are_not_a_recall_regression(tmp_path):
    gone = QIDS[:7]
    code, out = run(FakeService(lost=gone), tmp_path, withdrawn=gone)
    assert code == 0 and out["withdrawn_questions"] == gone
    assert all(g["n"] == 13 for g in out["gates"].values())
    assert all(len(c["recall"]) == 20 for c in out["candidates"])  # still fits a baseline


def test_nothing_left_to_score_is_not_a_pass(tmp_path):
    code, _ = run(FakeService(lost=QIDS), tmp_path, withdrawn=QIDS)
    assert code == 2
