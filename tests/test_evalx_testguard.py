import json
from pathlib import Path

import pytest

from docintel.evalx import testguard

REPO = Path(__file__).resolve().parents[1]


class FakeGit:
    def __init__(self, plan_status="", tree_status="", tracked=True, unsaved=""):
        self.unsaved = unsaved
        self.plan_status, self.tree_status, self.tracked = plan_status, tree_status, tracked

    def __call__(self, repo, *args):
        if args[0] == "ls-files":
            if not self.tracked:
                raise testguard.GitError("not tracked")
            return "EVAL_PLAN.md"
        if args[0] == "rev-parse":
            return "abc123\n"
        if "results/scan.json" in args:
            return self.unsaved
        return self.plan_status if args[-1] == "EVAL_PLAN.md" else self.tree_status


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "EVAL_PLAN.md").write_text("Status: FROZEN\n", encoding="utf-8")
    return tmp_path


def ledger(repo):
    path = repo / "results" / "test_runs.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_first_run_is_recorded(repo):
    entry = testguard.claim_test_run(repo, git=FakeGit())
    assert ledger(repo) == [entry]
    assert entry["commit"] == "abc123" and entry["dirty"] is False and entry["reason"] is None
    assert entry["timestamp"].endswith("+00:00")


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_second_run_without_a_reason_is_refused(repo, reason):
    testguard.claim_test_run(repo, git=FakeGit())
    with pytest.raises(testguard.TestRunRefused, match="already"):
        testguard.claim_test_run(repo, reason=reason, git=FakeGit())
    assert len(ledger(repo)) == 1


def test_second_run_with_a_reason_is_recorded(repo):
    testguard.claim_test_run(repo, git=FakeGit())
    testguard.claim_test_run(repo, reason="scorer bug", git=FakeGit(tree_status=" M x.py"))
    assert [e["reason"] for e in ledger(repo)] == [None, "scorer bug"]
    assert ledger(repo)[1]["dirty"] is True


@pytest.mark.parametrize(
    "git, match",
    [
        (FakeGit(plan_status=" M EVAL_PLAN.md"), "uncommitted"),
        (FakeGit(tracked=False), "uncommitted"),
    ],
)
def test_uncommitted_plan_is_refused_even_with_a_reason(repo, git, match):
    with pytest.raises(testguard.TestRunRefused, match=match):
        testguard.claim_test_run(repo, reason="please", git=git)
    assert not (repo / "results").exists()


def test_draft_or_missing_plan_is_refused(repo):
    (repo / "EVAL_PLAN.md").write_text("**Status: DRAFT until fixed**\n", encoding="utf-8")
    with pytest.raises(testguard.TestRunRefused, match="DRAFT"):
        testguard.claim_test_run(repo, git=FakeGit())
    (repo / "EVAL_PLAN.md").unlink()
    with pytest.raises(testguard.TestRunRefused):
        testguard.claim_test_run(repo, git=FakeGit())


def test_real_git_reads_this_repository():
    assert len(testguard.run_git(REPO, "rev-parse", "HEAD").strip()) == 40
    with pytest.raises(testguard.GitError):
        testguard.run_git(REPO, "ls-files", "--error-unmatch", "no-such-file")


def test_check_writes_nothing(repo):
    testguard.check_test_run(repo, git=FakeGit())
    assert not (repo / "results").exists()


def test_a_rerun_may_not_overwrite_uncommitted_scores(repo):
    unsaved = FakeGit(unsaved="?? results/scan.json")
    testguard.claim_test_run(repo, git=FakeGit())
    with pytest.raises(testguard.TestRunRefused, match="commit the earlier scores"):
        testguard.claim_test_run(repo, reason="scorer bug", git=unsaved)
    assert len(ledger(repo)) == 1


def test_uncommitted_scores_are_safe_even_if_the_ledger_is_lost(repo):
    with pytest.raises(testguard.TestRunRefused, match="commit the earlier scores"):
        testguard.check_test_run(repo, git=FakeGit(unsaved=" M results/scan.json"))
