"""The test split is scored once. This keeps the record that says so."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

PLAN = "EVAL_PLAN.md"
LEDGER = "results/test_runs.jsonl"
SCORES = ("results/scan_rows.json", "results/scan.json", "results/hypotheses.json")


class TestRunRefused(RuntimeError):
    """The test split may not be scored now."""

    __test__ = False  # not a test class, whatever its name suggests to pytest


class GitError(RuntimeError):
    pass


def run_git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            check=True,
            encoding="utf-8",
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GitError(f"git {' '.join(args)} failed: {getattr(exc, 'stderr', exc)}") from exc


def check_test_run(
    repo: Path,
    *,
    reason: str | None = None,
    git: Callable[..., str] = run_git,
) -> dict:
    """The entry a run would record, or `TestRunRefused`. Writes nothing."""
    repo = Path(repo)
    try:
        text = (repo / PLAN).read_text(encoding="utf-8")
        git(repo, "ls-files", "--error-unmatch", PLAN)
        if git(repo, "status", "--porcelain", "--", PLAN).strip():
            raise TestRunRefused(f"{PLAN} has uncommitted changes")
        commit = git(repo, "rev-parse", "HEAD").strip()
        # The ledger itself is excluded, or every rerun would look dirty.
        dirty = bool(git(repo, "status", "--porcelain", "--", ".", f":!{LEDGER}").strip())
        unsaved = git(repo, "status", "--porcelain", "--", *SCORES).strip()
    except (OSError, GitError) as exc:
        raise TestRunRefused(f"{PLAN} is missing or uncommitted: {exc}") from exc
    if "Status: DRAFT" in text:
        raise TestRunRefused(f"{PLAN} still says Status: DRAFT; freeze it by commit first")

    path = repo / LEDGER
    earlier = path.read_text(encoding="utf-8").strip() if path.exists() else ""
    reason = (reason or "").strip() or None
    if earlier and reason is None:
        raise TestRunRefused(
            f"the test split was already scored (see {LEDGER}); give a reason to score it again"
        )
    if earlier and unsaved:
        raise TestRunRefused("commit the earlier scores first; this run would overwrite them")
    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "dirty": dirty,
        "reason": reason,
    }


def claim_test_run(
    repo: Path,
    *,
    reason: str | None = None,
    git: Callable[..., str] = run_git,
) -> dict:
    """Record a test-split run, or raise `TestRunRefused`. Call before scoring anything.

    The entry is written before the run, so a run that crashes still counts and repeating it
    needs a reason too. `LEDGER` belongs in version control: without it a clean clone would
    believe the split had never been scored.
    """
    entry = check_test_run(repo, reason=reason, git=git)
    path = Path(repo) / LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry) + "\n")
    return entry
