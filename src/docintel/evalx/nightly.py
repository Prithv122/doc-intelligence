"""The nightly check: no leaks, and no worse recall than the stored baseline.

Exit codes: 0 pass, 1 a leak or a recall regression, 2 it could not be evaluated. A leak is
checked first and reported as 1 even if the recall half then fails to run.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from docintel._vendor.rag.groundtruth import Question
from docintel.contracts import ChunkACL, Principal, QueryService
from docintel.evalx.gate import GateRecords, regression_gate
from docintel.evalx.retrieval import ChunkSpan, by_arm, clusters_for, score_condition

EXIT_PASS, EXIT_FAIL, EXIT_ERROR = 0, 1, 2
AUDIT_ARMS = ("bm25", "dense", "hybrid", "hybrid_score_weighted")
AUDIT_KS = (5, 10)
FIRST_ARM, FIRST_K = "hybrid_score_weighted", 5


def run_nightly(
    service: QueryService,
    principal: Principal,
    questions: Sequence[Question],
    spans: Sequence[ChunkSpan],
    baseline_path: Path,
    out_path: Path,
    *,
    principals: Sequence[Principal],
    acls: Mapping[str, ChunkACL],
) -> int:
    """Audit every user in `principals`, then score as `principal` against the baseline.

    `principal` should be allowed to read all the evidence, or recall measures permissions.
    Everything found is written to `out_path`, including the candidate records, which can be
    copied over the baseline once a change has been accepted.
    """
    report: dict = {}
    leaked = False
    try:
        # Imported here so the rest of the evaluation code works without the ACL package.
        from docintel.acl.audit import audit

        found = audit(
            service,
            principals,
            [q.text for q in questions],
            acls,
            AUDIT_ARMS,
            AUDIT_KS,
            pin=service.current_version(),
        )
        report["audit"] = {**asdict(found), "passed": found.passed}
        leaked = bool(found.candidate_leaks or found.result_leaks)
        if not found.checked:
            raise ValueError("the access audit ran no queries")

        first = not Path(baseline_path).exists()
        baseline = GateRecords("", FIRST_ARM, FIRST_K, {})
        if not first:
            baseline = GateRecords.load(baseline_path)
        if baseline.k not in (5, 10):
            raise ValueError(f"baseline k must be 5 or 10, got {baseline.k}")
        rows = score_condition(service, principal, questions, spans, [baseline.arm])
        candidate = GateRecords(
            index_version=rows[0]["index_version"] if rows else service.current_version(),
            arm=baseline.arm,
            k=baseline.k,
            recall=by_arm(rows, f"recall@{baseline.k}").get(baseline.arm, {}),
        )
        report["candidate"] = asdict(candidate)
        if first:
            raise ValueError(f"no baseline at {baseline_path}: accept these scores to make one")
        gate = regression_gate(baseline, candidate, clusters=clusters_for(questions))
        report["gate"] = asdict(gate)
        code, status = (EXIT_PASS, "pass") if gate.passed else (EXIT_FAIL, "regression")
    except Exception as exc:  # anything that stops the check must not look like a pass
        report["error"] = f"{type(exc).__name__}: {exc}"
        code, status = EXIT_ERROR, "error"
    if leaked:
        code, status = EXIT_FAIL, "leak"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"exit_code": code, "status": status, **report}, indent=1) + "\n"
    out_path.write_text(text, encoding="utf-8", newline="\n")
    return code
