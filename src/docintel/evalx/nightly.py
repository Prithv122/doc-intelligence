"""The nightly check: no leaks, and no worse recall than the stored baseline.

Exit codes: 0 pass, 1 a leak or a recall regression, 2 it could not be evaluated. A leak is
checked first and reported as 1 even if the recall half then fails to run.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path

from docintel._vendor.rag.groundtruth import Question
from docintel.acl.restrictions import Restriction
from docintel.contracts import ChunkACL, Principal, QueryService
from docintel.evalx.gate import GateRecords, regression_gate
from docintel.evalx.retrieval import ChunkSpan, by_arm, clusters_for, score_condition

EXIT_PASS, EXIT_FAIL, EXIT_ERROR = 0, 1, 2
AUDIT_ARMS = ("bm25", "dense", "hybrid", "hybrid_score_weighted")
AUDIT_KS = (5, 10)
# Each mode has its own gate. Keyword search carries the combined one, so scrambling every
# embedding moved combined recall by 1 point, and one gate on it let that index through.
GATED_ARMS = ("hybrid_score_weighted", "bm25", "dense")
GATED_K = 5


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
    restrictions: Mapping[str, Restriction] | None = None,
) -> int:
    """Audit every user in `principals`, then score as `principal` against the baseline.

    `restrictions` are the live withdrawals. The audit counts a withdrawn chunk as forbidden,
    and a question whose evidence was withdrawn is left out of the gates on both sides: it is
    meant to stop finding it. Its score is still recorded, so the file can become a baseline.

    `principal` should be allowed to read all the evidence, or recall measures permissions.
    Everything found is written to `out_path`, including the candidate records, which can be
    copied over the baseline once a change has been accepted.
    """
    report: dict = {}
    leaked = False
    restrictions = restrictions or {}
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
            restrictions=restrictions,
        )
        report["audit"] = {**asdict(found), "passed": found.passed}
        leaked = bool(found.candidate_leaks or found.result_leaks)
        if not found.checked:
            raise ValueError("the access audit ran no queries")

        rows = score_condition(service, principal, questions, spans, GATED_ARMS)
        version = rows[0]["index_version"] if rows else service.current_version()
        recall = by_arm(rows, f"recall@{GATED_K}")
        candidates = [GateRecords(version, a, GATED_K, recall.get(a, {})) for a in GATED_ARMS]
        report["candidates"] = [asdict(c) for c in candidates]
        if not Path(baseline_path).exists():
            raise ValueError(f"no baseline at {baseline_path}: accept these scores to make one")
        baseline = GateRecords.load_all(baseline_path)
        if baseline.keys() != set(GATED_ARMS):
            raise ValueError(f"the baseline covers {sorted(baseline)}, not {sorted(GATED_ARMS)}")
        clusters = clusters_for(questions)
        withdrawn = {q.qid for q in questions if {e.doc_id for e in q.evidence} & set(restrictions)}
        report["withdrawn_questions"] = sorted(withdrawn)

        def judged(records: GateRecords) -> GateRecords:
            kept = {q: r for q, r in records.recall.items() if q not in withdrawn}
            return replace(records, recall=kept)

        clusters = {q: c for q, c in clusters.items() if q not in withdrawn}
        gates = {
            c.arm: regression_gate(judged(baseline[c.arm]), judged(c), clusters=clusters)
            for c in candidates
        }
        report["gates"] = {arm: asdict(gate) for arm, gate in gates.items()}
        passed = all(gate.passed for gate in gates.values())
        code, status = (EXIT_PASS, "pass") if passed else (EXIT_FAIL, "regression")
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
