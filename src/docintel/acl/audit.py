"""Checks a running query service for leaks across users, questions, arms and k.

What each user may read is worked out here from the rules with plain set operations,
without calling `allowed` or `allowed_mask`: an audit that shared the code under test
would agree with its mistakes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from docintel.contracts import ChunkACL, Principal, QueryService

from .restrictions import Restriction

MAX_EXAMPLES = 10


@dataclass(frozen=True)
class AuditReport:
    checked: int
    """Queries run."""
    candidate_leaks: int
    """Forbidden chunks seen in candidate sets, summed over queries."""
    result_leaks: int
    """Forbidden chunks returned to users, summed over queries."""
    examples: tuple[dict, ...] = ()

    @property
    def passed(self) -> bool:
        return self.checked > 0 and not self.candidate_leaks and not self.result_leaks


def audit(
    service: QueryService,
    principals: Sequence[Principal],
    questions: Sequence[str],
    acls: Mapping[str, ChunkACL],
    arms: Sequence[str],
    ks: Sequence[int],
    *,
    pin: str | None = None,
    restrictions: Mapping[str, Restriction] | None = None,
) -> AuditReport:
    """`acls` is the intended rule set. A chunk missing from it is forbidden to everyone.
    `restrictions` is keyed by document and takes away from what `acls` grants."""
    restrictions = restrictions or {}
    documents = {}
    if restrictions:
        for cid in acls:
            doc_id, mark, _ = cid.rpartition("#")
            if not mark:
                raise ValueError(f"cannot tell which document chunk {cid!r} belongs to")
            documents[cid] = doc_id
    checked = candidate_leaks = result_leaks = 0
    examples: list[dict] = []
    for principal in principals:
        by_name = {cid for cid, r in acls.items() if principal.user_id in r.allow_users}
        by_group = {cid for cid, r in acls.items() if principal.groups & r.allow_groups}
        permitted = by_name | by_group
        for cid, doc_id in documents.items():
            cut = restrictions.get(doc_id)
            if cut is None:
                continue
            if principal.user_id not in cut.allow_users and not principal.groups & cut.allow_groups:
                permitted.discard(cid)
        for question in questions:
            for arm in arms:
                for k in ks:
                    result = service.query(question, principal, arm=arm, k=k, pin=pin)
                    checked += 1
                    candidates = result.candidate_ids - permitted
                    returned = {h.chunk_id for h in result.hits} - permitted
                    candidate_leaks += len(candidates)
                    result_leaks += len(returned)
                    if (candidates or returned) and len(examples) < MAX_EXAMPLES:
                        examples.append(
                            {
                                "user_id": principal.user_id,
                                "question": question,
                                "arm": arm,
                                "k": k,
                                "where": "results" if returned else "candidates",
                                "chunk_id": min(returned or candidates),
                            }
                        )
    return AuditReport(checked, candidate_leaks, result_leaks, tuple(examples))
