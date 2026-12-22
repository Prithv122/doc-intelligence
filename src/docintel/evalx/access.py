"""The access audit on a real index, its control, and what filtering too late would cost."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from docintel._vendor.rag.dense import Embedder
from docintel._vendor.rag.metrics import recall_at_k
from docintel.acl.audit import AuditReport, audit
from docintel.contracts import ChunkACL, Principal
from docintel.index_format import LoadedIndex
from docintel.query_pipeline import IndexQueryService
from docintel.query_pipeline import service as service_module
from docintel.query_pipeline.unsafe_post_filter import post_filter_query

AUDIT_ARMS = ("bm25", "dense", "hybrid", "hybrid_score_weighted")
AUDIT_KS = (5, 10)


class RememberedQueries:
    """An embedder that encodes each question once. The audit asks every question 48 times."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self._seen: dict[str, np.ndarray] = {}
        self.name, self.dim = inner.name, inner.dim

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._inner.encode_documents(texts)

    def encode_query(self, text: str) -> np.ndarray:
        if text not in self._seen:
            self._seen[text] = self._inner.encode_query(text)
        return self._seen[text]


def control_caught(
    service: IndexQueryService,
    principal: Principal,
    questions: Sequence[str],
    acls: Mapping[str, ChunkACL],
) -> bool:
    """Open one hole in the filter, for one chunk, and report whether the audit sees it.

    The hole is the forbidden chunk ranked first for the first question when everything is
    allowed, so the audit cannot miss it for lack of a query that reaches it.
    """
    real = service_module.allowed_mask
    everyone = lambda _p, ids, _a: np.ones(len(ids), dtype=bool)  # noqa: E731
    try:
        service_module.allowed_mask = everyone
        open_result = service.query(questions[0], principal, arm="dense", k=50)
        forbidden = [
            h.chunk_id
            for h in open_result.hits
            if not (
                principal.user_id in acls[h.chunk_id].allow_users
                or principal.groups & acls[h.chunk_id].allow_groups
            )
        ]
        if not forbidden:
            raise ValueError("the control needs a principal who is refused something")
        hole = forbidden[0]
        service_module.allowed_mask = lambda p, ids, a: (
            real(p, ids, a) | np.fromiter((c == hole for c in ids), dtype=bool, count=len(ids))
        )
        found = audit(service, [principal], questions[:1], acls, ["dense"], [5])
    finally:
        service_module.allowed_mask = real
    return found.candidate_leaks > 0


def late_filter_cost(
    service: IndexQueryService,
    index: LoadedIndex,
    embedder: Embedder,
    principals: Sequence[Principal],
    gold: Mapping[str, tuple[str, set[str]]],
    *,
    arm: str = "hybrid_score_weighted",
    k: int = 10,
) -> dict:
    """Recall over the gold each user may read, filtering before ranking and after it.

    `gold` maps question id to (text, gold chunk ids). A (user, question) pair with no
    readable gold has nothing to find and is left out.
    """
    before, after, short, asked = [], [], 0, 0
    for principal in principals:
        for text, chunk_ids in gold.values():
            readable = {
                c
                for c in chunk_ids
                if principal.user_id in index.acls[c].allow_users
                or principal.groups & index.acls[c].allow_groups
            }
            if not readable:
                continue
            asked += 1
            early = [h.chunk_id for h in service.query(text, principal, arm=arm, k=k).hits]
            late = post_filter_query(index, embedder, text, principal, arm=arm, k=k)
            before.append(recall_at_k(early, readable, k))
            after.append(recall_at_k(late, readable, k))
            short += len(late) < k <= len(early)
    if not asked:
        raise ValueError("no user may read any gold chunk")
    return {
        "pairs": asked,
        "recall_at_10_filter_before": float(np.mean(before)),
        "recall_at_10_filter_after": float(np.mean(after)),
        "short_lists_filter_after": short,
    }


def access_report(
    found: AuditReport, *, caught: bool, cost: Mapping[str, float], context: Mapping[str, object]
) -> dict:
    return {
        "checked": found.checked,
        "candidate_leaks": found.candidate_leaks,
        "result_leaks": found.result_leaks,
        "control_caught": caught,
        **cost,
        **context,
    }
