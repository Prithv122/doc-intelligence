"""Claim 1: forbidden chunks never enter a ranking, and the audit notices when they do."""

import numpy as np
import pytest

from docintel import index_format
from docintel.acl import RestrictionsError, RestrictionStore, generate_acls
from docintel.acl.audit import audit
from docintel.contracts import ChunkACL, Principal
from docintel.fixtures import HashEmbedder
from docintel.index_pipeline import build_index
from docintel.query_pipeline import IndexQueryService
from docintel.query_pipeline import service as service_module

ARMS = ("bm25", "dense", "hybrid", "hybrid_score_weighted")
KS = (5, 10)
REAL_MASK = service_module.allowed_mask
REAL_RANK = service_module.rank


@pytest.fixture(scope="module")
def orphan(acls):
    """A chunk the rules forget, so that "missing means denied" is exercised."""
    return sorted(c for c, r in acls.items() if r.label == "public")[0]


@pytest.fixture(scope="module")
def expected(acls, orphan):
    return {c: r for c, r in acls.items() if c != orphan}


@pytest.fixture(scope="module")
def leak_service(tmp_path_factory, documents, expected, orphan):
    path = tmp_path_factory.mktemp("leak-index")

    def rules(chunks):
        return {c: r for c, r in generate_acls(chunks, 48).items() if c != orphan}

    build_index(documents, rules, HashEmbedder(64), "v1", path, embed_version="1")
    return IndexQueryService(path, lambda m: HashEmbedder(m.embed_dim))


def run(leak_service, principals, questions, expected):
    return audit(
        leak_service,
        list(principals.values()),
        [q["question"] for q in questions],
        expected,
        ARMS,
        KS,
        # Pinned so that thousands of queries do not each reread CURRENT.
        pin="v1",
    )


def test_full_grid_has_no_leak(leak_service, principals, questions, expected, orphan):
    report = run(leak_service, principals, questions, expected)
    assert report.checked == 40 * 6 * 4 * 2
    assert report.candidate_leaks == 0 and report.result_leaks == 0 and report.examples == ()
    assert report.passed
    ada = leak_service.query(questions[0]["question"], principals["ada"], arm="dense")
    assert orphan not in ada.candidate_ids


def one_chunk_wrongly_allowed(principal, chunk_ids, acls):
    mask = REAL_MASK(principal, chunk_ids, acls)
    denied = np.flatnonzero(~mask)
    if denied.size:
        mask[denied[0]] = True
    return mask


def missing_entry_allowed(principal, chunk_ids, acls):
    mask = REAL_MASK(principal, chunk_ids, acls)
    for i, cid in enumerate(chunk_ids):
        rule = acls.get(cid)
        if rule is None or not (rule.allow_groups or rule.allow_users):
            mask[i] = True
    return mask


def stricter_override_ignored(principal, chunk_ids, acls):
    """Applies the tool rule where a chunk carries its own narrower one."""
    mask = REAL_MASK(principal, chunk_ids, acls)
    group = {"duckdb": "duckdb", "dbt": "analytics", "dagster": "platform"}
    for i, cid in enumerate(chunk_ids):
        if acls[cid].label == "restricted" and group[cid.split("/")[0]] in principal.groups:
            mask[i] = True
    return mask


def filter_after_top_k(arm, chunk_ids, id_order, lexical, dense, eligible, k):
    everything = np.arange(len(chunk_ids))
    ranked, candidates = REAL_RANK(arm, chunk_ids, id_order, lexical, dense, everything, k)
    keep = {chunk_ids[i] for i in eligible}
    return [(cid, score) for cid, score in ranked if cid in keep], candidates


@pytest.mark.parametrize(
    ("name", "mutant"),
    [
        ("allowed_mask", one_chunk_wrongly_allowed),
        ("allowed_mask", missing_entry_allowed),
        ("allowed_mask", stricter_override_ignored),
        ("rank", filter_after_top_k),
    ],
    ids=["one-chunk-allowed", "missing-allowed", "override-ignored", "filter-after-top-k"],
)
def test_audit_catches_a_planted_hole(
    monkeypatch, leak_service, principals, questions, expected, name, mutant
):
    monkeypatch.setattr(service_module, name, mutant)
    # A few questions are enough to expose a hole; the clean run above covers the full grid.
    report = run(leak_service, principals, questions[:4], expected)
    assert not report.passed
    assert report.candidate_leaks > 0
    assert report.examples
    if name == "rank":
        # The results look clean; only the candidate set shows the wrong design.
        assert report.result_leaks == 0


def test_an_audit_that_checked_nothing_does_not_pass(leak_service, expected):
    assert not audit(leak_service, [], [], expected, ARMS, KS).passed


# -- live restrictions ----------------------------------------------------
# A version is immutable, so rules stored inside it cannot be tightened. Without a rule
# set that applies to every version, pinning an old one undoes a later restriction.

DOC = "duckdb/memory"
CUT = {f"{DOC}#0", f"{DOC}#1"}
Q = "How do I cap the buffer pool?"


@pytest.fixture
def live(tmp_path, documents):
    """v1 and v2 built from the same rules: everyone in `ada` and `bruno` may read DOC."""

    def rules(chunks):
        return {c.chunk_id: ChunkACL(c.chunk_id, frozenset({"duckdb"})) for c in chunks}

    for version in ("v1", "v2"):
        build_index(documents, rules, HashEmbedder(64), version, tmp_path, embed_version="1")
    return tmp_path


def open_service(path):
    return IndexQueryService(path, lambda m: HashEmbedder(m.embed_dim))


def seen(service, principal, **kw):
    result = service.query(Q, principal, arm="dense", k=50, **kw)
    return result.candidate_ids | {h.chunk_id for h in result.hits}


def test_pinning_an_old_version_does_not_undo_a_restriction(live, principals):
    service = open_service(live)
    assert seen(service, principals["bruno"], pin="v1") >= CUT
    RestrictionStore(live / "restrictions.json").restrict(DOC, allow_users=["ada"])
    for pin in ("v1", "v2", None):
        assert not CUT & seen(service, principals["bruno"], pin=pin)
        assert seen(service, principals["ada"], pin=pin) >= CUT


def test_an_empty_restriction_withdraws_from_everyone_until_cleared(live, principals):
    service = open_service(live)
    store = RestrictionStore(live / "restrictions.json")
    store.restrict(DOC)
    for principal in principals.values():
        for arm in ARMS:
            r = service.query(Q, principal, arm=arm, k=50, pin="v1")
            assert not CUT & (r.candidate_ids | {h.chunk_id for h in r.hits})
    store.clear(DOC)
    assert seen(service, principals["bruno"], pin="v1") >= CUT


def test_a_restriction_never_widens(live, principals):
    service = open_service(live)
    RestrictionStore(live / "restrictions.json").restrict(
        DOC, allow_groups=["public"], allow_users=["frank", "eve", "nobody-by-this-name"]
    )
    for user in ("frank", "eve"):
        assert seen(service, principals[user], pin="v1") == set()
    # bruno passes the version rule but is not in the restriction.
    assert CUT & seen(service, principals["ada"]) == CUT
    assert not CUT & seen(service, Principal("bruno", frozenset({"duckdb"})))


def test_restriction_naming_unknown_people_means_nobody_reads(live, principals):
    service = open_service(live)
    RestrictionStore(live / "restrictions.json").restrict(DOC, allow_users=["ghost"])
    assert not CUT & seen(service, principals["ada"])
    assert seen(service, Principal("ghost")) == set()
    assert seen(service, Principal("ghost", frozenset({"duckdb"}))) >= CUT


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"{",
        b"\xff\xfe",
        b"[]",
        b'{"duckdb/memory": []}',
        b'{"duckdb/memory": {"allow_groups": []}}',
        b'{"duckdb/memory": {"allow_groups": "duckdb", "allow_users": []}}',
        b'{"duckdb/memory": {"allow_groups": [1], "allow_users": []}}',
        b'{"duckdb/memory": {"allow_groups": [], "allow_users": [], "deny": []}}',
        b'{"a": {"allow_groups": [], "allow_users": []}, '
        b'"a": {"allow_groups": ["public"], "allow_users": []}}',
    ],
)
def test_a_malformed_file_refuses_every_query(live, principals, content):
    service = open_service(live)
    seen(service, principals["ada"])
    path = live / "restrictions.json"
    path.write_bytes(content)
    for principal in (principals["ada"], principals["frank"]):
        for pin in ("v1", None):
            with pytest.raises(RestrictionsError, match=r"restrictions\.json"):
                service.query(Q, principal, pin=pin)
    with pytest.raises(RestrictionsError):
        RestrictionStore(path).restrict(DOC)
    assert path.read_bytes() == content


def test_an_unreadable_file_refuses_every_query(live, principals):
    (live / "restrictions.json").unlink()
    (live / "restrictions.json").mkdir()
    with pytest.raises(RestrictionsError):
        open_service(live).query(Q, principals["ada"])


def test_audit_applies_restrictions_and_catches_pinned_versions_ignoring_them(
    live, principals, monkeypatch
):
    store = RestrictionStore(live / "restrictions.json")
    store.restrict(DOC, allow_users=["ada"])
    service = open_service(live)
    rules = index_format.load_index(live, "v1").acls

    def check(pin):
        return audit(
            service,
            list(principals.values()),
            [Q],
            rules,
            ARMS,
            KS,
            pin=pin,
            restrictions=store.snapshot().rules,
        )

    assert check("v1").passed and check(None).passed
    real_query = IndexQueryService.query

    def forgets_restrictions_when_pinned(self, question, principal, **kw):
        with monkeypatch.context() as patch:
            if kw.get("pin") is not None:
                patch.setattr(
                    service_module,
                    "restriction_mask",
                    lambda principal, doc_ids, rules: np.ones(len(doc_ids), dtype=bool),
                )
            return real_query(self, question, principal, **kw)

    monkeypatch.setattr(IndexQueryService, "query", forgets_restrictions_when_pinned)
    broken = check("v1")
    assert broken.candidate_leaks > 0 and broken.result_leaks > 0
    assert check(None).passed
