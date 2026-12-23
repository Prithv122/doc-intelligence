import threading

import numpy as np
import pytest

from docintel._vendor.rag.fuse import fuse
from docintel.contracts import Principal, QueryResult
from docintel.query_pipeline import IndexQueryService, ScopedAnswerCache
from docintel.query_pipeline.lexical import lexical_scores
from docintel.query_pipeline.unsafe_post_filter import post_filter_query

Q = "How do I cap the buffer pool?"


def test_returns_ranked_hits_with_their_text(service, principals):
    r = service.query(Q, principals["ada"], k=3)
    assert isinstance(r, QueryResult)
    assert (r.user_id, r.arm, r.k, r.index_version) == ("ada", "hybrid_score_weighted", 3, "v1")
    assert len(r.hits) == 3
    assert r.hits[0].chunk_id == "duckdb/memory#0"
    assert r.hits[0].doc_id == "duckdb/memory" and r.hits[0].title == "Memory limits"
    assert [h.score for h in r.hits] == sorted((h.score for h in r.hits), reverse=True)
    assert {h.chunk_id for h in r.hits} <= r.candidate_ids


def test_gold_passages_are_findable(service, questions, principals):
    found = sum(
        bool(
            set(q["gold"])
            & {h.chunk_id for h in service.query(q["question"], principals["ada"]).hits}
        )
        for q in questions
    )
    assert found >= 36


def test_bm25_drops_chunks_sharing_no_term(service, principals):
    r = service.query("zzzz qqqq", principals["ada"], arm="bm25")
    assert r.hits == () and r.candidate_ids == frozenset()


def test_dense_ranks_every_permitted_chunk(service, principals, chunks):
    r = service.query(Q, principals["ada"], arm="dense")
    assert r.candidate_ids == {c.chunk_id for c in chunks}


def test_weighted_arm_is_score_fusion_with_lexical_counted_twice(service, principals, index_dir):
    from docintel import index_format
    from docintel.fixtures import HashEmbedder

    index = index_format.load_index(index_dir, "v1")
    ids = index.bm25.chunk_ids
    words = lexical_scores(index.bm25, Q, np.arange(len(ids)))
    best = sorted((-s, c) for c, s in zip(ids, words, strict=True) if s > 0)[:50]
    expected = fuse(
        [[(c, -s) for s, c in best], index.dense.search(Q, HashEmbedder(64), k=50)],
        "score",
        k=5,
        weights=(2.0, 1.0),
    )
    got = [(h.chunk_id, h.score) for h in service.query(Q, principals["ada"]).hits]
    assert [c for c, _ in got] == [c for c, _ in expected]
    assert [s for _, s in got] == pytest.approx([s for _, s in expected])


def test_ties_break_by_chunk_id(service, principals):
    # A question with no tokens embeds to zero, so every chunk scores the same.
    r = service.query("???", principals["ada"], arm="dense", k=4)
    ids = [h.chunk_id for h in r.hits]
    assert ids == sorted(ids) and len(ids) == 4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 0},
        {"k": -1},
        {"arm": "rerank"},
        {"pin": "v9"},
        {"pin": "../v1"},
    ],
)
def test_bad_requests_raise_value_error(service, principals, kwargs):
    with pytest.raises(ValueError):
        service.query(Q, principals["ada"], **kwargs)


@pytest.mark.parametrize("question", ["", "   \n\t"])
def test_blank_question_raises(service, principals, question):
    with pytest.raises(ValueError):
        service.query(question, principals["ada"])


def test_nothing_permitted_gives_an_empty_result(service, principals):
    for arm in ("bm25", "dense", "hybrid", "hybrid_score_weighted"):
        r = service.query(Q, principals["frank"], arm=arm)
        assert r.hits == () and r.candidate_ids == frozenset()
    r = service.query(Q, Principal("stranger"))
    assert r.hits == ()


def test_loaded_versions_are_reused_and_bounded(tmp_path, documents):
    from docintel.fixtures import HashEmbedder
    from docintel.index_pipeline import build_index

    for v in ("v1", "v2", "v3"):
        build_index(documents, lambda cs: {}, HashEmbedder(), v, tmp_path, embed_version="1")
    built = []

    def embedder_for(manifest):
        built.append(manifest.version)
        return HashEmbedder()

    svc = IndexQueryService(tmp_path, embedder_for, cache_size=2)
    p = Principal("u", frozenset({"public"}))
    for v in ("v1", "v1", "v2", "v1", "v3", "v2"):
        svc.query(Q, p, pin=v)
    assert built == ["v1", "v2", "v3", "v2"]


def test_asking_old_versions_does_not_evict_the_live_one(tmp_path, documents):
    from docintel.fixtures import HashEmbedder
    from docintel.index_pipeline import build_index

    for v in ("v1", "v2", "v3"):
        build_index(documents, lambda cs: {}, HashEmbedder(), v, tmp_path, embed_version="1")
    built = []
    svc = IndexQueryService(
        tmp_path, lambda m: built.append(m.version) or HashEmbedder(), cache_size=2
    )
    for v in (None, "v1", "v2", "v1", None):  # v3 is live
        svc.query(Q, Principal("u"), pin=v)
    assert built == ["v3", "v1", "v2", "v1"]


def test_post_filtering_can_return_fewer_than_k(index_dir, principals, acls):
    from docintel import index_format
    from docintel.fixtures import HashEmbedder

    index = index_format.load_index(index_dir, "v1")
    ids = post_filter_query(index, HashEmbedder(64), Q, principals["eve"], arm="dense", k=10)
    assert len(ids) < 10
    assert all(principals["eve"].groups & acls[c].allow_groups for c in ids)


def answer_cache():
    from docintel.fixtures import HashEmbedder

    return ScopedAnswerCache(HashEmbedder(), 0.95)


def test_an_answer_is_never_shared_between_users():
    cache = answer_cache()
    a = Principal("a", frozenset({"public"}))
    b = Principal("b", frozenset({"public"}))
    cache.insert(Q, a, "v1", "r0", {"answer": "secret"})
    assert cache.lookup(Q, a, "v1", "r0").answer == {"answer": "secret"}
    assert cache.lookup(Q, b, "v1", "r0") is None


def test_changed_groups_or_version_miss():
    cache = answer_cache()
    before = Principal("a", frozenset({"public", "duckdb"}))
    cache.insert(Q, before, "v1", "r0", {"answer": "x"})
    assert cache.lookup(Q, Principal("a", frozenset({"public"})), "v1", "r0") is None
    assert cache.lookup(Q, before, "v2", "r0") is None
    same = Principal("a", frozenset({"duckdb", "public"}))
    assert cache.lookup(Q, same, "v1", "r0") is not None


def test_a_cached_answer_does_not_outlive_a_restriction(service, index_dir, principals):
    from docintel.acl import RestrictionStore

    cache, ada = answer_cache(), principals["ada"]
    store = RestrictionStore(index_dir / "restrictions.json")
    before = service.restrictions_fingerprint()
    cache.insert(Q, ada, "v1", before, {"answer": "old"})
    try:
        store.restrict("duckdb/memory")
        during = service.restrictions_fingerprint()
        assert during != before
        assert cache.lookup(Q, ada, "v1", during) is None
    finally:
        store.clear("duckdb/memory")
    assert service.restrictions_fingerprint() == before


def test_scope_is_not_confused_by_separators_in_names():
    cache = answer_cache()
    cache.insert(Q, Principal("a", frozenset({"x,y"})), "v1", "r0", {"answer": "x"})
    assert cache.lookup(Q, Principal("a", frozenset({"x", "y"})), "v1", "r0") is None


def test_a_slow_load_does_not_block_other_versions(tmp_path, documents):
    from docintel.fixtures import HashEmbedder
    from docintel.index_pipeline import build_index

    for v in ("v1", "v2"):
        build_index(documents, lambda cs: {}, HashEmbedder(), v, tmp_path, embed_version="1")
    loading, release = threading.Event(), threading.Event()

    def embedder_for(manifest):
        if manifest.version == "v2":
            loading.set()
            release.wait(10)
        return HashEmbedder()

    svc = IndexQueryService(tmp_path, embedder_for)
    slow = threading.Thread(target=lambda: svc.query(Q, Principal("u"), pin="v2"))
    slow.start()
    assert loading.wait(10)
    done = threading.Event()
    quick = threading.Thread(
        target=lambda: (svc.query(Q, Principal("u"), pin="v1"), done.set()), daemon=True
    )
    quick.start()
    try:
        assert done.wait(5)
    finally:
        release.set()
        slow.join(10)
