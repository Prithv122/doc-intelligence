import json
import shutil
from dataclasses import replace

import numpy as np
import pytest

from docintel import index_format
from docintel.acl import RestrictionStore, generate_acls
from docintel.fixtures import HashEmbedder
from docintel.index_pipeline import (
    build_index,
    build_index_from_chunks,
    live_vectors,
    text_key,
)
from docintel.query_pipeline import IndexQueryService

Q = "How do I cap the buffer pool?"


def acls_for(chunks):
    return generate_acls(chunks, 48)


def build(path, documents, version, dim=64, **kw):
    return build_index(
        documents, acls_for, HashEmbedder(dim), version, path, embed_version="1", **kw
    )


def service_for(path):
    return IndexQueryService(path, lambda m: HashEmbedder(m.embed_dim))


def snapshot(result):
    """Everything a caller sees, as bytes, apart from timing."""
    return json.dumps(
        [result.index_version, [(h.chunk_id, repr(h.score), h.text) for h in result.hits]]
    ).encode()


def test_manifest_describes_the_build(tmp_path, documents, chunks):
    m = build(tmp_path, documents, "v1")
    assert (m.version, m.embed_model, m.embed_dim, m.chunker) == ("v1", "hash-64", 64, "heading")
    assert m.n_chunks == len(chunks)
    assert {"chunks.jsonl", "acl.jsonl", "bm25/meta.json", "dense/vectors.npy"} <= set(m.files)
    assert index_format.read_current(tmp_path) == "v1"
    loaded = index_format.load_index(tmp_path, "v1")
    assert loaded.acls == acls_for(chunks)
    assert [c.chunk_id for c in loaded.chunks] == loaded.bm25.chunk_ids == loaded.dense.chunk_ids


def test_built_at_does_not_enter_the_source_hash(tmp_path, documents):
    a = build(tmp_path, documents, "v1")
    b = build(tmp_path, documents, "v2")
    assert a.source_sha == b.source_sha
    changed = [*documents[1:]]
    assert build(tmp_path, changed, "v3").source_sha != a.source_sha


def test_a_chunk_without_a_rule_is_stored_as_readable_by_nobody(tmp_path, documents):
    build_index(documents, lambda cs: {}, HashEmbedder(), "v1", tmp_path, embed_version="1")
    rules = index_format.load_index(tmp_path, "v1").acls.values()
    assert all(not r.allow_groups and not r.allow_users for r in rules)


@pytest.mark.parametrize(
    "name",
    [
        "..",
        "../x",
        "a/b",
        "a\\b",
        "",
        "V1",
        ".hidden",
        "v1.",
        "v1\n",
        "x" * 42,
        # These would sit on top of the index directory's own files.
        "current",
        "restrictions.json",
    ],
)
def test_bad_version_names_are_refused(tmp_path, documents, name):
    with pytest.raises(ValueError):
        build(tmp_path, documents, name)
    with pytest.raises(ValueError):
        index_format.load_index(tmp_path, name)


def test_an_existing_version_is_never_overwritten(tmp_path, documents):
    build(tmp_path, documents, "v1")
    before = (tmp_path / "v1" / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="exists"):
        build(tmp_path, documents, "v1", dim=96)
    assert (tmp_path / "v1" / "manifest.json").read_bytes() == before


def test_interrupted_build_is_invisible(tmp_path, documents, monkeypatch):
    build(tmp_path, documents, "v1")

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(index_format.DenseIndex, "save", boom)
    with pytest.raises(RuntimeError):
        build(tmp_path, documents, "v2")
    monkeypatch.undo()
    assert [m.version for m in index_format.list_versions(tmp_path)] == ["v1"]
    assert index_format.read_current(tmp_path) == "v1"
    with pytest.raises(index_format.UnknownVersionError):
        index_format.load_index(tmp_path, "v2")
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == ["CURRENT", "restrictions.json", "restrictions.json.lock", "v1"]


def test_pinned_ranking_survives_a_rebuild(tmp_path, documents, principals):
    build(tmp_path, documents, "v1")
    svc = service_for(tmp_path)
    arms = ("bm25", "dense", "hybrid", "hybrid_score_weighted")
    # A standing restriction that does not change must not make a pinned ranking drift.
    RestrictionStore(tmp_path / "restrictions.json").restrict("dbt/seeds")
    before = {a: snapshot(svc.query(Q, principals["ada"], arm=a, pin="v1")) for a in arms}
    build(tmp_path, documents[:6], "v2", dim=96)
    for svc_after in (svc, service_for(tmp_path)):
        for arm in arms:
            assert snapshot(svc_after.query(Q, principals["ada"], arm=arm, pin="v1")) == before[arm]
        assert svc_after.current_version() == "v2"
        assert svc_after.query(Q, principals["ada"]).index_version == "v2"
    assert [m.version for m in svc.versions()] == ["v1", "v2"]


def test_current_switches_only_when_asked(tmp_path, documents, principals):
    build(tmp_path, documents, "v1")
    build(tmp_path, documents, "v2", make_current=False)
    svc = service_for(tmp_path)
    assert svc.query(Q, principals["ada"]).index_version == "v1"
    index_format.set_current(tmp_path, "v2")
    assert svc.query(Q, principals["ada"]).index_version == "v2"
    with pytest.raises(index_format.UnknownVersionError):
        index_format.set_current(tmp_path, "v9")


@pytest.mark.parametrize(
    "target", ["chunks.jsonl", "acl.jsonl", "bm25/weights.npz", "dense/vectors.npy"]
)
def test_tampered_file_is_refused(tmp_path, documents, target):
    build(tmp_path, documents, "v1")
    with (tmp_path / "v1" / target).open("ab") as fh:
        fh.write(b" ")
    with pytest.raises(index_format.IndexCorruptError):
        index_format.load_index(tmp_path, "v1")


def test_added_or_removed_file_is_refused(tmp_path, documents):
    build(tmp_path, documents, "v1")
    (tmp_path / "v1" / "extra.txt").write_text("x", encoding="utf-8")
    with pytest.raises(index_format.IndexCorruptError):
        index_format.load_index(tmp_path, "v1")
    (tmp_path / "v1" / "extra.txt").unlink()
    (tmp_path / "v1" / "acl.jsonl").unlink()
    with pytest.raises(index_format.IndexCorruptError):
        index_format.load_index(tmp_path, "v1")


def test_a_renamed_version_directory_is_refused(tmp_path, documents):
    build(tmp_path, documents, "v1")
    shutil.copytree(tmp_path / "v1", tmp_path / "v2")
    with pytest.raises(index_format.IndexCorruptError):
        index_format.load_index(tmp_path, "v2")


def rehash(version_dir, *names):
    """Simulates an index assembled from parts, with a manifest that hashes correctly."""
    path = version_dir / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for name in names:
        data["files"][name] = index_format.sha256_file(version_dir / name)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("name", ["chunks.jsonl", "acl.jsonl"])
def test_mixed_chunk_ids_are_refused(tmp_path, documents, name):
    build(tmp_path, documents, "v1")
    path = tmp_path / "v1" / name
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[0], lines[1] = lines[1], lines[0]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    rehash(tmp_path / "v1", name)
    with pytest.raises(index_format.IndexCorruptError, match="chunk ids"):
        index_format.load_index(tmp_path, "v1")


@pytest.mark.parametrize(("part", "key"), [("bm25", "chunk_ids"), ("dense", "chunk_ids")])
def test_mixed_search_index_ids_are_refused(tmp_path, documents, part, key):
    build(tmp_path, documents, "v1")
    path = tmp_path / "v1" / part / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta[key] = meta[key][::-1]
    path.write_text(json.dumps(meta), encoding="utf-8")
    rehash(tmp_path / "v1", f"{part}/meta.json")
    with pytest.raises(index_format.IndexCorruptError, match="chunk ids"):
        index_format.load_index(tmp_path, "v1")


def test_dense_from_another_model_is_refused(tmp_path, documents):
    build(tmp_path, documents, "v1")
    build(tmp_path, documents, "v2", dim=96)
    shutil.rmtree(tmp_path / "v1" / "dense")
    shutil.copytree(tmp_path / "v2" / "dense", tmp_path / "v1" / "dense")
    rehash(tmp_path / "v1", "dense/meta.json", "dense/vectors.npy")
    with pytest.raises(index_format.IndexCorruptError, match="model"):
        index_format.load_index(tmp_path, "v1")


def test_query_refuses_an_embedder_other_than_the_manifest_one(tmp_path, documents, principals):
    build(tmp_path, documents, "v1")
    svc = IndexQueryService(tmp_path, lambda m: HashEmbedder(96))
    with pytest.raises(ValueError, match="hash-64"):
        svc.query(Q, principals["ada"])


class Counting(HashEmbedder):
    def __init__(self):
        super().__init__(64)
        self.encoded = []

    def encode_documents(self, texts):
        self.encoded += list(texts)
        return super().encode_documents(texts)


def test_precomputed_vectors_are_not_embedded_again(tmp_path, documents, chunks):
    known = chunks[:3]
    vectors = HashEmbedder(64).encode_documents([c.text for c in known])
    precomputed = {text_key(c.text): v for c, v in zip(known, vectors, strict=True)}
    embedder = Counting()
    build_index(
        documents,
        acls_for,
        embedder,
        "v1",
        tmp_path,
        embed_version="1",
        precomputed=precomputed,
    )
    assert embedder.encoded == [c.text for c in chunks[3:]]
    build(tmp_path, documents, "v2")
    a, b = (index_format.load_index(tmp_path, v).dense.vectors for v in ("v1", "v2"))
    assert np.allclose(a, b)


def rebuild_from_live(path, documents, version):
    embedder = Counting()
    build_index(
        documents,
        acls_for,
        embedder,
        version,
        path,
        embed_version="1",
        precomputed=live_vectors(path, embedder.name, "1"),
    )
    return embedder.encoded


def test_a_rebuild_embeds_only_what_changed(tmp_path, documents):
    build(tmp_path, documents, "v1")
    assert rebuild_from_live(tmp_path, documents, "v2") == []
    a, b = (index_format.load_index(tmp_path, v).dense.vectors for v in ("v1", "v2"))
    assert np.array_equal(a, b)

    edited = replace(documents[0], text=documents[0].text + "\n\n# New part\n\nJust added.")
    encoded = rebuild_from_live(tmp_path, [edited, *documents[1:]], "v3")
    assert encoded and all("Just added." in text for text in encoded)


def test_vectors_of_another_model_or_embed_version_are_not_reused(tmp_path, documents):
    build(tmp_path, documents, "v1")
    assert live_vectors(tmp_path, "hash-64", "1")
    assert live_vectors(tmp_path, "hash-96", "1") == {}
    assert live_vectors(tmp_path, "hash-64", "2") == {}


def test_without_a_sound_live_version_nothing_is_reused(tmp_path, documents):
    assert live_vectors(tmp_path, "hash-64", "1") == {}
    build(tmp_path, documents, "v1")
    vectors = tmp_path / "v1" / "dense" / "vectors.npy"
    vectors.write_bytes(vectors.read_bytes()[:-1] + b"x")
    assert live_vectors(tmp_path, "hash-64", "1") == {}


def test_precomputed_vector_of_wrong_size_is_refused(tmp_path, documents, chunks):
    with pytest.raises(ValueError):
        build_index(
            documents,
            acls_for,
            HashEmbedder(64),
            "v1",
            tmp_path,
            embed_version="1",
            precomputed={text_key(chunks[0].text): np.ones(5, dtype=np.float32)},
        )


def test_build_from_ready_made_chunks(tmp_path, chunks):
    m = build_index_from_chunks(
        chunks[:4], acls_for, HashEmbedder(), "v1", tmp_path, embed_version="1", chunker="scan"
    )
    assert (m.n_chunks, m.chunker) == (4, "scan")


def test_duplicate_chunk_ids_are_refused(tmp_path, documents):
    with pytest.raises(ValueError, match="duplicate"):
        build(tmp_path, [documents[0], documents[0]], "v1")


def test_no_index_yet(tmp_path, principals):
    svc = service_for(tmp_path)
    assert svc.versions() == []
    with pytest.raises(index_format.UnknownVersionError):
        svc.current_version()
    with pytest.raises(index_format.UnknownVersionError):
        svc.query(Q, principals["ada"])
