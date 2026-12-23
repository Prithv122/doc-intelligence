"""The restrictions file, the two stores, damaged versions and the command line."""

import json
import logging
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from docintel import cli, index_format
from docintel.acl import RestrictionsError, RestrictionStore, UserStore, generate_acls
from docintel.contracts import Principal
from docintel.fixtures import HashEmbedder
from docintel.index_pipeline import build_index
from docintel.query_pipeline import IndexQueryService

SRC = str(Path(__file__).resolve().parents[1] / "src")
Q = "How do I cap the buffer pool?"
ADA = Principal("ada", frozenset({"public", "duckdb", "analytics", "platform"}))


def build(path, documents, version="v1"):
    return build_index(
        documents,
        lambda cs: generate_acls(cs, 48),
        HashEmbedder(),
        version,
        path,
        embed_version="1",
    )


def service(path):
    return IndexQueryService(path, lambda m: HashEmbedder(m.embed_dim))


def damage(path, version):
    (path / version / "manifest.json").write_text("{", encoding="utf-8")


# -- a missing restrictions file ------------------------------------------
def test_a_build_creates_an_empty_file_and_never_overwrites_it(tmp_path, documents):
    build(tmp_path, documents)
    path = tmp_path / "restrictions.json"
    assert json.loads(path.read_bytes()) == {}
    RestrictionStore(path).restrict("duckdb/memory")
    before = path.read_bytes()
    build(tmp_path, documents, "v2")
    assert path.read_bytes() == before


def test_a_stray_lock_file_does_not_count_as_a_version(tmp_path, documents):
    (tmp_path / "restrictions.json.lock").touch()
    build(tmp_path, documents)
    assert json.loads((tmp_path / "restrictions.json").read_bytes()) == {}


def test_a_later_build_does_not_hide_a_lost_file(tmp_path, documents):
    build(tmp_path, documents)
    (tmp_path / "restrictions.json").unlink()
    build(tmp_path, documents, "v2")
    assert not (tmp_path / "restrictions.json").exists()


def test_a_missing_file_refuses_queries_and_changes(tmp_path, documents):
    build(tmp_path, documents)
    path = tmp_path / "restrictions.json"
    svc = service(tmp_path)
    svc.query(Q, ADA)
    path.unlink(missing_ok=True)
    with pytest.raises(RestrictionsError, match="acl init"):
        svc.query(Q, ADA)
    with pytest.raises(RestrictionsError, match="acl init"):
        RestrictionStore(path).restrict("duckdb/memory")
    with pytest.raises(RestrictionsError, match="acl init"):
        RestrictionStore(path).clear("duckdb/memory")
    assert not path.exists()


def test_the_command_line_says_how_to_create_it(tmp_path, documents, capsys):
    build(tmp_path, documents)
    (tmp_path / "restrictions.json").unlink(missing_ok=True)
    where = ["--index-dir", str(tmp_path)]
    for command in (["restrict", "duckdb/memory"], ["clear", "duckdb/memory"]):
        assert cli.main(["acl", *command, *where]) == 2
        assert "acl init" in capsys.readouterr().err
    assert cli.main(["acl", "init", *where]) == 0
    assert cli.main(["acl", "restrict", "duckdb/memory", *where]) == 0
    before = (tmp_path / "restrictions.json").read_bytes()
    assert cli.main(["acl", "init", *where]) == 0
    assert (tmp_path / "restrictions.json").read_bytes() == before


# -- lost updates ---------------------------------------------------------
def overtaken(store, other_write):
    """Lets another writer in between this store's read and its write."""
    real = store._save
    other = threading.Thread(target=other_write)

    def slow(data):
        other.start()
        other.join(0.5)
        real(data)

    store._save = slow
    return other


def test_a_revocation_is_not_undone_by_a_registration(tmp_path):
    path = tmp_path / "users.json"
    a, b = UserStore(path), UserStore(path)
    a.add_user("bob", "Bob", "h")
    a.set_groups("bob", ["public", "finance"])
    other = overtaken(a, lambda: b.set_groups("bob", ["public"]))
    a.add_user("eve", "Eve", "h")
    other.join(10)
    assert UserStore(path).get("bob").groups == {"public"}
    assert UserStore(path).get("eve")


def test_one_restriction_does_not_undo_another(tmp_path):
    path = tmp_path / "restrictions.json"
    path.write_bytes(b"{}")
    a, b = RestrictionStore(path), RestrictionStore(path)
    other = overtaken(a, lambda: b.restrict("d/secret"))
    a.restrict("d/other")
    other.join(10)
    assert set(RestrictionStore(path).snapshot().rules) == {"d/secret", "d/other"}


def test_two_processes_do_not_lose_each_others_accounts(tmp_path):
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from docintel.acl import UserStore\n"
        "s = UserStore(sys.argv[2])\n"
        "for i in range(40): s.add_user(f'{sys.argv[3]}{i}', 'x', 'h')\n"
    )
    path = tmp_path / "users.json"
    running = [
        subprocess.Popen([sys.executable, "-c", code, SRC, str(path), name]) for name in "ab"
    ]
    assert [p.wait(60) for p in running] == [0, 0]
    assert len(json.loads(path.read_bytes())["users"]) == 80


# -- a damaged version ----------------------------------------------------
def test_a_damaged_version_is_skipped_and_healthy_ones_keep_working(tmp_path, documents, caplog):
    build(tmp_path, documents, "v1")
    build(tmp_path, documents, "v2")
    damage(tmp_path, "v1")
    with caplog.at_level(logging.WARNING):
        assert [m.version for m in index_format.list_versions(tmp_path)] == ["v2"]
    assert "v1" in caplog.text
    svc = service(tmp_path)
    assert svc.query(Q, ADA, pin="v2").hits
    with pytest.raises(index_format.IndexCorruptError):
        svc.query(Q, ADA, pin="v1")


def test_restrict_works_beside_a_damaged_version_and_needs_force_if_unsure(
    tmp_path, documents, capsys
):
    build(tmp_path, documents, "v1")
    shutil.copytree(tmp_path / "v1", tmp_path / "v0")
    damage(tmp_path, "v0")
    where = ["--index-dir", str(tmp_path)]
    assert cli.main(["acl", "restrict", "duckdb/memory", *where]) == 0
    assert cli.main(["acl", "restrict", "duckdb/only-in-the-broken-one", *where]) == 2
    assert "--force" in capsys.readouterr().err
    assert cli.main(["acl", "restrict", "duckdb/only-in-the-broken-one", "--force", *where]) == 0
    assert "warning" in capsys.readouterr().err
    rules = RestrictionStore(tmp_path / "restrictions.json").snapshot().rules
    assert "duckdb/only-in-the-broken-one" in rules


# -- names in rules, ids that match nothing --------------------------------
def test_names_in_any_rule_are_known_to_the_service(tmp_path, documents):
    from docintel.contracts import ChunkACL

    def only(name):
        return lambda cs: {
            c.chunk_id: ChunkACL(c.chunk_id, allow_users=frozenset({name})) for c in cs
        }

    for version, name in (("v1", "Zoe"), ("v2", "yan")):
        build_index(documents, only(name), HashEmbedder(), version, tmp_path, embed_version="1")
    damage(tmp_path, "v1")
    store = RestrictionStore(tmp_path / "restrictions.json")
    store.restrict("duckdb/memory", allow_users=["xia"])
    assert service(tmp_path).named_users() >= {"zoe", "yan", "xia"}


def test_an_unreadable_rule_file_stops_registration(tmp_path, documents):
    """Passing it over would let someone register a name it grants access to."""
    build(tmp_path, documents)
    (tmp_path / "v1" / "acl.jsonl").write_bytes(b"{broken")
    with pytest.raises(RestrictionsError):
        service(tmp_path).named_users()


def test_loading_warns_about_restrictions_that_match_nothing(tmp_path, documents, caplog):
    build(tmp_path, documents)
    store = RestrictionStore(tmp_path / "restrictions.json")
    store.restrict("duckdb/memory")
    store.restrict("duckdb/misspelt")
    with caplog.at_level(logging.WARNING, logger="docintel"):
        service(tmp_path).query(Q, ADA)
    assert "duckdb/misspelt" in caplog.text and "duckdb/memory'" not in caplog.text


def test_restrictions_are_read_after_the_version_has_loaded(tmp_path, documents):
    build(tmp_path, documents)
    store = RestrictionStore(tmp_path / "restrictions.json")

    def slow_load(manifest):
        store.restrict("duckdb/memory")
        return HashEmbedder()

    svc = IndexQueryService(tmp_path, slow_load)
    found = svc.query(Q, ADA, arm="dense", k=50)
    assert not {h.doc_id for h in found.hits} & {"duckdb/memory"}


def test_two_questions_are_not_encoded_at_once(tmp_path, documents):
    build(tmp_path, documents)
    inside, overlaps = [0], []

    class Watched(HashEmbedder):
        def encode_query(self, text):
            inside[0] += 1
            overlaps.append(inside[0])
            threading.Event().wait(0.05)
            inside[0] -= 1
            return super().encode_query(text)

    svc = IndexQueryService(tmp_path, lambda m: Watched())
    threads = [threading.Thread(target=svc.query, args=(Q, ADA)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert overlaps and max(overlaps) == 1


def test_accounts_stored_without_an_id_get_a_stable_one(tmp_path):
    path = tmp_path / "users.json"
    row = {"display_name": "K", "groups": [], "password_hash": "$2b$salted"}
    path.write_text(json.dumps({"users": {"kim": row}}), encoding="utf-8")
    first = UserStore(path).get("kim").account_id
    assert first and UserStore(path).get("kim").account_id == first
    UserStore(path).set_groups("kim", ["public"])
    assert UserStore(path).get("kim").account_id == first
    path.write_text(json.dumps({"users": {}}), encoding="utf-8")
    again = UserStore(path)
    again.add_user("kim", "K", "$2b$salted")
    assert again.get("kim").account_id not in ("", first)
