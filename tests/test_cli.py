from __future__ import annotations

from pathlib import Path

import pytest

from docintel import cli, index_format, study
from docintel.acl import UserStore


@pytest.fixture
def small_index(tmp_path, monkeypatch):
    documents, _ = cli._fixture_inputs()
    monkeypatch.setattr(study, "load_corpus", lambda _path: documents)
    where = ["--index-dir", str(tmp_path / "index"), "--results", str(tmp_path / "results")]
    assert cli.main(["index", "build", "--embedder", "hash", *where]) == 0
    return where, documents


def test_fixture_audit_passes_and_proves_it_can_fail(tmp_path, capsys):
    assert cli.main(["acl", "audit", "--fixture", "--scratch", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "leaks: 0" in out and '"control_caught": true' in out


def test_audit_exits_1_when_the_filter_is_open(tmp_path, monkeypatch, capsys):
    import numpy as np

    from docintel.query_pipeline import service

    monkeypatch.setattr(service, "allowed_mask", lambda _p, ids, _a: np.ones(len(ids), bool))
    assert cli.main(["acl", "audit", "--fixture", "--scratch", str(tmp_path)]) == 1


def test_a_withdrawn_document_disappears_for_everyone(small_index, tmp_path, monkeypatch, capsys):
    where, documents = small_index
    monkeypatch.setenv("DOCINTEL_DEMO_PASSWORD", "a long demo password")
    users = ["--users", str(tmp_path / "users.json")]
    assert cli.main(["users", "seed", *users, *where]) == 0
    assert UserStore(tmp_path / "users.json").get("ada").password_hash.startswith("$2")
    ask = ["query", documents[0].title, "--user", "ada", "-k", "10", *users, *where]
    capsys.readouterr()
    assert cli.main(ask) == 0
    assert documents[0].url in capsys.readouterr().out
    assert cli.main(["acl", "restrict", documents[0].doc_id, *where]) == 0
    capsys.readouterr()
    assert cli.main(ask) == 0
    assert documents[0].url not in capsys.readouterr().out


def test_restricting_an_unknown_document_is_refused(small_index):
    where, _ = small_index
    assert cli.main(["acl", "restrict", "duckdb/no-such-page", *where]) == 2


def test_a_short_demo_password_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCINTEL_DEMO_PASSWORD", "short")
    assert cli.main(["users", "seed", "--users", str(tmp_path / "users.json")]) == 2
    assert not (tmp_path / "users.json").exists()


@pytest.mark.parametrize("passes", [True, False])
def test_nightly_promotes_the_new_version_only_if_it_passes(small_index, monkeypatch, passes):
    where, _ = small_index
    index_dir = Path(where[1])
    build = ["index", "build", "--embedder", "hash", "--version", "v2", "--no-current"]
    assert cli.main([*build, *where]) == 0

    def checked(service, *args, **kwargs):
        assert service.current_version() == "v2"
        out = args[4]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text('{"status": "x"}', encoding="utf-8")
        return 0 if passes else 1

    monkeypatch.setattr("docintel.evalx.nightly.run_nightly", checked)
    code = cli.main(["eval", "nightly", "--latest", "--promote", *where])
    assert code == (0 if passes else 1)
    assert index_format.read_current(index_dir) == ("v2" if passes else "v1")
