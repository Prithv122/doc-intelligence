from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import replace

import pytest

from docintel.acl import RestrictionsError
from test_api_support import FakeService, fast_bcrypt, make_env  # noqa: F401


@pytest.fixture
def env(tmp_path):
    return make_env(tmp_path)


def ask(env, headers, question="exports zebra", **extra):
    return env.client.post("/query", json={"question": question, **extra}, headers=headers)


def test_two_users_same_question_different_passages(env):
    public = ask(env, env.user("alice")).json()
    finance = ask(env, env.user("frank", "finance")).json()
    assert [p["doc_id"] for p in public["passages"]] == ["open"]
    assert [p["doc_id"] for p in finance["passages"]] == ["open", "finance"]
    assert [p["n"] for p in finance["passages"]] == [1, 2]


def test_forbidden_match_looks_exactly_like_no_match(env):
    headers = env.user("alice")
    forbidden = ask(env, headers, "zebra")
    missing = ask(env, headers, "quokka")
    assert forbidden.status_code == missing.status_code == 200
    assert forbidden.json() == missing.json()
    assert forbidden.json()["passages"] == [] and forbidden.json()["answer"] is None


def test_reply_holds_nothing_about_candidates_or_withheld_text(env):
    body = ask(env, env.user("alice")).json()
    assert set(body) == {"arm", "k", "version", "passages", "answer", "notice"}
    assert set(body["passages"][0]) == {
        "n",
        "doc_id",  # no chunk id: a gap in the numbers would show where hidden passages sit
        "title",
        "url",
        "heading_path",
        "text",
    }
    assert "finance" not in json.dumps(body) and "zebra" not in json.dumps(body)


def test_revoked_group_applies_on_the_next_request(env):
    headers = env.user("frank", "finance")
    assert ask(env, headers, "zebra").json()["passages"]
    next(iter(env.users.records.values())).groups.discard("finance")
    assert ask(env, headers, "zebra").json()["passages"] == []


def test_audit_line_has_the_hash_and_not_the_question(env):
    headers = env.user("alice")
    reply = ask(env, headers, "exports secretword", version="v1", arm="bm25")
    (line,) = env.audit()
    assert line["question_sha256"] == hashlib.sha256(b"exports secretword").hexdigest()
    assert line["chunk_ids"] == ["open#0"] and line["version"] == "v1" and line["arm"] == "bm25"
    assert line["request_id"] == reply.headers["x-request-id"]
    assert line["user_id"] and line["time"]
    assert "secretword" not in env.settings.audit_log.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "body",
    [
        {"question": "x" * 1001},
        {"question": "   "},
        {"question": "a", "k": 0},
        {"question": "a", "k": 11},
        {"question": "a", "arm": "magic"},
        {"question": "a", "version": "../etc"},
    ],
)
def test_bad_query_input_is_rejected(env, body):
    assert env.client.post("/query", json=body, headers=env.user("alice")).status_code == 422


def test_versions_and_pinning(env):
    headers = env.user("alice")
    listed = env.client.get("/versions", headers=headers).json()
    assert [(v["version"], v["current"]) for v in listed] == [("v1", False), ("v2", True)]
    assert "n_chunks" not in listed[0]  # a corpus total counts documents the user cannot read
    assert ask(env, headers, version="v1").json()["version"] == "v1"
    assert env.service.pins[-1] == "v1"
    assert ask(env, headers, version="v9").status_code == 404


def test_server_errors_are_generic_and_carry_the_request_id(tmp_path):
    class Broken(FakeService):
        def query(self, *args, **kwargs):
            raise RuntimeError("path C:/secret/index is broken")

        def current_version(self):
            raise FileNotFoundError("no index")

    env = make_env(tmp_path, service=Broken())
    reply = ask(env, env.user("alice"))
    assert reply.status_code == 500
    assert reply.json() == {
        "detail": "Internal server error",
        "request_id": reply.headers["x-request-id"],
    }
    assert reply.headers["x-content-type-options"] == "nosniff"
    assert env.client.get("/readyz").status_code == 503


def test_readyz(env):
    assert env.client.get("/readyz").json() == {"status": "ready"}


def test_results_allowlist(env):
    headers = env.user("alice")
    env.settings.results_dir.mkdir()
    (env.settings.results_dir / "acl_audit.json").write_text(
        '{"checked": 3, "examples": [{"chunk_id": "finance#0"}]}', encoding="utf-8"
    )
    for hidden in ("private", "nightly"):
        (env.settings.results_dir / f"{hidden}.json").write_text('{"k": 1}', encoding="utf-8")
    ok = env.client.get("/results/acl_audit", headers=headers)
    assert ok.json() == {"checked": 3}
    assert env.client.get("/results/scan", headers=headers).status_code == 404
    for name in (
        "private",
        "nightly",  # its error text can name files and withdrawn documents
        "acl_audit.json",
        "..%2Fprivate",
        "..%5Cprivate",
        "%2E%2E",
        "....//private",
        "C:%5Cwindows",
    ):
        assert env.client.get(f"/results/{name}", headers=headers).status_code == 404, name
    assert env.client.get("/results/acl_audit").status_code == 401


def test_unreadable_restrictions_serve_nothing(tmp_path):
    class Lost(FakeService):
        def restrictions_fingerprint(self):
            raise RestrictionsError("no C:/secret/restrictions.json")

    env = make_env(tmp_path, service=Lost())
    reply = ask(env, env.user("alice"))
    assert reply.status_code == 503 and "secret" not in reply.text
    assert env.client.get("/readyz").status_code == 503


def test_not_ready_when_the_live_version_cannot_be_read(tmp_path):
    class Old(FakeService):
        def versions(self):
            return []

    assert make_env(tmp_path, service=Old()).client.get("/readyz").status_code == 503


def test_not_ready_when_the_live_index_needs_a_model_this_install_lacks(tmp_path, monkeypatch):
    class Real(FakeService):
        def versions(self):
            return [replace(m, embed_model="BAAI/bge") for m in super().versions()]

    client = make_env(tmp_path, service=Real()).client
    monkeypatch.setattr("docintel.api.app.find_spec", lambda name: None)
    assert client.get("/readyz").status_code == 503
    monkeypatch.setattr("docintel.api.app.find_spec", lambda name: object())
    assert client.get("/readyz").status_code == 200


def wait_until_ready(client):
    deadline = time.monotonic() + 10
    while client.get("/readyz").status_code != 200:
        assert time.monotonic() < deadline, "never became ready"
        time.sleep(0.01)


def test_not_ready_until_warm_but_alive_meanwhile(tmp_path):
    loaded = threading.Event()
    with make_env(tmp_path, warm=lambda: loaded.wait(10)).client as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        loaded.set()
        wait_until_ready(client)


def test_a_question_during_start_up_is_told_to_come_back(tmp_path):
    loaded = threading.Event()
    env = make_env(tmp_path, warm=lambda: loaded.wait(10))
    with env.client as client:
        headers = env.user("alice")
        reply = ask(env, headers)
        assert reply.status_code == 503 and reply.headers["Retry-After"] == "5"
        assert client.post("/query", json={"question": "x"}).status_code == 401
        loaded.set()
        wait_until_ready(client)
        assert ask(env, headers).status_code == 200


def test_a_failed_start_does_not_ask_the_user_to_wait(tmp_path):
    failed = threading.Event()

    def warm():
        failed.set()
        raise OSError("no index yet")

    env = make_env(tmp_path, warm=warm)
    with env.client:
        headers = env.user("alice")
        assert failed.wait(5)
        deadline = time.monotonic() + 5
        while ask(env, headers).status_code != 200:
            assert time.monotonic() < deadline, "still told to wait"


def test_a_failed_warm_up_is_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr("docintel.api.app.WARM_RETRY_SECONDS", 0.01)
    tries = []

    def warm():
        tries.append(1)
        if len(tries) < 3:
            raise OSError("no index yet")

    with make_env(tmp_path, warm=warm).client as client:
        wait_until_ready(client)
    assert len(tries) == 3
