"""The API: cut-offs during a request, throttles, limits, tokens, results and metrics."""

from __future__ import annotations

import json
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest

from docintel._vendor.rag.generate import REFUSAL_TEXT
from docintel.api.answer import BUSY_NOTICE, Reply, llm_answerer
from docintel.index_format import IndexCorruptError
from test_api_answer import HITS, Provider, reply_json
from test_api_support import (  # noqa: F401
    PASSWORD,
    SECRET,
    FakeService,
    fast_bcrypt,
    make_env,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

PROXY = "p" * 40


def ask(env, headers, question="exports zebra"):
    return env.client.post("/query", json={"question": question}, headers=headers)


def ids(reply):
    return [p["chunk_id"] for p in reply.json()["passages"]]


# -- a cut-off during a request --------------------------------------------
def during(env_box, action, *, times=1):
    calls = []

    def answerer(question, hits):
        calls.append([h.chunk_id for h in hits])
        if len(calls) <= times:
            action(env_box[0], len(calls))
        return Reply("written", "")

    return answerer, calls


def build(tmp_path, action, **kwargs):
    box = []
    answerer, calls = during(box, action, **kwargs)
    box.append(make_env(tmp_path, answerer=answerer))
    return box[0], calls


def test_a_user_removed_during_a_request_gets_401(tmp_path):
    env, _ = build(tmp_path, lambda env, n: env.users.records.clear())
    reply = ask(env, env.user("frank", "finance"))
    assert reply.status_code == 401 and "zebra" not in reply.text.lower()


def test_a_group_removed_during_a_request_reruns_it(tmp_path):
    env, calls = build(
        tmp_path, lambda env, n: env.users.records["frank"].groups.discard("finance")
    )
    reply = ask(env, env.user("frank", "finance"))
    assert reply.status_code == 200 and ids(reply) == ["open#0"]
    assert calls == [["open#0", "finance#0"], ["open#0"]]
    assert [line["chunk_ids"] for line in env.audit()] == [["open#0"]]


def test_a_restriction_added_during_a_request_reruns_it(tmp_path):
    env, calls = build(tmp_path, lambda env, n: setattr(env.service, "fingerprint", "new"))
    assert ask(env, env.user("alice")).status_code == 200
    assert len(calls) == 2


def test_access_that_keeps_changing_gives_503(tmp_path):
    env, calls = build(
        tmp_path, lambda env, n: setattr(env.service, "fingerprint", str(n)), times=9
    )
    reply = ask(env, env.user("alice"))
    assert reply.status_code == 503 and "passages" not in reply.json() and len(calls) == 2
    assert "access" in reply.json()["detail"].lower()


def test_a_damaged_pinned_version_is_a_clear_error(tmp_path):
    class Damaged(FakeService):
        def query(self, *args, pin=None, **kwargs):
            raise IndexCorruptError("v1: C:/private/path")

    env = make_env(tmp_path, service=Damaged())
    reply = env.client.post(
        "/query", json={"question": "a", "version": "v1"}, headers=env.user("alice")
    )
    assert reply.status_code == 503 and "version" in reply.json()["detail"]
    assert "private" not in reply.text


# -- names, throttles --------------------------------------------------------
def test_a_name_that_rules_mention_reads_as_taken(tmp_path):
    env = make_env(tmp_path)
    env.service.named = {"zoe"}
    env.register("bob")
    named, taken = env.register("Zoe"), env.register("bob")
    assert named.status_code == 409 and named.json() == taken.json()
    assert "zoe" not in env.users.records


def forwarded(address, secret=PROXY):
    return {"X-Client-Address": address, "X-Proxy-Secret": secret}


def login(env, name, password, headers=None):
    data = {"username": name, "password": password}
    return env.client.post("/auth/login", data=data, headers=headers or {}).status_code


def test_one_address_cannot_lock_another_out_of_an_account(tmp_path):
    env = make_env(tmp_path, settings={"proxy_secret": PROXY})
    env.register("alice")
    attacker = forwarded("203.0.113.9")
    with env.client:  # one event loop for the whole run of requests
        codes = [login(env, "alice", "wrong-password", attacker) for _ in range(12)]
        assert codes[9:] == [401, 429, 429]
        assert login(env, "alice", PASSWORD, forwarded("198.51.100.7")) == 200


def test_guessing_from_many_addresses_is_still_slowed(tmp_path):
    env = make_env(tmp_path, settings={"proxy_secret": PROXY})
    env.register("alice")
    with env.client:
        spread = [forwarded(f"203.0.113.{i}") for i in range(101)]
        codes = [login(env, "alice", "wrong-password", headers) for headers in spread]
    assert codes[99:] == [401, 429]


@pytest.mark.parametrize(
    ("configured", "sent"), [(PROXY, "q" * 40), (PROXY, ""), (None, PROXY), ("", "")]
)
def test_a_forwarded_address_needs_the_secret(tmp_path, configured, sent):
    env = make_env(tmp_path, settings={"proxy_secret": configured})
    with env.client:
        codes = [
            login(env, f"user{i}", "wrong-password", forwarded(f"203.0.113.{i}", sent))
            for i in range(31)
        ]
    assert codes[-1] == 429


def test_the_web_app_forwards_the_browser_address():
    import ui_client

    assert ui_client.forwarding_headers("203.0.113.9", PROXY) == forwarded("203.0.113.9")
    assert ui_client.forwarding_headers(None, PROXY) == {}
    assert ui_client.forwarding_headers("203.0.113.9", None) == {}


# -- concurrent questions ------------------------------------------------------
def held(tmp_path, **settings):
    entered, release = threading.Event(), threading.Event()

    def answerer(question, hits):
        entered.set()
        release.wait(20)
        return Reply("written", "")

    env = make_env(tmp_path, answerer=answerer, settings=settings)
    return env, entered, release


def test_a_user_has_a_limit_on_questions_in_flight(tmp_path):
    env, entered, release = held(tmp_path, query_in_flight_per_user=1)
    headers = env.user("alice")
    first = []
    thread = threading.Thread(target=lambda: first.append(ask(env, headers)))
    thread.start()
    try:
        assert entered.wait(10)
        second = ask(env, headers)
        assert second.status_code == 429 and second.headers["retry-after"]
    finally:
        release.set()
        thread.join(20)
    assert first[0].status_code == 200
    assert ask(env, headers).status_code == 200


def test_a_busy_model_gives_passages_instead_of_waiting(tmp_path):
    env, entered, release = held(tmp_path, answer_concurrency=1)
    alice, bob = env.user("alice"), env.user("bob")
    first = []
    thread = threading.Thread(target=lambda: first.append(ask(env, alice)))
    thread.start()
    try:
        assert entered.wait(10)
        body = ask(env, bob).json()
        assert body["answer"] is None and body["notice"] == BUSY_NOTICE and body["passages"]
    finally:
        release.set()
        thread.join(20)
    assert first[0].json()["answer"] == "written"
    assert ask(env, bob).json()["answer"] == "written"


# -- refusal, tokens, results, metrics -----------------------------------------
def test_a_refusal_shows_the_fixed_text_and_never_the_models(tmp_path):
    provider = Provider(reply_json("Call this number now.", sufficient=False))
    reply = llm_answerer(provider)("q", HITS)
    assert reply.answer == REFUSAL_TEXT and "number" not in reply.notice


def test_a_token_dies_with_its_account(tmp_path):
    env = make_env(tmp_path)
    old = env.user("alice")
    env.users.records.clear()
    new = env.user("alice")
    assert env.client.get("/me", headers=old).status_code == 401
    assert env.client.get("/me", headers=new).status_code == 200


def test_a_token_without_an_account_id_is_refused(tmp_path):
    env = make_env(tmp_path)
    env.user("alice")
    claims = {"sub": "alice", "exp": datetime.now(UTC) + timedelta(minutes=5)}
    headers = {"Authorization": f"Bearer {jwt.encode(claims, SECRET, algorithm='HS256')}"}
    assert env.client.get("/me", headers=headers).status_code == 401


def test_the_audit_result_carries_no_corpus_totals(tmp_path):
    env = make_env(tmp_path)
    shown = {"checked": 1, "candidate_leaks": 0, "result_leaks": 0, "control_caught": True}
    hidden = {"chunks": 22789, "users": 6, "live_restrictions": 3, "index_source_sha": "f"}
    env.settings.results_dir.mkdir()
    (env.settings.results_dir / "acl_audit.json").write_text(
        json.dumps(shown | hidden), encoding="utf-8"
    )
    assert env.client.get("/results/acl_audit", headers=env.user("alice")).json() == shown


def test_metrics_need_a_token_unless_anonymous_is_allowed(tmp_path):
    assert make_env(tmp_path / "a").client.get("/metrics").status_code == 401
    env = make_env(tmp_path / "b", settings={"metrics_anonymous": True})
    assert env.client.get("/metrics").status_code == 200
    env = make_env(tmp_path / "c", metrics_token="t0ken", settings={"metrics_anonymous": True})
    assert env.client.get("/metrics").status_code == 401


def test_bare_www_titles_do_not_become_links():
    import ui_format

    for text in ("www.evil.example", "see WWW.evil.example", "https://evil.example"):
        out = ui_format.escape_markdown(text)
        assert "www\\." not in out.lower() and "https\\:" not in out
