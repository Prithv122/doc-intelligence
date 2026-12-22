from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
import pytest

from docintel.api.throttle import Throttle
from test_api_support import PASSWORD, SECRET, fast_bcrypt, make_env  # noqa: F401


@pytest.fixture
def env(tmp_path):
    return make_env(tmp_path)


def token(sub, *, minutes=5, key=SECRET, aid="", **extra):
    claims = {"sub": sub, "aid": aid, **extra}
    if minutes is not None:
        claims["exp"] = datetime.now(UTC) + timedelta(minutes=minutes)
    return {"Authorization": f"Bearer {jwt.encode(claims, key, algorithm='HS256')}"}


def test_register_login_me(env):
    assert env.register("alice").status_code == 201
    reply = env.login("Alice")
    assert reply.status_code == 200
    body = reply.json()
    assert set(body) == {"access_token", "token_type"} and body["token_type"] == "bearer"
    claims = jwt.decode(body["access_token"], SECRET, algorithms=["HS256"])
    assert set(claims) == {"sub", "aid", "exp"}
    assert claims["sub"] == "alice"
    me = env.client.get("/me", headers={"Authorization": f"Bearer {body['access_token']}"}).json()
    assert me == {"user_id": claims["sub"], "display_name": "alice", "groups": ["public"]}


def test_register_ignores_requested_groups_and_refuses_duplicates(env):
    reply = env.client.post(
        "/auth/register", json={"username": "eve", "password": PASSWORD, "groups": ["finance"]}
    )
    assert reply.status_code in (201, 422)
    assert all(r.groups == {"public"} for r in env.users.records.values())
    env.register("bob")
    assert env.register("BOB").status_code == 409


def test_password_length_is_counted_in_bytes(env):
    assert env.register("a-short", "x" * 11).status_code == 422
    assert env.register("a-long", "x" * 73).status_code == 422
    assert env.register("a-wide", "é" * 37).status_code == 422  # 74 bytes, 37 characters
    assert env.register("a-edge", "é" * 36).status_code == 201


def test_validation_errors_do_not_echo_the_password(env):
    reply = env.register("carol", "hunter2")
    assert reply.status_code == 422 and "hunter2" not in reply.text


def test_unknown_user_and_wrong_password_look_the_same(env, monkeypatch):
    env.register("alice")
    calls = []
    from docintel.api import auth

    real = auth.verify_password
    monkeypatch.setattr(auth, "verify_password", lambda p, h: calls.append(h) or real(p, h))
    wrong = env.login("alice", "not-the-password")
    unknown = env.login("nobody", "not-the-password")
    too_long = env.login("alice", "x" * 100)
    for reply in (wrong, unknown, too_long):
        assert reply.status_code == 401
        assert reply.json() == {"detail": "Incorrect username or password"}
        assert reply.headers["www-authenticate"] == "Bearer"
    assert len(calls) == 3


def test_reserved_names_and_accounts_without_a_password(tmp_path):
    env = make_env(tmp_path, reserved_names={"ada"})
    assert env.register("Ada").status_code == 409
    env.users.add_user("eve", "Eve", "")
    assert env.login("eve", "").status_code in (401, 422)
    assert env.login("eve", "any-password-here").status_code == 401


def test_login_throttled_per_account_and_address(env):
    env.register("alice")
    codes = [env.login("alice", "not-the-password").status_code for _ in range(12)]
    assert codes[:10] == [401] * 10 and codes[10:] == [429] * 2
    blocked = env.login("alice")
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) >= 1
    spray = [env.login(f"user{i}", "not-the-password").status_code for i in range(18)]
    assert spray[-1] == 429


def test_throttle_window_resets_and_memory_is_bounded():
    now = [0.0]
    throttle = Throttle(limit=2, window_s=60, max_keys=5, clock=lambda: now[0])
    assert [throttle.hit("a") for _ in range(3)] == [0, 0, 60]
    now[0] = 61
    assert throttle.hit("a") == 0
    for i in range(100):
        throttle.hit(str(i))
    assert len(throttle) <= 5


def test_bad_tokens_get_401(env):
    env.register("alice")
    uid = next(iter(env.users.records))
    aid = env.users.records[uid].account_id
    bad = [
        {},
        {"Authorization": "Bearer nonsense"},
        token(uid, aid=aid, minutes=-1),
        token(uid, aid=aid, key="z" * 40),
        token(uid, aid=aid, minutes=None),
        token(7, aid=aid),
        token("nobody", aid=aid),
        token(uid, aid="another-account"),
    ]
    for headers in bad:
        assert env.client.get("/me", headers=headers).status_code == 401, headers
        reply = env.client.post("/query", json={"question": "exports"}, headers=headers)
        assert reply.status_code == 401
    assert env.client.get("/me", headers=token(uid, aid=aid)).status_code == 200


def test_groups_in_a_token_are_ignored(env):
    env.register("alice")
    uid = next(iter(env.users.records))
    headers = token(uid, aid=env.users.records[uid].account_id, groups=["finance"])
    reply = env.client.post("/query", json={"question": "zebra"}, headers=headers)
    assert reply.json()["passages"] == []


def test_deleted_user_with_a_valid_token_gets_401(env):
    headers = env.user("alice")
    env.users.records.clear()
    assert env.client.get("/me", headers=headers).status_code == 401
    assert env.client.get("/versions", headers=headers).status_code == 401


def test_request_id_is_accepted_only_when_safe(env):
    ok = env.client.get("/healthz", headers={"X-Request-ID": "abc-123"})
    assert ok.headers["x-request-id"] == "abc-123"
    for bad in ("a b", "x" * 65, "<script>", '{"a":1}'):
        reply = env.client.get("/healthz", headers={"X-Request-ID": bad})
        assert reply.headers["x-request-id"] != bad


def test_security_headers_and_no_cors(env):
    reply = env.client.get("/healthz", headers={"Origin": "https://evil.example"})
    assert reply.json() == {"status": "ok"}
    assert reply.headers["x-content-type-options"] == "nosniff"
    assert reply.headers["x-frame-options"] == "DENY"
    assert reply.headers["cache-control"] == "no-store"
    assert "default-src 'none'" in reply.headers["content-security-policy"]
    assert "access-control-allow-origin" not in reply.headers


def test_body_size_cap(env):
    big = b'{"question": "' + b"a" * 20_000 + b'"}'
    reply = env.client.post("/query", content=big, headers={"Content-Type": "application/json"})
    assert reply.status_code == 413
    chunked = env.client.post(
        "/query",
        content=iter([big[:9000], big[9000:]]),
        headers={"Content-Type": "application/json"},
    )
    assert chunked.status_code == 413


def test_unknown_methods_do_not_create_metric_series(tmp_path):
    env = make_env(tmp_path, settings={"metrics_anonymous": True})
    assert env.client.request("BREW", "/healthz").status_code == 405
    assert "BREW" not in env.client.get("/metrics").text


def test_metrics_token(tmp_path):
    env = make_env(tmp_path, metrics_token="scrape-me")
    assert env.client.get("/metrics").status_code == 401
    reply = env.client.get("/metrics", headers={"Authorization": "Bearer scrape-me"})
    assert reply.status_code == 200 and "http_requests_total" in reply.text
