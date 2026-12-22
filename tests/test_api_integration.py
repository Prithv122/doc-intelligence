"""The factory wired to the real user store and query service over a tiny index."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from docintel import acl
from docintel.api import build_app
from docintel.config import get_settings
from docintel.contracts import ChunkACL, Document
from docintel.fixtures import HashEmbedder
from docintel.index_pipeline import build_index
from test_api_support import PASSWORD, fast_bcrypt  # noqa: F401


def rules(chunks):
    return {
        c.chunk_id: ChunkACL(c.chunk_id, frozenset({"public" if c.tool == "open" else "finance"}))
        for c in chunks
    }


@pytest.fixture
def client(tmp_path, monkeypatch):
    docs = [
        Document(f"{tool}/a", tool, "a.md", tool, f"https://example.org/{tool}", text)
        for tool, text in (("open", "# Notes\n\nParquet export."), ("closed", "# Pay\n\nZebra."))
    ]
    build_index(docs, rules, HashEmbedder(), "v1", tmp_path / "index", embed_version="1")
    for name, value in {
        "JWT_SECRET_KEY": "k" * 40,
        "INDEX_DIR": tmp_path / "index",
        "USERS_PATH": tmp_path / "users.json",
        "AUDIT_LOG": tmp_path / "audit.jsonl",
        "ANSWER_PROVIDER": "none",
    }.items():
        monkeypatch.setenv(f"DOCINTEL_{name}", str(value))
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield TestClient(build_app())
    get_settings.cache_clear()


def test_register_query_revoke_and_delete(client, tmp_path):
    body = {"username": "Grace", "password": PASSWORD}
    assert client.post("/auth/register", json=body).json()["groups"] == ["public"]
    assert client.post("/auth/register", json=body).status_code == 409
    assert client.post("/auth/register", json={**body, "username": "ada"}).status_code == 409
    token = client.post("/auth/login", data=body).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    def titles():
        reply = client.post("/query", json={"question": "zebra export"}, headers=headers)
        assert reply.status_code == 200
        return {p["title"] for p in reply.json()["passages"]}

    store = acl.UserStore(tmp_path / "users.json")
    assert titles() == {"open"}
    store.set_groups("grace", ["public", "finance"])
    assert titles() == {"open", "closed"}
    store.set_groups("grace", ["public"])
    assert titles() == {"open"}
    (tmp_path / "users.json").write_text('{"users": {}}', encoding="utf-8")
    assert client.get("/me", headers=headers).status_code == 401


def test_the_factory_loads_the_index_before_any_question(client, monkeypatch):
    encoded = []
    encode = HashEmbedder.encode_query
    monkeypatch.setattr(
        HashEmbedder, "encode_query", lambda self, text: encoded.append(text) or encode(self, text)
    )
    assert client.get("/readyz").status_code == 503
    with client:
        deadline = time.monotonic() + 180  # imports torch when it is installed
        while client.get("/readyz").status_code != 200:
            assert time.monotonic() < deadline, "never became ready"
            time.sleep(0.01)
    assert len(encoded) == 1
