"""Fakes shared by the API tests, and a check that the fakes behave like the contract."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field

import bcrypt
import pytest
from fastapi.testclient import TestClient

from docintel.api import create_app
from docintel.api.answer import passages_only
from docintel.config import Settings
from docintel.contracts import Hit, IndexManifest, Principal, QueryResult
from docintel.index_format import UnknownVersionError

SECRET = "t" * 40
PASSWORD = "correct-horse-battery"

# Four rounds keep the hashing real and the suite fast.
_gensalt = bcrypt.gensalt


@pytest.fixture(autouse=True)
def fast_bcrypt(monkeypatch):
    monkeypatch.setattr(bcrypt, "gensalt", lambda rounds=4, prefix=b"2b": _gensalt(4, prefix))


@dataclass
class Record:
    user_id: str
    display_name: str
    password_hash: str
    groups: set[str] = field(default_factory=lambda: {"public"})
    account_id: str = field(default_factory=lambda: uuid.uuid4().hex)


class FakeUsers:
    def __init__(self):
        self.records: dict[str, Record] = {}

    def get(self, user_id):
        return self.records[user_id]

    def principal(self, user_id):
        record = self.records[user_id]
        return Principal(user_id, frozenset(record.groups))

    def add_user(self, user_id, display_name, password_hash):
        if user_id in self.records:
            raise ValueError("exists")
        self.records[user_id] = Record(user_id, display_name, password_hash)


def hit(chunk_id, text, score=1.0):
    doc = chunk_id.split("#")[0]
    return Hit(chunk_id, score, doc, doc.title(), f"https://example.org/{doc}", ("Top",), text)


CORPUS = [
    (hit("open#0", "Exports write parquet files."), {"public"}),
    (hit("finance#0", "Salary ledger zebra figures."), {"finance"}),
]


class FakeService:
    def __init__(self):
        self.pins: list[str | None] = []
        self.fingerprint = "r0"
        self.named: set[str] = set()

    def restrictions_fingerprint(self):
        return self.fingerprint

    def named_users(self):
        return self.named

    def query(self, question, principal, *, arm="hybrid_score_weighted", k=5, pin=None):
        if pin not in (None, "v1", "v2"):
            raise UnknownVersionError(pin)
        self.pins.append(pin)
        words = question.lower().split()
        allowed = [h for h, groups in CORPUS if groups & principal.groups]
        hits = tuple(h for h in allowed if any(w in h.text.lower() for w in words))[:k]
        return QueryResult(
            principal.user_id,
            question,
            arm,
            k,
            pin or "v2",
            hits,
            frozenset(h.chunk_id for h in allowed),
        )

    def versions(self):
        return [
            IndexManifest(v, "hash-4", "1", 4, "heading", 2, "sha", "2026-01-01T00:00:00Z")
            for v in ("v1", "v2")
        ]

    def current_version(self):
        return "v2"


@dataclass
class Env:
    client: TestClient
    users: FakeUsers
    service: FakeService
    settings: Settings

    def register(self, name, password=PASSWORD):
        return self.client.post("/auth/register", json={"username": name, "password": password})

    def login(self, name, password=PASSWORD):
        return self.client.post("/auth/login", data={"username": name, "password": password})

    def user(self, name, *groups):
        """Register, grant extra groups server side, and return the auth header."""
        uid = self.register(name).json()["user_id"]
        self.users.records[uid].groups.update(groups)
        return {"Authorization": f"Bearer {self.login(name).json()['access_token']}"}

    def audit(self):
        text = self.settings.audit_log.read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]


def make_env(tmp_path, service=None, answerer=passages_only, settings=None, **kwargs):
    tmp_path.mkdir(exist_ok=True)
    settings = Settings(
        **(settings or {}),
        _env_file=None,
        jwt_secret_key=SECRET,
        audit_log=tmp_path / "logs" / "audit.jsonl",
        results_dir=tmp_path / "results",
    )
    users, service = FakeUsers(), service or FakeService()
    app = create_app(service, users, answerer, settings, **kwargs)
    return Env(TestClient(app, raise_server_exceptions=False), users, service, settings)


def test_fake_service_filters_by_group():
    public = FakeService().query("zebra", Principal("u", frozenset({"public"})))
    assert public.hits == ()
