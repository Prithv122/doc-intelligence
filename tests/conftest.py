"""Shared fixtures: the 12-document mini corpus, its rules, users and a built index.

Imports of the package happen inside the fixtures so that a broken module fails only the
tests that use it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

MINI = Path(__file__).parent / "fixtures" / "mini_corpus"
SEED = 48
ARMS = ("bm25", "dense", "hybrid", "hybrid_score_weighted")
KS = (5, 10)


def _rows(name: str) -> list[dict]:
    lines = (MINI / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.fixture(scope="session")
def documents():
    from docintel.contracts import Document

    return [Document.from_dict(row) for row in _rows("documents.jsonl")]


@pytest.fixture(scope="session")
def questions() -> list[dict]:
    return _rows("questions.jsonl")


@pytest.fixture(scope="session")
def chunks(documents):
    from docintel._vendor.rag.chunking import chunk_corpus

    return chunk_corpus(documents, "heading")


@pytest.fixture(scope="session")
def acls(chunks):
    """The expected rules, derived from the generator and not read back from the index."""
    from docintel.acl import generate_acls

    return generate_acls(chunks, SEED)


@pytest.fixture(scope="session")
def principals():
    from docintel.acl import generate_users

    return {u.user_id: u.principal() for u in generate_users(SEED)}


@pytest.fixture(scope="session")
def index_dir(tmp_path_factory, documents):
    from docintel.acl import generate_acls
    from docintel.fixtures import HashEmbedder
    from docintel.index_pipeline import build_index

    path = tmp_path_factory.mktemp("index")
    build_index(
        documents,
        lambda cs: generate_acls(cs, SEED),
        HashEmbedder(64),
        "v1",
        path,
        embed_version="1",
    )
    return path


@pytest.fixture
def service(index_dir):
    from docintel.fixtures import HashEmbedder
    from docintel.query_pipeline import IndexQueryService

    return IndexQueryService(index_dir, lambda m: HashEmbedder(m.embed_dim))
