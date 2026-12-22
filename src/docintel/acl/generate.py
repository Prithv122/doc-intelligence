"""Synthetic users and rules, generated from a seed. The source documents are public.

Each decision is a hash of the seed and the thing decided, so a chunk keeps its rule when
other documents are added, removed or reordered.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from typing import Protocol

from docintel.contracts import ChunkACL

from .users import PUBLIC_GROUP, User

TOOL_GROUPS = {"duckdb": "duckdb", "dbt": "analytics", "dagster": "platform"}
ADMIN = "ada"
SPECIALISTS = {"duckdb": "bruno", "dbt": "carla", "dagster": "dmitri"}
PUBLIC_DOC_SHARE = 0.25
OVERRIDE_SHARE = 0.10


class _Chunk(Protocol):
    chunk_id: str
    doc_id: str
    tool: str


def _draw(seed: int, purpose: str, key: str) -> float:
    """A number in [0, 1) fixed by the seed, the purpose and the key."""
    digest = hashlib.sha256(f"{seed}\0{purpose}\0{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def generate_acls(chunks: Iterable[_Chunk], seed: int) -> dict[str, ChunkACL]:
    """Documents are public or limited to their tool's group. About a tenth of chunks carry
    a narrower rule naming individual users only. An unknown tool is readable by nobody."""
    rules: dict[str, ChunkACL] = {}
    for chunk in chunks:
        cid = chunk.chunk_id
        group = TOOL_GROUPS.get(chunk.tool)
        if group is None:
            rules[cid] = ChunkACL(cid)
        elif _draw(seed, "override", cid) < OVERRIDE_SHARE:
            users = {ADMIN}
            if _draw(seed, "specialist", cid) < 0.5:
                users.add(SPECIALISTS[chunk.tool])
            rules[cid] = ChunkACL(cid, allow_users=frozenset(users), label="restricted")
        elif _draw(seed, "public", chunk.doc_id) < PUBLIC_DOC_SHARE:
            rules[cid] = ChunkACL(cid, frozenset({PUBLIC_GROUP}), label="public")
        else:
            rules[cid] = ChunkACL(cid, frozenset({group}), label="tool")
    return rules


def generate_users(seed: int) -> list[User]:
    """Six users over four groups. No password is set.

    The shapes are fixed so every seed covers the same cases: everything, one tool (three
    times), public only, and nothing at all. `seed` is accepted so the caller records one
    seed for users and rules together; it changes nothing here.
    """
    every = {PUBLIC_GROUP, *TOOL_GROUPS.values()}
    shapes = [
        (ADMIN, "Ada", every),
        (SPECIALISTS["duckdb"], "Bruno", {PUBLIC_GROUP, TOOL_GROUPS["duckdb"]}),
        (SPECIALISTS["dbt"], "Carla", {PUBLIC_GROUP, TOOL_GROUPS["dbt"]}),
        (SPECIALISTS["dagster"], "Dmitri", {PUBLIC_GROUP, TOOL_GROUPS["dagster"]}),
        ("eve", "Eve", {PUBLIC_GROUP}),
        ("frank", "Frank", set()),
    ]
    return [User(uid, name, frozenset(groups)) for uid, name, groups in shapes]
