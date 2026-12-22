"""The server-side user store: one JSON file.

Group membership is read from here on every request and never from a token, so removing
a group takes effect on the next request. The password hash is stored and returned as an
opaque string; hashing and checking belong to the login code.
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from docintel.contracts import Principal

from .files import atomic_write, file_lock, retry_while_busy

PUBLIC_GROUP = "public"


@dataclass(frozen=True)
class User:
    user_id: str
    display_name: str
    groups: frozenset[str] = frozenset()
    password_hash: str = ""
    """Empty means no password has been set; login code must refuse such a user."""
    account_id: str = ""
    """Random per account, and carried in its tokens: a name registered again is another
    account."""

    def principal(self) -> Principal:
        return Principal(self.user_id, self.groups)


class UserStore:
    """Safe across threads and processes: changes take a file lock, reads need none."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._raw: bytes | None = None
        self._users: dict[str, User] = {}

    def get(self, user_id: str) -> User:
        """Raises `KeyError` for an unknown user."""
        with self._lock:
            return self._load()[user_id]

    def principal(self, user_id: str) -> Principal:
        return self.get(user_id).principal()

    def add_user(self, user_id: str, display_name: str, password_hash: str) -> User:
        """A new account can read public material only. Groups are granted separately."""
        if not user_id:
            raise ValueError("user_id must not be empty")
        with self._lock, file_lock(self.path):
            users = dict(self._load())
            if user_id in users:
                raise ValueError(f"user {user_id!r} already exists")
            groups = frozenset({PUBLIC_GROUP})
            user = User(user_id, display_name, groups, password_hash, uuid.uuid4().hex)
            users[user_id] = user
            self._save(users)
            return user

    def set_groups(self, user_id: str, groups: Iterable[str]) -> User:
        """Replaces the user's groups. Raises `KeyError` for an unknown user."""
        with self._lock, file_lock(self.path):
            users = dict(self._load())
            old = users[user_id]
            user = replace(old, groups=frozenset(groups))
            users[user_id] = user
            self._save(users)
            return user

    def _load(self) -> dict[str, User]:
        # The bytes are compared, not the modification time: two writes inside one clock
        # tick can leave the time and size unchanged, and a missed revocation is a leak.
        try:
            raw = retry_while_busy(self.path.read_bytes)
        except FileNotFoundError:
            raw = b""
        if raw != self._raw:
            data = json.loads(raw)["users"] if raw else {}
            self._users = {
                uid: User(
                    uid,
                    row["display_name"],
                    frozenset(row["groups"]),
                    row["password_hash"],
                    row.get("account_id") or _derived_id(row["password_hash"]),
                )
                for uid, row in data.items()
            }
            self._raw = raw
        return self._users

    def _save(self, users: dict[str, User]) -> None:
        data = {
            "users": {
                uid: {
                    "display_name": u.display_name,
                    "groups": sorted(u.groups),
                    "password_hash": u.password_hash,
                    "account_id": u.account_id,
                }
                for uid, u in sorted(users.items())
            }
        }
        atomic_write(self.path, (json.dumps(data, indent=2) + "\n").encode("utf-8"))


def _derived_id(password_hash: str) -> str:
    """For an account stored before ids existed. The hash is salted, so it differs when the
    name is registered again. No password means no login, and no id."""
    return hashlib.sha256(password_hash.encode("utf-8")).hexdigest()[:32] if password_hash else ""
