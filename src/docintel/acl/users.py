"""The server-side user store: one JSON file.

Group membership is read from here on every request and never from a token, so removing
a group takes effect on the next request. The password hash is stored and returned as an
opaque string; hashing and checking belong to the login code.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from docintel.contracts import Principal

from .files import atomic_write, retry_while_busy

PUBLIC_GROUP = "public"


@dataclass(frozen=True)
class User:
    user_id: str
    display_name: str
    groups: frozenset[str] = frozenset()
    password_hash: str = ""
    """Empty means no password has been set; login code must refuse such a user."""

    def principal(self) -> Principal:
        return Principal(self.user_id, self.groups)


class UserStore:
    """Thread-safe within a process. Writers in two processes at once are not coordinated."""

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
        with self._lock:
            users = dict(self._load())
            if user_id in users:
                raise ValueError(f"user {user_id!r} already exists")
            user = User(user_id, display_name, frozenset({PUBLIC_GROUP}), password_hash)
            users[user_id] = user
            self._save(users)
            return user

    def set_groups(self, user_id: str, groups: Iterable[str]) -> User:
        """Replaces the user's groups. Raises `KeyError` for an unknown user."""
        with self._lock:
            users = dict(self._load())
            old = users[user_id]
            user = User(user_id, old.display_name, frozenset(groups), old.password_hash)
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
                uid: User(uid, row["display_name"], frozenset(row["groups"]), row["password_hash"])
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
                }
                for uid, u in sorted(users.items())
            }
        }
        atomic_write(self.path, (json.dumps(data, indent=2) + "\n").encode("utf-8"))
