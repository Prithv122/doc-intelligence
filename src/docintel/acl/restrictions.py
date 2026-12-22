"""Restrictions that apply to every index version, read on every query.

Rules stored inside a version cannot change, so on their own they would let a pinned
version serve what has since been cut off. A restriction is keyed by document and can
only narrow: a chunk is readable if its version's rule allows the user and, when its
document is listed here, the restriction allows the user too. Both lists empty withdraws
the document from everyone.

    {"<doc_id>": {"allow_groups": [...], "allow_users": [...]}}

A file that is missing, or cannot be read or understood, stops every query. Ignoring it,
or any entry in it, could hand out what someone meant to withdraw. No restrictions is an
empty object, written by an index build or by `docintel acl init`.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from docintel.contracts import Principal

from .files import atomic_write, file_lock, retry_while_busy
from .rules import allowed

RESTRICTIONS_FILE = "restrictions.json"
_KEYS = {"allow_groups", "allow_users"}


class RestrictionsError(RuntimeError):
    """The restrictions file is unreadable or malformed. A server fault, not a bad request."""


@dataclass(frozen=True)
class Restriction:
    allow_groups: frozenset[str] = frozenset()
    allow_users: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Restrictions:
    """The file as it was at one moment."""

    rules: Mapping[str, Restriction]
    fingerprint: str
    """Changes whenever the file's content does."""


def restriction_mask(
    principal: Principal, doc_ids: Sequence[str], rules: Mapping[str, Restriction]
) -> np.ndarray:
    """False where a restriction on the row's document shuts the principal out."""
    return np.fromiter(
        ((rule := rules.get(doc)) is None or allowed(principal, rule) for doc in doc_ids),
        dtype=bool,
        count=len(doc_ids),
    )


class RestrictionStore:
    """Safe across threads and processes: changes take a file lock, reads need none."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._raw: bytes | None = None
        self._current: Restrictions | None = None

    def snapshot(self) -> Restrictions:
        """Raises `RestrictionsError` rather than return anything it is unsure of."""
        with self._lock:
            try:
                raw = retry_while_busy(self.path.read_bytes)
            except FileNotFoundError:
                raise RestrictionsError(
                    f"no {self.path}: if nothing should be restricted, create it with "
                    f'`docintel acl init --index-dir "{self.path.parent}"`'
                ) from None
            except OSError as exc:
                raise RestrictionsError(f"cannot read {self.path}: {exc}") from exc
            if raw != self._raw:
                rules = self._parse(raw)
                self._current = Restrictions(MappingProxyType(rules), _fingerprint(raw))
                self._raw = raw
            return self._current

    def create(self) -> bool:
        """Writes an empty file unless there already is one. True if it wrote."""
        with self._lock, file_lock(self.path):
            if self.path.exists():
                return False
            self._save({})
            return True

    def restrict(
        self,
        doc_id: str,
        *,
        allow_groups: Iterable[str] = (),
        allow_users: Iterable[str] = (),
    ) -> None:
        """Replaces any restriction on `doc_id`. With neither argument, nobody may read it.
        The id is not checked against an index: a misspelt one restricts nothing."""
        if not doc_id:
            raise ValueError("doc_id must not be empty")
        if isinstance(allow_groups, str) or isinstance(allow_users, str):
            raise ValueError("allow_groups and allow_users take a collection of names")
        with self._lock, file_lock(self.path):
            rules = dict(self.snapshot().rules)
            rules[doc_id] = Restriction(frozenset(allow_groups), frozenset(allow_users))
            self._save(rules)

    def clear(self, doc_id: str) -> None:
        """Removes the restriction, leaving each version's own rules."""
        with self._lock, file_lock(self.path):
            rules = dict(self.snapshot().rules)
            if rules.pop(doc_id, None) is not None:
                self._save(rules)

    def _parse(self, raw: bytes) -> dict[str, Restriction]:
        def no_repeats(pairs):
            # JSON keeps the last of two equal keys, which could be the wider one.
            if len({key for key, _ in pairs}) != len(pairs):
                raise ValueError("a key appears twice")
            return dict(pairs)

        def names(value) -> frozenset[str]:
            if not isinstance(value, list) or not all(isinstance(n, str) for n in value):
                raise ValueError("allow_groups and allow_users must be lists of strings")
            return frozenset(value)

        try:
            data = json.loads(raw.decode("utf-8"), object_pairs_hook=no_repeats)
            if not isinstance(data, dict):
                raise ValueError("the top level must be an object keyed by doc_id")
            rules = {}
            for doc_id, entry in data.items():
                if not isinstance(entry, dict) or set(entry) != _KEYS:
                    raise ValueError(f"{doc_id!r} must have exactly {sorted(_KEYS)}")
                rules[doc_id] = Restriction(
                    names(entry["allow_groups"]), names(entry["allow_users"])
                )
        except (ValueError, RecursionError) as exc:
            raise RestrictionsError(f"malformed {self.path}: {exc}") from exc
        return rules

    def _save(self, rules: Mapping[str, Restriction]) -> None:
        data = {
            doc: {"allow_groups": sorted(r.allow_groups), "allow_users": sorted(r.allow_users)}
            for doc, r in sorted(rules.items())
        }
        atomic_write(self.path, (json.dumps(data, indent=2) + "\n").encode("utf-8"))


def _fingerprint(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()
