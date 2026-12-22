"""Identity: what the API needs from the user store, passwords, tokens and login names."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Protocol

import jwt

from .._vendor.auth.security import hash_password, verify_password
from ..config import Settings
from ..contracts import Principal

__all__ = [
    "MAX_PASSWORD_BYTES",
    "MIN_PASSWORD_BYTES",
    "UserRecord",
    "UserStore",
    "check_password",
    "create_token",
    "hash_password",
    "read_token",
    "user_id_for",
    "verify_password",
]

MIN_PASSWORD_BYTES = 12
MAX_PASSWORD_BYTES = 72
"""bcrypt reads no further than this."""


class UserRecord(Protocol):
    user_id: str
    display_name: str
    password_hash: str
    account_id: str


class UserStore(Protocol):
    """`docintel.acl.UserStore`, as far as the API uses it."""

    def get(self, user_id: str) -> UserRecord:
        """Raises `KeyError` for an unknown user."""
        ...

    def principal(self, user_id: str) -> Principal: ...

    def add_user(self, user_id: str, display_name: str, password_hash: str) -> object:
        """Create a user in the `public` group only. `ValueError` if the id exists."""
        ...


def user_id_for(username: str) -> str:
    """The login name is the user id, which is what access rules name.

    So a name that is deleted and registered again gets any rule written for the old one.
    """
    return username.strip().casefold()


def check_password(password: str, hashed: str) -> bool:
    """False, not an error, for input bcrypt refuses. Always costs one bcrypt check."""
    too_long = len(password.encode("utf-8")) > MAX_PASSWORD_BYTES
    try:
        matched = verify_password("" if too_long else password, hashed)
    except ValueError:
        return False
    return matched and not too_long


# The vendored token functions read the global settings; these use the injected ones and
# also insist that a token carries an expiry.
def create_token(user_id: str, account_id: str, settings: Settings) -> str:
    expires = datetime.now(UTC) + timedelta(minutes=settings.access_token_expire_minutes)
    claims = {"sub": user_id, "aid": account_id, "exp": expires}
    return jwt.encode(claims, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def read_token(token: str, settings: Settings) -> tuple[str, str] | None:
    """The user id and account id a valid token was issued to, else None."""
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "aid", "exp"]},
        )
        return claims["sub"], str(claims["aid"])
    except jwt.PyJWTError:
        return None
