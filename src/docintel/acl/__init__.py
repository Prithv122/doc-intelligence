"""Who may read which chunk. Shared by the index and query pipelines.

The rule is the same everywhere: a user reads a chunk if the chunk names the user or one
of the user's groups. Everything else is denied, including a chunk with no entry at all.
Live restrictions per document can then narrow this for every index version.
No group is implicit: `public` counts only when the user store lists it for the user.
"""

from .generate import generate_acls, generate_users
from .restrictions import (
    RESTRICTIONS_FILE,
    Restriction,
    Restrictions,
    RestrictionsError,
    RestrictionStore,
    restriction_mask,
)
from .rules import allowed, allowed_mask
from .users import PUBLIC_GROUP, User, UserStore

__all__ = [
    "PUBLIC_GROUP",
    "RESTRICTIONS_FILE",
    "Restriction",
    "RestrictionStore",
    "Restrictions",
    "RestrictionsError",
    "User",
    "UserStore",
    "allowed",
    "allowed_mask",
    "generate_acls",
    "generate_users",
    "restriction_mask",
]
