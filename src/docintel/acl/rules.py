"""The access rule itself, for one chunk and for a whole index."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from docintel.contracts import ChunkACL, Principal


def allowed(principal: Principal, acl: ChunkACL) -> bool:
    return principal.user_id in acl.allow_users or not principal.groups.isdisjoint(acl.allow_groups)


def allowed_mask(
    principal: Principal, chunk_ids: Sequence[str], acls: Mapping[str, ChunkACL]
) -> np.ndarray:
    """Boolean mask over `chunk_ids`. A chunk without an entry is denied."""
    return np.fromiter(
        ((rule := acls.get(cid)) is not None and allowed(principal, rule) for cid in chunk_ids),
        dtype=bool,
        count=len(chunk_ids),
    )
