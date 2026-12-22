import json

import numpy as np
import pytest

from docintel.acl import (
    Restriction,
    RestrictionsError,
    RestrictionStore,
    UserStore,
    allowed,
    allowed_mask,
    generate_acls,
    generate_users,
    restriction_mask,
)
from docintel.contracts import ChunkACL, Principal


def rule(chunk_id="c", groups=(), users=()):
    return ChunkACL(chunk_id, frozenset(groups), frozenset(users))


def test_allowed_by_group_or_user_and_denied_otherwise():
    p = Principal("u1", frozenset({"duckdb"}))
    assert allowed(p, rule(groups=["duckdb", "platform"]))
    assert allowed(p, rule(users=["u1"]))
    assert not allowed(p, rule(groups=["platform"], users=["u2"]))


def test_empty_rule_is_readable_by_nobody():
    assert not allowed(Principal("u1", frozenset({"public"})), rule())


def test_public_is_not_implicit():
    assert not allowed(Principal("u1"), rule(groups=["public"]))


def test_mask_denies_missing_entries():
    p = Principal("u1", frozenset({"g"}))
    mask = allowed_mask(p, ["a", "b", "c"], {"a": rule("a", ["g"]), "c": rule("c", ["h"])})
    assert mask.dtype == np.bool_
    assert mask.tolist() == [True, False, False]


def test_new_user_gets_only_public(tmp_path):
    store = UserStore(tmp_path / "users.json")
    store.add_user("kim", "Kim", "hash")
    assert store.get("kim").groups == frozenset({"public"})
    assert store.get("kim").password_hash == "hash"
    assert store.principal("kim") == Principal("kim", frozenset({"public"}))


def test_duplicate_and_unknown_users_are_errors(tmp_path):
    store = UserStore(tmp_path / "users.json")
    store.add_user("kim", "Kim", "h")
    with pytest.raises(ValueError):
        store.add_user("kim", "Other", "h2")
    with pytest.raises(KeyError):
        store.principal("nobody")
    with pytest.raises(ValueError):
        store.add_user("", "x", "h")


def test_revoking_a_group_takes_effect_on_the_next_read(tmp_path):
    path = tmp_path / "users.json"
    store = UserStore(path)
    store.add_user("kim", "Kim", "h")
    store.set_groups("kim", {"public", "duckdb"})
    other = UserStore(path)  # a second process changing the file
    assert store.principal("kim").groups == {"public", "duckdb"}
    other.set_groups("kim", {"public"})
    assert store.principal("kim").groups == {"public"}


def test_edit_by_hand_is_picked_up(tmp_path):
    path = tmp_path / "users.json"
    store = UserStore(path)
    store.add_user("kim", "Kim", "h")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["users"]["kim"]["groups"] = []
    path.write_text(json.dumps(data), encoding="utf-8")
    assert store.principal("kim").groups == frozenset()


def test_writes_leave_no_temp_files(tmp_path):
    store = UserStore(tmp_path / "users.json")
    for i in range(5):
        store.add_user(f"u{i}", "U", "h")
    assert {p.name for p in tmp_path.iterdir()} == {"users.json", "users.json.lock"}


def test_generated_users_cover_the_four_access_shapes():
    users = {u.user_id: u.groups for u in generate_users(48)}
    assert len(users) == 6
    every = {"public", "duckdb", "analytics", "platform"}
    assert set().union(*users.values()) == every
    assert every in users.values()
    assert frozenset({"public", "duckdb"}) in users.values()
    assert frozenset({"public"}) in users.values()
    assert frozenset() in users.values()


def test_generate_acls_is_deterministic_and_order_independent(chunks):
    assert generate_acls(chunks, 48) == generate_acls(list(reversed(chunks)), 48)
    assert generate_acls(chunks, 48) != generate_acls(chunks, 49)


def test_generated_rules_restrict_by_tool_with_stricter_overrides(chunks, acls, principals):
    assert set(acls) == {c.chunk_id for c in chunks}
    labels = {r.label for r in acls.values()}
    assert {"public", "tool", "restricted"} <= labels
    assert any(r.allow_users for r in acls.values())
    sees = {uid: {c for c, r in acls.items() if allowed(p, r)} for uid, p in principals.items()}
    assert sees["ada"] == set(acls)
    assert sees["frank"] == set()
    assert sees["eve"] == {c for c, r in acls.items() if r.label == "public"}
    assert sees["eve"] < sees["bruno"] < sees["ada"]


def test_override_share_is_about_a_tenth_on_a_large_set():
    class C:
        def __init__(self, i):
            self.chunk_id, self.doc_id, self.tool = f"duckdb/d{i}#0", f"duckdb/d{i}", "duckdb"

    rules = generate_acls([C(i) for i in range(4000)], 48)
    share = sum(r.label == "restricted" for r in rules.values()) / len(rules)
    assert 0.07 < share < 0.13


def test_unknown_tool_is_readable_by_nobody():
    class C:
        chunk_id, doc_id, tool = "x/a#0", "x/a", "unknown"

    r = generate_acls([C()], 48)["x/a#0"]
    assert not r.allow_groups and not r.allow_users


def test_restrictions_are_reread_and_written_atomically(tmp_path):
    path = tmp_path / "restrictions.json"
    store = RestrictionStore(path)
    with pytest.raises(RestrictionsError):
        store.snapshot()
    assert store.create() and not store.create()
    assert dict(store.snapshot().rules) == {}
    RestrictionStore(path).restrict("d/a", allow_groups=["g"])  # another process
    first = store.snapshot()
    assert first.rules["d/a"] == Restriction(frozenset({"g"}))
    store.restrict("d/b")
    assert store.snapshot().fingerprint != first.fingerprint
    store.clear("d/b")
    store.clear("never-listed")
    assert store.snapshot().fingerprint == first.fingerprint
    assert {p.name for p in tmp_path.iterdir()} == {"restrictions.json", "restrictions.json.lock"}


@pytest.mark.parametrize("kwargs", [{"doc_id": ""}, {"doc_id": "d", "allow_groups": "duckdb"}])
def test_a_mistyped_restriction_is_refused(tmp_path, kwargs):
    with pytest.raises(ValueError):
        RestrictionStore(tmp_path / "r.json").restrict(**kwargs)


def test_restriction_mask_only_touches_listed_documents():
    rules = {"d/a": Restriction(), "d/b": Restriction(allow_users=frozenset({"u"}))}
    mask = restriction_mask(Principal("u"), ["d/a", "d/b", "d/c"], rules)
    assert mask.tolist() == [False, True, True]
