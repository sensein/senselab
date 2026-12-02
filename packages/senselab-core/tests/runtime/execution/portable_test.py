"""The senselab store identity and lease: a checksum with pydra's absence suffix, and the profile's lease bounds."""

import hashlib
from pathlib import Path

import pytest
from pool_stack_fixture import relabel_store
from senselab_core.kernel.identity import LogicalKey
from senselab_core.runtime.execution import portable, warm
from senselab_core.runtime.store import key_record
from senselab_core.testing.pools import POOL_PROFILE, migrate_pickle_cache
from senselab_worker.canonical import jcs_dumps

KEY = LogicalKey(
    task="t.score",
    task_version="1",
    backend="score",
    backend_version="1",
    model=None,
    params={},
    backend_params={},
    inputs={},
)
TRIPLES = [("values", 1, "silent"), ("values", 0, "silent")]
FORM = [["values", {"$int": "0"}, "silent"], ["values", {"$int": "1"}, "silent"]]
"""`TRIPLES` as a key's `absent` holds them: sorted, each index an `$int`."""
SUFFIX = "-absent-" + hashlib.sha256(jcs_dumps(FORM)).hexdigest()
"""pydra's absence suffix of `TRIPLES`: the hex sha256 of their canonical JSON form."""


@pytest.mark.logic
def test_a_checksum_with_an_absence_suffix_is_the_key_digest_plus_the_suffix_of_its_absent() -> None:
    """A key with `absent` matches its digest plus that suffix and nothing else; a key without one, its digest."""
    identity, digest, record = portable.SenselabIdentity(), KEY.digest(), key_record(KEY)
    assert isinstance(record, dict)
    suffixed = {**record, "absent": FORM}
    assert identity.check_key(digest + SUFFIX, suffixed)
    assert identity.check_key(digest, record)
    refused = [
        (digest, suffixed),
        (digest + SUFFIX, record),
        (digest + SUFFIX, {**record, "absent": FORM[::-1]}),
        (digest, {**record, "absent": []}),
        (digest + SUFFIX, {**record, "absent": "values"}),
        (digest + SUFFIX, {**record, "task_version": "2", "absent": FORM}),
    ]
    assert [identity.check_key(c, k) for c, k in refused] == [False] * len(refused)


@pytest.mark.logic
def test_a_job_with_absent_values_keys_its_entry_by_its_logical_key_and_their_triples() -> None:
    """The entry's key is the logical key's fields, plus `absent` only when pydra recorded absence triples."""
    assert portable.entry_key(KEY, []) == key_record(KEY)
    keyed = portable.entry_key(KEY, TRIPLES)
    assert keyed == {**key_record(KEY), "absent": FORM}  # type: ignore[dict-item]
    assert portable.SenselabIdentity().check_key(KEY.digest() + SUFFIX, keyed)


@pytest.mark.logic
@pytest.mark.parametrize(
    "name", ["senselab-identity@5", "senselab-identity@3", "senselab-identity@1", "pydra-identity@2", "other"]
)
def test_a_store_of_any_other_identity_is_refused_and_left_as_it_was(tmp_path: Path, name: str) -> None:
    """A store of a newer, older or foreign identity is refused naming both identities and the fix; untouched."""
    portable.open_store(tmp_path / "store", tmp_path / "work")
    header = relabel_store(tmp_path / "store", name)
    written = header.read_bytes()
    with pytest.raises(portable.StoreIdentityMismatch, match=f"{name}.*{portable.IDENTITY}.*new results root"):
        portable.open_store(tmp_path / "store", tmp_path / "work")
    assert header.read_bytes() == written


@pytest.mark.logic
def test_the_store_leases_are_bounded_by_the_profiles_lease_section(tmp_path: Path) -> None:
    """A session's store takes, beats and waits on its job leases as the profile's `lease` says, as its pool does."""
    bounds = warm.lease_settings(POOL_PROFILE, POOL_PROFILE.lease.attribute_delay_s)
    lease = POOL_PROFILE.lease
    assert (bounds.stale_after, bounds.renew_fraction, bounds.attribute_delay) == (
        lease.stale_after_s,
        lease.renew_fraction,
        lease.attribute_delay_s,
    )
    assert bounds.timeout == max(lease.wait_s, lease.stale_after_s + lease.attribute_delay_s)
    assert warm.settings(POOL_PROFILE, POOL_PROFILE.lease.attribute_delay_s).lease == bounds
    store = portable.open_store(tmp_path / "store", tmp_path / "work", bounds)
    assert store.lease_settings == bounds and store.lease_settings.holder == "anonymous"


@pytest.mark.contract
def test_migrating_a_pickle_cache_skips_every_slot_and_writes_nothing(tmp_path: Path) -> None:
    """A pydra cache's slots carry no logical key, so each is reported skipped and the store holds no entry."""
    store = portable.open_store(tmp_path / "store", tmp_path / "work")
    slots = migrate_pickle_cache(tmp_path / "cache", store)
    assert slots and {status for _, status in slots} == {"skipped"}
    assert all(store.stored(checksum) == [] for checksum, _ in slots)


@pytest.mark.logic
@pytest.mark.parametrize("key", [None, [], "key", 0], ids=["none", "list", "str", "int"])
def test_a_key_that_is_not_a_mapping_is_refused(key: object) -> None:
    """`check_key` answers False for any key that is not a mapping, never raising."""
    assert portable.SenselabIdentity().check_key("0" * 64, key) is False  # type: ignore[arg-type]
