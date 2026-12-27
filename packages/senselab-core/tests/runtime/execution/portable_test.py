"""The senselab store identity and lease: a checksum with pydra's absence suffix, and the profile's lease bounds."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from pool_stack_fixture import relabel_store
from senselab_core.runtime import locks
from senselab_core.runtime.execution import portable, warm
from senselab_core.testing.pools import POOL_PROFILE, migrate_pickle_cache
from senselab_core.vendor.pydra.utils.identity import record_checksum
from senselab_worker.canonical import jcs_dumps

RECORD = {
    "scheme": "pydra-identity@2",
    "kind": "python",
    "inputs": {"call": "senselab_call@1:" + "0" * 64, "values": "senselab_content@1:" + "1" * 64},
}
"""A node job's record, as pydra builds one."""
TRIPLES = [("values", 1, "silent"), ("values", 0, "silent")]
FORM = [["values", {"$int": "0"}, "silent"], ["values", {"$int": "1"}, "silent"]]
"""`TRIPLES` as a key's `absent` holds them: sorted, each index an `$int`."""
SUFFIX = "-absent-" + hashlib.sha256(jcs_dumps(FORM)).hexdigest()
"""pydra's absence suffix of `TRIPLES`: the hex sha256 of their canonical JSON form."""


@pytest.mark.logic
def test_a_checksum_with_an_absence_suffix_is_the_record_checksum_plus_the_suffix_of_its_absent() -> None:
    """A key with `absent` matches its record's checksum plus that suffix alone; one without, the checksum."""
    identity, digest = portable.SenselabIdentity(), record_checksum(RECORD)
    record: dict[str, object] = dict(RECORD)
    suffixed: dict[str, object] = {**record, "absent": FORM}
    assert identity.check_key(digest + SUFFIX, suffixed)
    assert identity.check_key(digest, record)
    refused: list[tuple[str, dict[str, object]]] = [
        (digest, suffixed),
        (digest + SUFFIX, record),
        (digest + SUFFIX, {**record, "absent": FORM[::-1]}),
        (digest, {**record, "absent": []}),
        (digest + SUFFIX, {**record, "absent": "values"}),
        (digest + SUFFIX, {**record, "inputs": {}, "absent": FORM}),
        (digest, {k: v for k, v in record.items() if k != "kind"}),
    ]
    assert [identity.check_key(c, k) for c, k in refused] == [False] * len(refused)


@pytest.mark.logic
def test_a_job_with_absent_values_keys_its_entry_by_its_record_and_their_triples() -> None:
    """The entry's key is the node job's record, plus `absent` only when pydra recorded absence triples."""
    identity = portable.SenselabIdentity()
    assert identity.key(SimpleNamespace(record=RECORD, absent=())) == RECORD
    keyed = identity.key(SimpleNamespace(record=RECORD, absent=tuple(TRIPLES)))
    assert keyed == {**RECORD, "absent": FORM}
    assert portable.SenselabIdentity().check_key(record_checksum(RECORD) + SUFFIX, keyed)


@pytest.mark.logic
@pytest.mark.parametrize(
    "name", ["senselab-identity@8", "senselab-identity@10", "senselab-identity@1", "pydra-identity@2", "other"]
)
def test_a_store_of_any_other_identity_is_refused_and_left_as_it_was(tmp_path: Path, name: str) -> None:
    """A store of a newer, older or foreign identity is refused naming both identities and the fix; untouched."""
    portable.open_store(tmp_path / "store", tmp_path / "work")
    header = relabel_store(tmp_path / "store", name)
    written = header.read_bytes()
    with pytest.raises(portable.StoreIdentityMismatch, match=f"{name}.*{portable.IDENTITY}.*choose another folder"):
        portable.open_store(tmp_path / "store", tmp_path / "work")
    assert header.read_bytes() == written


@pytest.mark.logic
def test_the_store_leases_are_bounded_by_the_profiles_lease_section(tmp_path: Path) -> None:
    """A session's store takes, beats and waits on its job leases as the profile's `lease` says, as its pool does."""
    bounds = locks.settings(POOL_PROFILE.lease, POOL_PROFILE.lease.attribute_delay_s)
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
