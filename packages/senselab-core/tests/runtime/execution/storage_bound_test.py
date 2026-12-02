"""The storage check and the pool's: a delay measured between the profile's value and the lease bound.

Task 4d-5 rewrites these against pydra's probe, which replaces `StorageCapabilities` and `check_storage(probe=)`.
"""

from pathlib import Path

import pytest
from senselab_core.runtime.execution.run import checked_lease
from senselab_core.runtime.planner import check_storage
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.storage import StorageCapabilities

pytestmark = pytest.mark.logic

probes = pytest.importorskip("pydra.workers.pool.probe")

PROFILE = ExecutionProfile.load(
    "laptop",
    {
        "devices": ["cpu"],
        "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1}},
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
    },
)
"""A profile whose lease bound leaves room above its own attribute delay."""


def _between(profile: ExecutionProfile) -> float:
    """Return the delay halfway between the profile's attribute delay and the largest its lease bound allows."""
    lease = profile.lease
    largest = lease.stale_after_s * (1 - (1 + lease.missed_beats) * lease.renew_fraction)
    return (lease.attribute_delay_s + largest) / 2


def _measured(delay: float) -> StorageCapabilities:
    """Return a root with every primitive whose attribute delay measured `delay`."""
    return StorageCapabilities(True, True, True, True, True, delay)


def _probed(delay: float) -> object:
    """Return pydra's probe result of a root with every primitive whose second process saw a change `delay` late."""
    return probes.ProbeResult(True, True, True, True, True, True, mtime_delay=delay)


@pytest.mark.xfail(strict=True, reason="senselab accepts a root the pool then refuses")
def test_root_senselab_accepts_is_accepted_by_the_pool(tmp_path: Path) -> None:
    """A root whose measured delay senselab's check accepts is one the pool's probe accepts under the run's leases."""
    from senselab_core.runtime.execution.warm import lease_settings  # noqa: PLC0415 - needs pydra

    delay = _between(PROFILE)
    accepted = check_storage(PROFILE, tmp_path / "root", probe=lambda _: _measured(delay))
    lease = checked_lease(PROFILE.lease, accepted)
    leased = lease_settings(PROFILE.model_copy(update={"lease": lease}))
    assert probes.refusal(_probed(delay), leased.attribute_delay) is None


@pytest.mark.xfail(strict=True, reason="the measured delay never reaches the leases")
def test_measured_delay_reaches_lease_settings(tmp_path: Path) -> None:
    """The lease settings a run's pool and store take carry the attribute delay its storage measured."""
    from senselab_core.runtime.execution.warm import lease_settings  # noqa: PLC0415 - needs pydra

    delay = _between(PROFILE)
    accepted = check_storage(PROFILE, tmp_path / "root", probe=lambda _: _measured(delay))
    lease = checked_lease(PROFILE.lease, accepted)
    assert accepted == delay
    assert lease_settings(PROFILE.model_copy(update={"lease": lease})).attribute_delay == delay
