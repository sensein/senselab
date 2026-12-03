"""The runtime's leases: pydra's `DirectoryLease`, built from a profile's `lease` section (ADR-003).

`settings` turns the section into pydra's `LeaseSettings`, whose constructor is the one bound check; `lease` takes a
named lease over a resource; `age` reads one as a taker would; `probe` measures a storage root once per process and
`measured_delay` gives a path the delay measured on the nearest probed root above it.
"""

import contextlib
import logging
import os
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import attrs

from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.execution_settings import JobLease, LeaseBoundError
from senselab_core.runtime.storage import StorageDir
from senselab_core.vendor.pydra.engine.lease import (
    POLL_MAX,
    DirectoryLease,
    LeaseLost,
    LeaseRefused,
    LeaseSettings,
    LeaseTimeout,
    LeaseUnavailable,
    newest_mark,
)
from senselab_core.vendor.pydra.utils.storagedir import StorageDir as PydraDir
from senselab_core.vendor.pydra.utils.storagedir import StorePolicy as PydraPolicy
from senselab_core.vendor.pydra.workers.pool import probe as pool_probe

logger = logging.getLogger("senselab")

_PROBED: dict[Path, pool_probe.ProbeResult] = {}
_PROBE_LOCK = threading.Lock()
"""Held while a root is probed, so threads probe a root once between them."""


def settings(lease: JobLease, measured_delay_s: float = 0.0) -> LeaseSettings:
    """Return the profile's `lease` section as pydra's settings, at the larger of its floor and `measured_delay_s`.

    Raises:
        LeaseBoundError: pydra refuses the section at that delay; the message names the profile keys and pydra's reason.
    """
    delay = max(lease.attribute_delay_s, measured_delay_s)
    try:
        return LeaseSettings(
            stale_after=lease.stale_after_s,
            renew_fraction=lease.renew_fraction,
            attribute_delay=delay,
            missed_beats=lease.missed_beats,
            timeout=max(lease.wait_s, lease.stale_after_s + delay),
            poll_min=lease.poll_s,
            poll_max=max(lease.poll_s, POLL_MAX),
            holder="anonymous",
        )
    except ValueError as err:
        raise LeaseBoundError(
            f"lease.stale_after_s {lease.stale_after_s:g}, lease.renew_fraction {lease.renew_fraction:g}, "
            f"lease.missed_beats {lease.missed_beats}, lease.attribute_delay_s {delay:g} (measured "
            f"{measured_delay_s:g}) and lease.wait_s {lease.wait_s:g} are refused: {err}"
        ) from err


def lockfile(path: Path) -> Path:
    """Return the lease directory of the resource `path`: `<path>.lease`."""
    return path.with_name(f"{path.name}.lease")


@contextlib.contextmanager
def lease(  # noqa: PLR0913 - the resource, its settings, then where, how and on which clock it is taken
    path: Path,
    *,
    settings: LeaseSettings,
    directory: StorageDir | None = None,
    mode: int | None = None,
    max_wait: float | None = None,
    clock: Clock | None = None,
) -> Iterator[DirectoryLease]:
    """Hold the lease over the resource `path` for the block; each holder it took over is logged.

    Args:
        path: The resource; its lease is `lockfile(path)`.
        settings: From `settings`.
        directory: The open directory holding `path`: every operation is relative to it and follows no symlink.
        mode: The mode of the lease and token directories; None is the default under the umask.
        max_wait: Seconds after which the wait ends in `LeaseTimeout` whatever the holder does; 0 makes one attempt.
        clock: Monotonic time, the storage clock and sleeps; None is pydra's own.

    Raises:
        ValueError: `directory` does not hold `path`.
        LeaseTimeout, LeaseUnavailable, LeaseRefused: as pydra's `DirectoryLease`.
    """
    path = Path(path)
    if directory is not None and path.parent != Path(directory.path):
        raise ValueError(f"the lease {lockfile(path)} is not directly in {directory.path}")
    if max_wait is not None:
        settings = attrs.evolve(settings, max_wait=max_wait)
    with contextlib.ExitStack() as stack:
        opened = None
        if directory is not None:
            opened = stack.enter_context(PydraDir(str(directory.path), os.dup(directory.fd), PydraPolicy(), "shared"))
        timing: dict[str, Callable[..., object]] = {}
        if clock is not None:
            timing = {
                "clock": _storage_clock(clock, path.parent, directory),
                "monotonic": clock.now,
                "sleep": clock.sleep,
            }
        held = DirectoryLease.at(
            lockfile(path).name if opened is not None else lockfile(path),
            settings,
            directory=opened,
            mode=mode,
            **timing,
        )
        with held:
            for broke in held.broke:
                logger.warning("lease %s: took over a holder %.1fs past its last mark", held.lockfile, broke["age"])
            yield held


def _storage_clock(clock: Clock, parent: Path, directory: StorageDir | None) -> Callable[[], float]:
    def now() -> float:
        if directory is not None:
            return clock.storage_now(directory)
        with StorageDir.open_root(parent, create=True) as here:
            return clock.storage_now(here)

    return now


def age(path: Path, *, clock: Clock = SystemClock(), local: bool = False) -> float | None:  # noqa: B008 - stateless
    """Return the seconds since the newest mark of the lease over `path`, as a taker reads it; None when none is there.

    The seconds are on the storage clock of `path`'s directory, or on the local wall clock when `local`.
    """
    newest = newest_mark(lockfile(Path(path)))
    if newest is None:
        return None
    if local:
        return clock.local_now() - float(newest)
    with StorageDir.open_root(Path(path).parent) as here:
        return clock.storage_now(here) - float(newest)


def probe(root: Path, limit: float) -> pool_probe.ProbeResult:
    """Return pydra's probe of the storage root `root`, made if missing, measured once per process within `limit` s."""
    key = Path(root).absolute()
    with _PROBE_LOCK:
        if key not in _PROBED:
            key.mkdir(parents=True, exist_ok=True)
            _PROBED[key] = pool_probe.probe(key, limit=limit)
        return _PROBED[key]


def measured_delay(path: Path) -> float:
    """Return the mtime delay measured on the nearest probed root at or above `path`; 0 when none is probed."""
    key = Path(path).absolute()
    for root in (key, *key.parents):
        if (found := _PROBED.get(root)) is not None:
            return found.mtime_delay or 0.0
    return 0.0


__all__ = [
    "DirectoryLease",
    "LeaseLost",
    "LeaseRefused",
    "LeaseSettings",
    "LeaseTimeout",
    "LeaseUnavailable",
    "age",
    "lease",
    "lockfile",
    "measured_delay",
    "probe",
    "settings",
]
