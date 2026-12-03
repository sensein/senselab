"""The runtime's leases: pydra's `DirectoryLease`, built from a profile's `lease` section (ADR-003).

`settings` turns the section into pydra's `LeaseSettings`, whose constructor is the one bound check; `lease` takes a
named lease over a resource; `live` judges one as a taker would; `probe` measures a storage root once per process,
`measured_delay` gives a root the delay measured on it or the nearest probed root above it, and `settings_on`
builds a lease's settings at that delay.
"""

import contextlib
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import attrs

from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.execution_settings import JobLease, LeaseBoundError
from senselab_core.runtime.storage import StorageDir
from senselab_core.vendor.pydra.engine.lease import (
    HOLDER_FILE,
    POLL_MAX,
    DirectoryLease,
    LeaseLost,
    LeaseRefused,
    LeaseSettings,
    LeaseTimeout,
    LeaseUnavailable,
    holder_stale_after,
    newest_mark,
    read_holder_record,
)
from senselab_core.vendor.pydra.utils.storage import storage_now
from senselab_core.vendor.pydra.utils.storagedir import StorageDir as PydraDir
from senselab_core.vendor.pydra.utils.storagedir import StorePolicy as PydraPolicy
from senselab_core.vendor.pydra.workers.pool import probe as pool_probe

logger = logging.getLogger("senselab")

_PROBED: dict[Path, pool_probe.ProbeResult] = {}
_ROOT_LOCKS: dict[Path, threading.Lock] = {}
"""One lock per root, held while that root is probed, so threads probe a root once and other roots meanwhile."""
_ROOT_LOCKS_LOCK = threading.Lock()
"""Held only while a root's lock is looked up or made."""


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
        clock: Monotonic time, the storage clock and sleeps a test injects; None or the system clock is pydra's own.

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
        if (injected := _injected(clock)) is not None:
            timing = {"clock": partial(_storage_now, injected, path.parent), "monotonic": injected.now}
            timing["sleep"] = injected.sleep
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


def live(path: Path, settings: LeaseSettings, *, clock: Clock | None = None, local: bool = False) -> bool:
    """Return whether the lease over `path` is live as a taker with `settings` judges it (pydra's `holder_stale_after`).

    Its age is read on the storage clock of `path`'s directory, or on the local wall clock when `local`.
    """
    held = lockfile(Path(path))
    newest = newest_mark(held)
    if newest is None:
        return False
    try:
        entries = os.listdir(held)
    except (FileNotFoundError, NotADirectoryError):
        return False
    record, unreadable = read_holder_record(entries, lambda entry: (held / entry / HOLDER_FILE).read_text())
    now = _local_now(clock) if local else _storage_now(clock, held.parent)
    return now - float(newest) <= float(holder_stale_after(record, settings, unreadable=unreadable))


def _injected(clock: Clock | None) -> Clock | None:
    """The clock a test injected, None for the system clock, whose readings are pydra's own."""
    return None if clock is None or isinstance(clock, SystemClock) else clock


def _storage_now(clock: Clock | None, parent: Path) -> float:
    injected = _injected(clock)
    if injected is None:
        return float(storage_now(parent))
    with StorageDir.open_root(parent) as here:
        return injected.storage_now(here)


def _local_now(clock: Clock | None) -> float:
    injected = _injected(clock)
    return time.time() if injected is None else injected.local_now()


def probe(root: Path, limit: float) -> pool_probe.ProbeResult:
    """Return pydra's probe of the storage root `root`, made if missing, measured once per process within `limit` s."""
    key = Path(root).absolute()
    with _ROOT_LOCKS_LOCK:
        lock = _ROOT_LOCKS.setdefault(key, threading.Lock())
    with lock:
        if key not in _PROBED:
            key.mkdir(parents=True, exist_ok=True)
            _PROBED[key] = pool_probe.probe(key, limit=limit)
        return _PROBED[key]


def measured_delay(root: Path, limit: float) -> float:
    """Return the mtime delay measured on the nearest probed root at or above `root`, probing `root` when none is."""
    key = Path(root).absolute()
    found = next((_PROBED[r] for r in (key, *key.parents) if r in _PROBED), None)
    return (found or probe(key, limit)).mtime_delay or 0.0


def settings_on(lease: JobLease, root: Path) -> LeaseSettings:
    """Return `settings` of the profile's `lease` section at the delay measured on the storage root `root`.

    The probe waits at most `lease.stale_after_s`, since no delay at or above it passes the bound.

    Raises:
        LeaseBoundError: as `settings`.
    """
    return settings(lease, measured_delay(root, lease.stale_after_s))


__all__ = [
    "DirectoryLease",
    "LeaseLost",
    "LeaseRefused",
    "LeaseSettings",
    "LeaseTimeout",
    "LeaseUnavailable",
    "lease",
    "live",
    "lockfile",
    "measured_delay",
    "probe",
    "settings",
    "settings_on",
]
