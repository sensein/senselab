"""The runtime's leases: pydra's `DirectoryLease`, built from a profile's `lease` section (ADR-003).

`settings` turns the section into pydra's `LeaseSettings`, whose constructor is the one bound check; `lease` takes a
named lease over a resource; `live` judges one as a taker would; `probe` measures a storage root once per process,
`measured_delay` gives a root the delay measured on it, and `settings_on` builds a lease's settings at that delay.
`process_name` names this process in a lease's record, and `process_ended` says whether a named one is gone.
"""

import contextlib
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import attrs

from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.execution_settings import JobLease, LeaseBoundError
from senselab_core.runtime.hardware import host_token, read_start_time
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
from senselab_core.vendor.pydra.environments.base import owner, owner_dead, pid_namespace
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


def process_name(probe_s: float) -> str | None:
    """Return this process as `<host token>:<pid namespace>:<pid>:<start time>`; None when its start cannot be read.

    `probe_s` bounds the read of the start time (`read_start_time`).
    """
    try:
        start = read_start_time(os.getpid(), probe_s)
    except LookupError:
        return None
    return None if start is None else f"{host_token()}:{pid_namespace()}:{os.getpid()}:{start}"


def process_ended(name: str, probe_s: float) -> bool:
    """Return whether the process a `process_name` names is gone; its id used by a later process does not hide that.

    False for a process of another host or pid namespace, for one that cannot be read, and for any other name.
    """
    host, _, rest = name.partition(":")
    namespace, _, rest = rest.partition(":")
    pid, _, start = rest.partition(":")
    if not (pid.isdigit() and start) or (host, namespace) != (host_token(), pid_namespace()):
        return False
    try:
        now = read_start_time(int(pid), probe_s)
    except LookupError:
        return False
    if now is not None:
        return now != start
    return bool(owner_dead(owner()[0], int(pid)))  # `/proc` may hide the process of another user


@contextlib.contextmanager
def lease(  # noqa: PLR0913 - the resource, its settings, then where, how and on which clock it is taken
    path: Path,
    *,
    settings: LeaseSettings,
    directory: StorageDir | None = None,
    mode: int | None = None,
    max_wait: float | None = None,
    clock: Clock | None = None,
    process_probe_s: float | None = None,
) -> Iterator[DirectoryLease]:
    """Hold the lease over the resource `path` for the block; each holder it took over is logged.

    Args:
        path: The resource; its lease is `lockfile(path)`.
        settings: From `settings`.
        directory: The open directory holding `path`: every operation is relative to it and follows no symlink.
        mode: The mode of the lease and token directories; None is the default under the umask.
        max_wait: Seconds after which the wait ends in `LeaseTimeout` whatever the holder does; 0 makes one attempt.
        clock: Monotonic time, the storage clock and sleeps a test injects; None or the system clock is pydra's own.
        process_probe_s: When given, the lease records this process (`process_name`), and one whose recorded process
            is gone (`process_ended`) is taken over whatever its age. Not for a lease under `directory`.

    Raises:
        ValueError: `directory` does not hold `path`, or is given with `process_probe_s`.
        LeaseTimeout, LeaseUnavailable, LeaseRefused: as pydra's `DirectoryLease`.
    """
    path = Path(path)
    if directory is not None and path.parent != Path(directory.path):
        raise ValueError(f"the lease {lockfile(path)} is not directly in {directory.path}")
    if directory is not None and process_probe_s is not None:
        raise ValueError("a lease under an open directory records no process")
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
        named: dict[str, Any] = {}
        if process_probe_s is not None:
            named = {"name": process_name(process_probe_s), "ended": partial(process_ended, probe_s=process_probe_s)}
        held = (
            DirectoryLease.at(lockfile(path), settings, mode=mode, **timing, **named)
            if opened is None
            else DirectoryLease.under(opened, lockfile(path).name, settings, mode=mode, **timing)
        )
        with held:
            for broke in held.broke:
                logger.warning("lease %s: took over a holder %.1fs past its last mark", held.lockfile, broke["age"])
            yield held


def live(  # noqa: PLR0913 - the resource, its settings, then on which clock and by what it is judged
    path: Path,
    settings: LeaseSettings,
    *,
    clock: Clock | None = None,
    local: bool = False,
    process_probe_s: float | None = None,
    token: str | None = None,
) -> bool:
    """Return whether the lease over `path` is live as a taker with `settings` judges it (pydra's `holder_stale_after`).

    Its age is read on the storage clock of `path`'s directory, or on the local wall clock when `local`. With
    `process_probe_s`, a lease whose recorded process is gone (`process_ended`) is not live. With `token`, only the
    lease of the holder with that token is, told by its directory while its record cannot be read.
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
    if token is not None and (record.get("token") != token if record else not (unreadable and token in entries)):
        return False
    now = _local_now(clock) if local else _storage_now(clock, held.parent)
    if now - float(newest) > float(holder_stale_after(record, settings, unreadable=unreadable)):
        return False
    name = (record or {}).get("name")
    return process_probe_s is None or not isinstance(name, str) or not process_ended(name, process_probe_s)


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
    """Return the mtime delay measured on the storage root `root` (`probe`)."""
    return probe(root, limit).mtime_delay or 0.0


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
    "process_ended",
    "process_name",
    "settings",
    "settings_on",
]
