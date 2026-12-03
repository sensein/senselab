"""Storage time advanced at the `os` boundary, and the beats pydra's heartbeat makes, for tests of renewed leases.

`install(monkeypatch)` wraps `os.lstat` so a stamp made after an advance reads that much later, the storage clock's
probe included, and wraps `os.mkdir` to count beat directories; the returned clock reads the system's time.
`outlast` advances the storage clock past a lease's stale bound in steps, waits for a beat after each, and tries to
take the lease over each time.
"""

import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from senselab_core.runtime import locks
from senselab_core.runtime.clock import SystemClock
from senselab_core.runtime.execution_settings import JobLease

BEAT = re.compile(r"beat-[0-9]+")
WAIT_S = 10.0


class _Shifted:
    """A stat result whose mtime reads `by` seconds later."""

    def __init__(self, st: os.stat_result, by: float) -> None:
        self._st, self._by = st, by

    def __getattr__(self, name: str) -> object:
        if name == "st_mtime":
            return self._st.st_mtime + self._by
        if name == "st_mtime_ns":
            return self._st.st_mtime_ns + int(self._by * 1e9)
        return getattr(self._st, name)


class LeaseTime:
    """The storage clock a test advances, the beats made so far, and the takeovers `outlast` achieved.

    It is a `Clock` reading the system's time, whose storage clock reads a directory's stamps through `os.lstat`.
    """

    def __init__(self) -> None:
        """Start with no advance, no beat and no break."""
        self.advances: list[tuple[float, float]] = []
        self.beats = 0
        self.breaks = 0
        self.attempts = 0

    def advance(self, seconds: float) -> None:
        """Move the storage clock `seconds` ahead from now on, and let the storage's stamps pass the moment."""
        time.sleep(0.05)
        self.advances.append((time.time(), seconds))
        time.sleep(0.05)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - a `Clock` method of the system clock
        """Return the system clock's `name`."""
        return getattr(SystemClock(), name)

    def offset(self, mtime: float) -> float:
        """Return how far the storage clock was advanced before the stamp `mtime`."""
        return sum(by for at, by in self.advances if mtime >= at)

    def wait_beat(self) -> None:
        """Wait for the next beat, up to `WAIT_S`."""
        seen, deadline = self.beats, time.monotonic() + WAIT_S
        while self.beats <= seen and time.monotonic() < deadline:
            time.sleep(0.01)
        assert self.beats > seen, f"no beat within {WAIT_S}s"

    def outlast(self, parent: Path, lease: JobLease, steps: int = 4) -> None:
        """Advance the storage clock by a third of `stale_after_s` `steps` times; after each beat, try to take over.

        The one lease in `parent` is the target; each attempt that took it is counted in `breaks`.
        """
        for _ in range(steps):
            self.advance(lease.stale_after_s / 3)
            self.wait_beat()
            (held,) = parent.glob("*.lease")
            self.attempts += 1
            try:
                with locks.lease(held.with_suffix(""), settings=locks.settings(lease), max_wait=0.0, clock=self):
                    self.breaks += 1
            except locks.LeaseTimeout:
                pass


def install(monkeypatch: pytest.MonkeyPatch) -> LeaseTime:
    """Wrap `os.lstat` and `os.mkdir` so the test controls storage time and sees each beat; return the clock."""
    clock, real_lstat, real_mkdir = LeaseTime(), os.lstat, os.mkdir

    def lstat(path: Any, *, dir_fd: int | None = None) -> object:  # noqa: ANN401
        st = real_lstat(path, dir_fd=dir_fd)
        return _Shifted(st, clock.offset(st.st_mtime))

    def mkdir(path: Any, mode: int = 0o777, *, dir_fd: int | None = None) -> None:  # noqa: ANN401
        real_mkdir(path, mode, dir_fd=dir_fd)
        if BEAT.fullmatch(os.path.basename(os.fsdecode(path))):
            clock.beats += 1

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "mkdir", mkdir)
    return clock


def on_create(monkeypatch: pytest.MonkeyPatch, prefix: str, action: Callable[[], None]) -> list[str]:
    """Run `action` once, at the first file created whose name starts with `prefix`; return the names it ran at."""
    real_open, ran = os.open, list[str]()

    def opened(path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:  # noqa: ANN401
        name = os.path.basename(os.fsdecode(path))
        if flags & os.O_CREAT and name.startswith(prefix) and not ran:
            ran.append(name)
            action()
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", opened)
    return ran
