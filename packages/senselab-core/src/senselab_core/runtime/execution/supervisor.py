"""The supervisor of the processes a host launches: its table of them, and a keeper outliving the host.

The processes a vLLM server's launch starts go through `Supervisor.popen`, in a new session, so each leads its own
process group, which the supervisor supervises. The supervisor in force (`current`) is the innermost one entered in
this process, else a process-wide one.

Every launch is also recorded with the keeper, one process per supervisor, in its own session, that reads the records
on its stdin. Once this process has died, by any signal, the keeper SIGKILLs every group still recorded whose leader's
start time it reads unchanged. Leaving an entered supervisor SIGKILLs every group it holds, reaps the leaders and stops
the keeper.
"""

import contextlib
import functools
import inspect
import logging
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Sequence
from types import TracebackType
from typing import IO, Any, Self

from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.execution_settings import SupervisorSettings
from senselab_core.runtime.hardware import read_start_time
from senselab_core.runtime.profiles import ExecutionProfile

logger = logging.getLogger(__name__)


_KEEPER_HEAD = r"""
import os, select, signal, subprocess, sys

owner, probe_s = int(sys.argv[1]), float(sys.argv[2])
UNKNOWN = object()
try:
    os.setsid()
except OSError:
    pass
held = {"g": {}, "p": {}}
rest = b""


def on_term(signum, frame):
    pass


"""

_KEEPER_BODY = r"""

def apply(data):
    global rest
    *lines, rest = (rest + data).split(b"\n")
    for line in lines:
        sign, kind, (number, _, given) = line[:1], line[1:2].decode(), line[2:].decode().partition(" ")
        number = int(number)
        if sign == b"+":
            held[kind][number] = given or UNKNOWN
        else:
            held[kind].pop(number, None)


def drain():
    os.set_blocking(0, False)
    while True:
        try:
            data = os.read(0, 65536)
        except OSError:
            return
        if not data:
            return
        apply(data)


def kill(kind, number, recorded):
    if recorded is UNKNOWN:
        return
    try:
        now = read_start_time(number, probe_s)
    except LookupError:
        return
    if (now is not None and now != recorded) or (now is None and kind == "p"):
        return
    try:
        (os.killpg if kind == "g" else os.kill)(number, signal.SIGKILL)
    except OSError:
        pass


signal.signal(signal.SIGTERM, on_term)
if sys.platform == "linux":
    try:
        import ctypes
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    except Exception:
        pass
while os.getppid() == owner:
    if select.select([0], [], [], 0.2)[0]:
        data = os.read(0, 65536)
        if not data:
            break
        apply(data)
drain()
for kind in ("g", "p"):
    for number, recorded in held[kind].items():
        kill(kind, number, recorded)
"""

KEEPER = _KEEPER_HEAD + inspect.getsource(read_start_time) + _KEEPER_BODY
"""Run as ``python -I -c KEEPER <owner pid> <probe seconds>`` with records on stdin: ``+g``/``-g`` a group,
``+p``/``-p`` a pid.

A ``+`` record carries the start time its owner read at launch (`read_start_time`) after the number; one without is
of an unknown start time. At the end the keeper reads each start time again and SIGKILLs a recorded pid only while a
process of that pid has the recorded start time, and a recorded group while its leader has it or no process has the
group's number. A start time unknown when recorded, or unreadable at the end, kills nothing.
"""


@functools.cache
def packaged_settings() -> SupervisorSettings:
    """Return the supervisor section of the packaged default execution profile."""
    return ExecutionProfile.load().supervisor


def _kill(pid: int, sig: int, *, group: bool = False) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        (os.killpg if group else os.kill)(pid, sig)


class Keeper:
    """The keeper process of this process, started on the first record; records are written to its stdin.

    In a process forked from its owner, the next record starts that process's own keeper.
    """

    def __init__(
        self,
        settings: SupervisorSettings | None = None,
        clock: Clock = SystemClock(),  # noqa: B008 - stateless
    ) -> None:
        """Start no process yet; the keeper reads start times under `settings` (`packaged_settings()` when None).

        Its reap bound in `stop` is read on `clock`.
        """
        self.settings = settings if settings is not None else packaged_settings()
        self._clock = clock
        self.pid: int | None = None
        self._owner = os.getpid()
        self._stdin: IO[bytes] | None = None
        self._broken = False

    def record(self, sign: str, kind: str, number: int, start: str | None = None) -> None:
        """Record (`+`) or drop (`-`) group or pid `number` (`kind` `g` or `p`); a dead keeper is logged once.

        `start` is the start time of the group leader or pid read at launch (`read_start_time`); None when unknown,
        and then the keeper never kills it.
        """
        if os.getpid() != self._owner:
            self._disown()
        if self._broken or (self.pid is None and sign == "-"):
            return
        try:
            stdin = self._stdin if self._stdin is not None else self._start()
            stdin.write(f"{sign}{kind}{number}{'' if start is None else ' ' + start}\n".encode())
            stdin.flush()
        except (OSError, ValueError) as exc:
            self._broken = True
            logger.warning("the keeper is gone; launches are no longer kept: %s", exc)

    def stop(self, timeout: float) -> None:
        """Close the keeper's stdin, so it kills what is still recorded and exits; reap it within `timeout`."""
        if os.getpid() != self._owner:
            self._disown()
        pid, stdin, self.pid, self._stdin = self.pid, self._stdin, None, None
        if stdin is not None:
            with contextlib.suppress(OSError):
                stdin.close()
        if pid is None:
            return
        deadline = self._clock.now() + timeout
        with contextlib.suppress(ChildProcessError):
            while os.waitpid(pid, os.WNOHANG) == (0, 0):
                if self._clock.now() > deadline:
                    _kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                    return
                self._clock.sleep(self.settings.reap_poll_s)

    def _start(self) -> IO[bytes]:
        read, write = os.pipe()
        try:
            self.pid = os.posix_spawn(
                sys.executable,
                [sys.executable, "-I", "-c", KEEPER, str(os.getpid()), repr(self.settings.start_time_probe_s)],
                os.environ,
                file_actions=[
                    (os.POSIX_SPAWN_DUP2, read, 0),
                    (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0),
                ],
            )
        finally:
            os.close(read)
        self._stdin = os.fdopen(write, "wb")
        return self._stdin

    def _disown(self) -> None:
        """In a forked copy, close this process's copy of the owner's keeper stdin and keep nothing of it."""
        if self._stdin is not None:
            with contextlib.suppress(OSError):
                self._stdin.close()
        self.pid, self._stdin, self._broken, self._owner = None, None, False, os.getpid()


class Supervisor:
    """The table of the process groups launched through it; a context manager."""

    def __init__(
        self,
        *,
        settings: SupervisorSettings | None = None,
        clock: Clock = SystemClock(),  # noqa: B008 - stateless
    ) -> None:
        """Supervise; `settings` bound the start-time reads and the exit (`packaged_settings()` when None).

        The exit bound runs on `clock`.
        """
        self._keeper = Keeper(settings, clock)
        self._clock = clock
        self._lock = threading.RLock()
        self._groups: dict[int, subprocess.Popen[bytes]] = {}

    def __enter__(self) -> Self:
        """Become the supervisor in force."""
        _push(self)
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        """SIGKILL every group held, reap the leaders and stop the keeper."""
        _pop(self)
        deadline = self._clock.now() + self._keeper.settings.exit_bound_s
        with self._lock:
            for pgid, proc in self._groups.items():
                if proc.returncode is None:
                    _kill(pgid, signal.SIGKILL, group=True)
            for proc in self._groups.values():
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(max(deadline - self._clock.now(), 0.0))
            self._prune()
            self._keeper.stop(max(deadline - self._clock.now(), 0.0))
            self._groups.clear()

    def popen(self, argv: Sequence[str], **popen: Any) -> "subprocess.Popen[bytes]":  # noqa: ANN401
        """Start `argv` in a new session as `subprocess.Popen` does with `popen`; enter its group in the table.

        The group is recorded with the keeper.
        """
        with self._lock:
            proc: subprocess.Popen[bytes] = subprocess.Popen(argv, **{**popen, "start_new_session": True})  # noqa: S603
            self._prune()
            self._groups[proc.pid] = proc
            self._keeper.record("+", "g", proc.pid, self._start_of(proc.pid))
            return proc

    def released(self, pgid: int) -> None:
        """Drop launched group `pgid` before its leader is reaped."""
        with self._lock:
            self._prune()
            if pgid in self._groups:
                self._drop(pgid)

    def _start_of(self, pid: int) -> str | None:
        """Return the start time of child `pid`, unreaped so its pid is not reused; None when it cannot be read."""
        try:
            return read_start_time(pid, self._keeper.settings.start_time_probe_s)
        except LookupError as exc:
            logger.warning("the start time of %d is unknown; the keeper will not kill it: %s", pid, exc)
            return None

    def _prune(self) -> None:
        """Drop each launched group whose leader its owner has reaped."""
        for pgid in [g for g, proc in self._groups.items() if proc.returncode is not None]:
            self._drop(pgid)

    def _drop(self, pgid: int) -> None:
        """Forget group `pgid`, with the keeper too."""
        del self._groups[pgid]
        self._keeper.record("-", "g", pgid)


_STACK: list[Supervisor] = []
_STACK_LOCK = threading.Lock()
_DEFAULT: list[Supervisor] = []


def _push(supervisor: Supervisor) -> None:
    with _STACK_LOCK:
        _STACK.append(supervisor)


def _pop(supervisor: Supervisor) -> None:
    with _STACK_LOCK:
        if supervisor in _STACK:
            _STACK.remove(supervisor)


def current() -> Supervisor:
    """The innermost supervisor entered in this process, else the process-wide one."""
    with _STACK_LOCK:
        if _STACK:
            return _STACK[-1]
        if not _DEFAULT:
            _DEFAULT.append(Supervisor())
        return _DEFAULT[0]


__all__ = ["KEEPER", "Keeper", "Supervisor", "current", "packaged_settings"]
