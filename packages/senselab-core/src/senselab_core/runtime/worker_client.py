"""The host side of the worker wire protocol: start a worker, send it requests, map its faults."""

import collections
import contextlib
import json
import logging
import math
import os
import queue
import select
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
import uuid
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from types import TracebackType
from typing import Any, Final

import numpy
from senselab_worker import WIRE_VERSION, runtime_identity
from senselab_worker.codec import (
    FAULTS,
    MAX_LINE_BYTES,
    Deadline,
    Kind,
    LineTooLarge,
    array_paths,
    dump_line,
    from_wire,
    parse_line,
    to_wire,
    validate_message,
    wire_size,
)
from senselab_worker.faults import (
    ArrayIntegrityError,
    FaultClass,
    InfrastructureFault,
    ProtocolError,
    ResourceFault,
    ValueTooLarge,
    at_load,
    error_record,
    wire_text,
)
from senselab_worker.ownership import ARRAY_FILE, remove_owned

from senselab_core.runtime import request_reports
from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.execution.supervisor import Supervisor, current
from senselab_core.runtime.execution_settings import WorkerSettings
from senselab_core.runtime.hardware import cgroup_memory_events, oom_kills
from senselab_core.runtime.launch import launch
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.worker_pipes import Lines, Pump, WakeEvent

LAUNCHER = "senselab_worker.launch"
DEFERRED_SIGNALS = (signal.SIGINT, signal.SIGTERM)
STDERR_TAIL_LINES = 100
_STDERR_LINE_BYTES: Final = 64 * 2**10  # invariant: the longest stderr line kept in a failure's tail, a diagnostic cut
_LOGGED_LINE_BYTES: Final = 200  # invariant: the longest worker line quoted in a log message, a diagnostic cut

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShutdownGraces:
    """How long each step of stopping a worker may take, in seconds.

    Every grace is a finite real number: `term` lies in `[0, stop]`, the others are positive, and `bound`
    is at most `threading.TIMEOUT_MAX`.

    Raises:
        ValueError: on construction with a grace outside those ranges, or one that is not a real number.
    """

    stop: float = 10.0
    """The graceful stop window, from the stop line to SIGKILL."""
    term: float = 3.0
    """The last part of `stop` left to SIGTERM."""
    kill: float = 5.0
    """After SIGKILL, for the group to be gone."""
    join: float = 2.0
    """For the pipe readers to stop."""
    exit_code_wait: float = 1.0
    """After the worker's output closes, for its exit code."""

    def __post_init__(self) -> None:
        """Refuse graces outside their ranges."""
        for f in fields(self):
            value = getattr(self, f.name)
            try:
                finite = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"grace {f.name} must be a finite number of seconds, got {value!r}")
            least = "at least 0" if f.name == "term" else "positive"
            if value < 0 or (value == 0 and f.name != "term") or value > threading.TIMEOUT_MAX:
                raise ValueError(f"grace {f.name} must be {least} and at most {threading.TIMEOUT_MAX} s, got {value}")
        if self.term > self.stop:
            raise ValueError(f"grace term ({self.term}) is the last part of stop ({self.stop}) and cannot exceed it")
        if self.bound > threading.TIMEOUT_MAX:
            raise ValueError(f"graces bound {self.bound} s exceeds threading.TIMEOUT_MAX ({threading.TIMEOUT_MAX})")

    @property
    def bound(self) -> float:
        """The longest `close` and every host fault take to stop the group and release the client.

        A leader that SIGKILL does not end within `settings.sigkill_reap_cap_s` adds that cap.
        """
        return self.stop + self.kill + self.join


DEFAULT_GRACES = ShutdownGraces()
"""The graces a `WorkerClient` uses unless given others."""


class ProtocolMismatch(InfrastructureFault):
    """The worker's wire version or runtime differs from the host's, or it sent no hello."""


class WorkerLost(InfrastructureFault):
    """The worker exited or closed its output while a reply was awaited, the client was closed, or it was discarded.

    `returncode` is the worker's exit code once the client has reaped it, else `None`; `str()` names it.
    """

    def __init__(self, message: str, *, returncode: int | None = None) -> None:
        """Carry the message and the worker's exit code."""
        super().__init__(message)
        self.returncode = returncode

    def __str__(self) -> str:
        """The message and the exit code."""
        return f"{super().__str__()}; exit code {_code_text(self.returncode)}"


class WorkerFatal(InfrastructureFault):
    """The worker reported a fatal error; `error` is its error object.

    `from_load` is true for a fatal raised while a worker loaded or reloaded its model, false for one it reported for
    a request it had loaded for (a line it could not read, an exception outside its handler): a load is not an item,
    and a request's fatal is a crash.
    """

    def __init__(self, error: dict[str, Any], *, from_load: bool = True) -> None:
        """Wrap the worker's error object; `from_load` says whether it was reported for a load."""
        super().__init__(f"worker fatal: {error.get('type')}: {error.get('message')}")
        self.error = error
        self.from_load = from_load

    @property
    def carried_class(self) -> tuple[FaultClass, bool]:
        """The class and gap of the worker's error object, as `at_load` has them."""
        return at_load(FaultClass(self.error["fault"]), bool(self.error.get("gap", True)))


class WorkerTimeout(ResourceFault, TimeoutError):
    """The worker did not load, or answer a request, within its timeout; it was stopped."""


class WorkerOOMKilled(ResourceFault):
    """The worker was killed by SIGKILL while its cgroup recorded an out-of-memory kill; `returncode` is its code."""

    def __init__(self, message: str, *, returncode: int | None) -> None:
        """Carry the message and the worker's exit code."""
        super().__init__(message)
        self.returncode = returncode


class ConcurrentUse(InfrastructureFault):
    """`run` was called while another `run` on the same client was in flight."""


_PS = "/bin/ps"
UNKILLED_LEADER: Final = "worker %d did not exit within sigkill_reap_cap_s of SIGKILL; it is left to the supervisor"


def _wait_exit(pid: int, *, block: bool = True) -> bool:
    """Wait until child `pid` exits, without reaping it, or with `block=False` only ask; return whether it has exited.

    Uses `waitid(WNOWAIT)` on Linux and a kqueue `NOTE_EXIT` on macOS, which also returns for a
    leader that exited before the event was registered. The exit code is read when the client reaps.

    Raises:
        ChildProcessError: if `pid` is not an unreaped child (waitid only).
        NotImplementedError: on a platform that is neither Linux nor macOS.
    """
    if sys.platform == "linux" and hasattr(os, "waitid"):
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | (0 if block else os.WNOHANG)) is not None
    if sys.platform == "darwin":
        kq = select.kqueue()
        try:
            flags = select.KQ_EV_ADD | select.KQ_EV_ONESHOT
            event = select.kevent(pid, filter=select.KQ_FILTER_PROC, flags=flags, fflags=select.KQ_NOTE_EXIT)
            return bool(kq.control([event], 1, None if block else 0))
        finally:
            kq.close()
    raise NotImplementedError(f"no exit notification for platform {sys.platform!r}")


def _exit_seen(pid: int, exited: threading.Event) -> bool:
    """Whether the leader's exit is observed: by the reaper thread, else by asking `_wait_exit` now.

    An exit seen by asking is recorded in `exited`. A child no longer unreaped counts as exited; a
    platform or call that cannot tell counts as running.
    """
    if not exited.is_set():
        try:
            seen = _wait_exit(pid, block=False)
        except ChildProcessError:
            seen = True
        except (OSError, NotImplementedError):
            seen = False
        if seen:
            exited.set()
    return exited.is_set()


def _wait_for_exit(pid: int, exited: threading.Event, timeout: float, clock: Clock, poll_max_s: float) -> bool:
    """Wait up to `timeout` seconds on `clock` for `_exit_seen`; return whether the exit was observed.

    The polls double up to `poll_max_s` seconds apart.
    """
    deadline = Deadline(timeout, clock.now)
    delay = 0.001
    while not _exit_seen(pid, exited):
        remaining = deadline.remaining() or 0.0
        if remaining <= 0:
            return False
        clock.wait(exited, min(delay, remaining))
        delay = min(delay * 2, poll_max_s)
    return True


def _reap(pid: int, exited: threading.Event, stdout: Pump, done: threading.Event) -> None:
    """Wait for the leader to exit without reaping it, so its pid and process group id stay reserved."""
    try:
        _wait_exit(pid)
    except ChildProcessError:
        pass
    finally:
        exited.set()
        stdout.finish()
        done.set()


def _leader_held(pid: int, exited: threading.Event, timeout: float) -> bool | None:
    """Whether child `pid` is unreaped, so its pid and group id are still reserved; `None` if that cannot be told.

    A leader whose exit has not been observed is running, hence held. After its exit the answer comes
    from `waitid(WNOHANG|WNOWAIT)` where the platform has it, else from `ps -o ppid=` run within
    `timeout` seconds.
    """
    if not _exit_seen(pid, exited):
        return True
    if sys.platform == "linux" and hasattr(os, "waitid"):
        try:
            _wait_exit(pid, block=False)
        except ChildProcessError:
            return False
        return True
    try:
        out = subprocess.run(
            [_PS, "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("cannot tell whether worker %d is still this process's child: %s", pid, exc)
        return None
    return out.stdout.strip() == str(os.getpid())


def _signal_group(pgid: int, sig: signal.Signals, *, leader_exited: Callable[[], bool]) -> bool:
    """Send `sig` to group `pgid`; return whether it was sent, or the group has no process left to send it to."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except OSError as exc:
        # macOS answers EPERM for a group whose members are all zombies or exiting.
        if not (isinstance(exc, PermissionError) and sys.platform == "darwin" and leader_exited()):
            logger.warning("signal %s to worker process group %d failed: %s", sig.name, pgid, exc)
            return False
    return True


def _members_gone(  # noqa: PLR0913 - the group, its exit, the bound, the liveness test, the clock and the poll
    pgid: int, exited: threading.Event, deadline: Deadline, live: Callable[[int], bool], clock: Clock, poll_max_s: float
) -> bool:
    """Wait on `clock` until the leader has exited and group `pgid` has no member `live` names, or `deadline`.

    The polls double up to `poll_max_s` seconds.
    """
    delay = 0.001
    while True:
        seen = _exit_seen(pgid, exited)
        if seen and not live(pgid):
            return True
        remaining = deadline.remaining()
        if remaining is not None and remaining <= 0:
            return False
        pause = delay if remaining is None else min(delay, remaining)
        if not seen:
            clock.wait(exited, pause)
        else:
            clock.sleep(pause)
        delay = min(delay * 2, poll_max_s)


ESCALATE_HINT = "stopping the worker; press Ctrl-C again to kill it now"
_HINTED = [False]
"""Set once this process has requested `ESCALATE_HINT`; the hint is logged once per process."""


@contextlib.contextmanager
def _signals_deferred(*, escalate: bool, request_hint: Callable[[], None] | None = None) -> Iterator[None]:
    """On the main thread, hold `DEFERRED_SIGNALS` for the body, then restore their handlers and raise each held one.

    With `escalate`, the first SIGINT is held, a second raises `KeyboardInterrupt` at once, and the first SIGINT
    held in this process calls `request_hint`, which must take no lock (`Lines.request_hint`). A signal whose
    handler was not installed from Python cannot be restored, so it is not held. Held signals are not raised again
    when a wakeup fd is set, since its writer already saw them.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    held: list[int] = []
    previous: dict[int, Any] = {}

    def hold(signum: int, frame: object) -> None:
        if escalate and signum == signal.SIGINT:
            if signal.SIGINT in held:
                held[:] = [s for s in held if s != signal.SIGINT]
                raise KeyboardInterrupt
            if request_hint is not None and not _HINTED[0]:
                _HINTED[0] = True
                request_hint()
        held.append(signum)

    try:
        for sig in DEFERRED_SIGNALS:
            if signal.getsignal(sig) is not None:
                previous[sig] = signal.signal(sig, hold)
        yield
    finally:
        _restore_signals(previous, held)


def _restore_signals(previous: dict[int, Any], held: list[int]) -> None:
    """Restore each handler in `previous`, then raise each signal in `held` once, unless a wakeup fd is set."""
    for number, handler in previous.items():
        signal.signal(number, handler)
    wakeup = signal.set_wakeup_fd(-1)
    signal.set_wakeup_fd(wakeup)
    if wakeup == -1:
        for number in dict.fromkeys(held):
            signal.raise_signal(number)


def _check_arguments(init: dict[str, Any], graces: object, max_line_bytes: object) -> None:
    """Raise the `ValueError` or `TypeError` a `WorkerClient`'s arguments earn."""
    if "array_dir" in init:
        raise ValueError("init key 'array_dir' is reserved")
    if type(graces) is not ShutdownGraces:
        raise TypeError(f"graces must be a ShutdownGraces, got {type(graces).__name__}")
    if type(max_line_bytes) is not int or not 0 < max_line_bytes <= MAX_LINE_BYTES:
        raise ValueError(f"max_line_bytes must be an int in [1, {MAX_LINE_BYTES}], got {max_line_bytes!r}")


def _code_text(returncode: int | None) -> str:
    return "unknown" if returncode is None else str(returncode)


class WorkerClient:
    """A worker process running `python -I -m senselab_worker.launch <module>` as `launch` starts it, over the wire.

    `module` defines `load` and `handle` (see `senselab_worker.launch`). The client makes its own
    `array_dir` under `array_parent` (the system temporary directory if `None`) and deletes only the
    array files in it, never other names: after each request every array file except those `init`
    references, and on close all of them and then the directory if it is empty. The worker runs in
    its own process group, which `close` and every host fault stop within its graces' `bound`; a
    descendant that calls `setsid` leaves the group and is reached only by an adopting supervisor (`Supervisor`),
    once the worker is released to it. One `run` may be in flight at
    a time. Host faults (`ProtocolMismatch`, `ProtocolError`, `WorkerLost`, `WorkerFatal`,
    `WorkerTimeout`, `WorkerOOMKilled`) discard the worker and carry its exit code and last stderr lines as a note.
    A worker that exits by SIGKILL while `memory_events` (this process's cgroup v2 `memory.events` when None) records
    more `oom_kill`s than at the client's start is `WorkerOOMKilled`, a resource fault, not `WorkerLost`.
    `hello` holds the worker's hello.

    Shutdown is two steps, stopping the process group and then removing the files, each recorded
    only once it has completed and each run once. On the main thread SIGINT and SIGTERM are held
    while it runs and raised after it; a second SIGINT, or anything else that interrupts it,
    SIGKILLs the group, reaps it and removes the files before propagating. A copy of the client in
    a forked child is foreign: closing or collecting it closes only the child's descriptors.
    """

    _reap_deadline: Deadline | None = None
    """When the leader must be seen to exit once sent SIGKILL, on the reap clock; set by the first SIGKILL sent."""
    _left_to_supervisor = False
    """Whether the leader outlived its reap deadline; it is then never signalled or waited on again."""

    def __init__(  # noqa: PLR0913, PLR0915 - keyword-only options; starting a process and rolling it back on failure
        self,
        python: str | os.PathLike[str],
        module: str,
        *,
        init: dict[str, Any],
        array_parent: Path | None = None,
        expect_runtime: str | None = None,
        load_timeout: float | None = None,
        request_timeout: float | None = None,
        settings: WorkerSettings | None = None,
        graces: ShutdownGraces = DEFAULT_GRACES,
        max_line_bytes: int = MAX_LINE_BYTES,
        variables: Mapping[str, str] | None = None,
        memory_events: Path | None = None,
        supervisor: Supervisor | None = None,
        clock: Clock = SystemClock(),  # noqa: B008 - stateless
        reap_clock: Clock = SystemClock(),  # noqa: B008 - stateless
    ) -> None:
        """Start the worker, check its hello and wait until it has loaded `init`; stop it within `graces`.

        `max_line_bytes` bounds every line the client sends and every reply line it accepts after the hello;
        a longer reply is `LineTooLarge`, a `ProtocolError`.
        `variables` are set on the worker process over the launch's allowlist (`launch`). The worker is launched
        through `supervisor` (`current()` when None), which also judges whether its group is live. Every timeout and
        grace is read and waited on `clock`, and the cap on reaping a leader sent SIGKILL on `reap_clock`. `settings`
        is the profile's `worker` section: the hello wait, the probe of the group leader, the longest group poll and
        the reap cap (the packaged profile's when None).

        Raises:
            ValueError: if `init` uses the reserved key `array_dir` or has no wire form, or `max_line_bytes` is
                not an int in `[1, MAX_LINE_BYTES]`.
            TypeError: if `graces` is not a `ShutdownGraces`.
            ProtocolMismatch: if the worker's first message is not a hello, its wire or runtime differ
                from the host's (`expect_runtime` overrides the host's runtime identity), or no hello
                arrives within `settings.hello_s`.
            WorkerLost: if the worker exits or closes its output before it is ready.
            WorkerFatal: if loading fails.
            WorkerTimeout: if sending `init` and loading exceed `load_timeout`.
            WorkerOOMKilled: if the worker is killed for memory while it loads.
        """
        self._closed = True
        self._owner_pid = os.getpid()
        _check_arguments(init, graces, max_line_bytes)
        self._max_line_bytes, self._request_timeout = max_line_bytes, request_timeout
        self._settings = settings if settings is not None else ExecutionProfile.packaged().worker
        self._supervisor = supervisor if supervisor is not None else current()
        self._memory_events = memory_events if memory_events is not None else cgroup_memory_events()
        self._oom_baseline = oom_kills(self._memory_events)
        self._graces, self._clock, self._reap_clock = graces, clock, reap_clock
        self._stderr: collections.deque[str] = collections.deque(maxlen=STDERR_TAIL_LINES)
        self._lines = Lines(clock, on_hint=lambda: logger.warning(ESCALATE_HINT))
        self._proc: subprocess.Popen[bytes] | None = None
        self._pumps: list[Pump] = []
        self._reaped = WakeEvent()
        self._exited = WakeEvent()
        self._run_lock = threading.Lock()
        self._run_owner: int | None = None
        self._constructing: int | None = None
        self._closed_while_starting = False
        self._run_idle = WakeEvent()
        self._run_idle.set()
        self._channel_lock = threading.Lock()
        self._shutdown_lock = threading.Lock()
        self._shutting_down: set[int] = set()
        self._closed_by_caller = False
        self._stopped = self._released = False
        self._init_names: set[str] = set()
        self.hello: dict[str, Any] = {}
        self._wake = WakeEvent()
        try:
            self._array_dir = Path(tempfile.mkdtemp(prefix="senselab-arrays-", dir=array_parent)).absolute()
        except BaseException:
            self._close_wake()
            self._stopped = self._released = True
            raise
        self._closed = False
        self._constructing = threading.get_ident()
        try:
            wire_init = to_wire(
                {"array_dir": str(self._array_dir), **init},
                array_dir=self._array_dir,
                at="init",
                limit=self._max_line_bytes,
            )
            self._init_names = self._owned(array_paths(wire_init))
            self._start(python, module, variables or {})
            self.hello = self._handshake(expect_runtime or runtime_identity())
            deadline = Deadline(load_timeout, clock.now)
            self._send(dump_line({"init": wire_init}, "init", limit=self._max_line_bytes), deadline)
            self._receive(deadline, "loading the backend", "ready")
            if self._closed_while_starting:
                raise WorkerLost("the client was closed while it was starting")
        except BaseException as exc:
            raised = self._abort_start(exc)
            if raised is exc:
                raise
            raise raised from exc
        finally:
            self._constructing = None

    def _abort_start(self, exc: BaseException) -> BaseException:
        """Stop the worker a constructor failed to start with `exc`; return what the constructor raises."""
        raised = exc
        if self._closed_by_caller and isinstance(exc, Exception) and not isinstance(exc, WorkerLost):
            raised = WorkerLost("the client was closed while it was starting")
        try:
            self._fail(raised)
        finally:
            if not (self._stopped and self._released):
                self._shutdown(graceful=False)
        return self._typed(raised)

    @property
    def array_dir(self) -> Path:
        """The directory this client created for array files."""
        return self._array_dir

    @property
    def graces(self) -> ShutdownGraces:
        """The graces this client stops its worker within, fixed at construction."""
        return self._graces

    @property
    def alive(self) -> bool:
        """Whether the worker process is running and not discarded."""
        return not self._closed and self._proc is not None and not self._exited.is_set()

    def wait_exited(self, timeout: float) -> bool:
        """Wait up to `timeout` seconds on the client's clock for the worker process to exit; return whether it has."""
        return self._await_leader(timeout, self._clock) is True

    @property
    def returncode(self) -> int | None:
        """The worker process's exit code once it has been reaped, else `None`."""
        return None if self._proc is None else self._proc.returncode

    def run(self, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
        """Run one request and return one result per item, in order.

        Each result is `{"id", "outputs"}` with arrays loaded, or `{"id", "error"}` with the error
        object's `fault` as a `FaultClass`. An item whose inputs have no wire form fails alone, with
        its content error (`ValueTooLarge`, a resource error, if they cannot fit a line), and is not
        sent. One `request_timeout` covers sending the request, receiving the response and reading
        its arrays.

        Raises:
            ConcurrentUse: if another `run` on this client is in flight; that call is unaffected.
            ValueError: if `items` or `params` are malformed or `params` has no wire form.
            ValueTooLarge: if `params` cannot fit one wire line, or the items that each fit alone do
                not fit one line together; an item that cannot fit alone fails alone instead.
            ProtocolError, WorkerLost, WorkerFatal: infrastructure faults; the worker is discarded.
            WorkerTimeout: if the request exceeds `request_timeout`; the worker is killed.
            WorkerOOMKilled: if the worker is killed for memory during the request.
        """
        if self._foreign():
            raise WorkerLost(f"this client belongs to process {self._owner_pid}; start a new WorkerClient")
        if not self._run_lock.acquire(blocking=False):
            raise ConcurrentUse("run is already in flight on this client; use one client per thread")
        self._run_owner = threading.get_ident()
        self._run_idle.clear()
        try:
            return self._run(items, params)
        except Exception as exc:
            if self._closed_by_caller and not isinstance(exc, WorkerLost):
                lost = WorkerLost("the client was closed during the run")
                self._fail(lost)
                raise lost from exc
            raise
        finally:
            try:
                if not self._closed:
                    self._remove_arrays(keep=self._init_names)
            finally:
                self._run_owner = None
                try:
                    if self._closed:
                        self._shutdown(graceful=False)
                finally:
                    self._run_idle.set()
                    self._run_lock.release()

    def close(self) -> None:
        """Stop the worker's process group and remove this client's files, within `graces.bound`.

        A leader that SIGKILL does not end within `settings.sigkill_reap_cap_s` adds that cap to the bound.

        Safe to call twice and from another thread; a `run` in flight then raises `WorkerLost`.
        Called again on a thread already closing this client, as from a signal handler, it returns at
        once and the outer call finishes. Called on the thread running `run`, as from a signal
        handler, it marks the client closed and returns; that `run`, if it has not finished, stops
        the worker and raises `WorkerLost`. In a forked child it closes only the child's copies of
        the client's descriptors.
        """
        if self._foreign():
            self._disown()
            return
        if not self._closed:
            self._closed_by_caller = True
        if threading.get_ident() in (self._run_owner, self._constructing):
            self._closed_while_starting = self._closed_while_starting or self._constructing is not None
            self._closed = True
            self._lines.put(None)
            self._wake.set()
            return
        self._shutdown(graceful=self._run_owner is None)

    def __enter__(self) -> "WorkerClient":
        """Return the client."""
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        """Close the client."""
        self.close()

    def __del__(self) -> None:
        """Close a client that was never closed, with a `ResourceWarning`, and finish a shutdown that was cut short."""
        if getattr(self, "_released", True) and getattr(self, "_stopped", True):
            return
        try:
            if self._foreign():
                self._disown()
                return
            if not self._closed:
                warnings.warn(f"WorkerClient for {self._array_dir} was not closed", ResourceWarning, source=self)
            self._shutdown(graceful=not self._closed)
        except Exception:  # noqa: BLE001 - a finaliser must not raise
            logger.exception("closing a leaked WorkerClient failed")

    def _foreign(self) -> bool:
        """Whether this is a copy of the client in a process forked from its owner."""
        return os.getpid() != self._owner_pid

    def _disown(self) -> None:
        """In a forked child, close the child's copies of the client's descriptors; touch nothing the owner has."""
        self._closed = True
        self._stopped = self._released = True
        proc = self._proc
        streams = [] if proc is None else [proc.stdin, proc.stdout, proc.stderr]
        for stream in streams:
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        for pump in self._pumps:
            pump.close()
        self._close_wake()

    def _close_wake(self) -> None:
        self._lines.close()
        for event in (self._wake, self._exited, self._reaped, self._run_idle, *(pump.ended for pump in self._pumps)):
            event.close()

    def _run(self, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
        if self._closed:
            raise WorkerLost("worker was discarded or closed; start a new WorkerClient", returncode=self.returncode)
        request_id = str(uuid.uuid4())
        try:
            validate_message({"id": request_id, "items": items, "params": params}, "request")
        except ProtocolError as exc:
            raise ValueError(f"malformed request: {exc}") from exc
        wire_params = to_wire(params, array_dir=self._array_dir, at="params", limit=self._max_line_bytes)
        results: list[dict[str, Any]] = [{} for _ in items]
        sent: list[tuple[int, dict[str, Any]]] = []
        for i, item in enumerate(items):
            try:
                sent.append(
                    (
                        i,
                        {
                            "id": item["id"],
                            "inputs": to_wire(
                                item["inputs"], array_dir=self._array_dir, at="inputs", limit=self._max_line_bytes
                            ),
                        },
                    )
                )
            except Exception as exc:
                results[i] = {"id": item["id"], "error": _mapped(error_record(exc))}
        sent, line = _request_line(request_id, sent, wire_params, results, self._max_line_bytes)
        if not sent:
            return results
        request = {"id": request_id, "items": [wire for _, wire in sent]}
        deadline = Deadline(self._request_timeout, self._clock.now)
        try:
            self._send(line, deadline)
            replies = self._read_replies(request, deadline)
        except BaseException as exc:
            self._fail(exc)
            typed = self._typed(exc)
            if typed is exc:
                raise
            raise typed from exc
        for (i, _), reply in zip(sent, replies):
            results[i] = reply
        return results

    def _start(self, python: str | os.PathLike[str], module: str, variables: Mapping[str, str]) -> None:
        pipe = subprocess.PIPE
        started = launch(python, variables)
        argv = started.module(LAUNCHER, module)
        with self._shutdown_lock:
            if self._closed:
                raise WorkerLost("the client was closed before its worker started")
            self._proc = proc = started.start(argv, supervisor=self._supervisor, stdin=pipe, stdout=pipe, stderr=pipe)
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        os.set_blocking(proc.stdin.fileno(), False)
        tail = self._stderr

        def keep(line: bytes | None) -> None:
            if line is not None:
                tail.append(line.decode("utf-8", "replace").rstrip("\n"))

        stdout = Pump(proc.stdout.fileno(), MAX_LINE_BYTES + 1, self._lines.put, keep_partial=False)
        self._pumps = [stdout, Pump(proc.stderr.fileno(), _STDERR_LINE_BYTES, keep, keep_partial=True)]
        threading.Thread(target=_reap, args=(proc.pid, self._exited, stdout, self._reaped), daemon=True).start()

    def _handshake(self, expected_runtime: str) -> dict[str, Any]:
        deadline = Deadline(self._settings.hello_s, self._clock.now)
        hello: dict[str, Any] | None = None
        while True:
            try:
                line = self._lines.get(deadline)
            except queue.Empty:
                break
            if line is None:
                self._lines.put(None)
                raise WorkerLost("the worker exited or closed its output before its hello")
            try:
                msg = parse_line(line)
            except ProtocolError:
                logger.warning("worker wrote a non-JSON line before its hello: %r", line[:_LOGGED_LINE_BYTES])
                continue
            try:
                hello = validate_message(msg, "hello")["hello"]
            except ProtocolError as exc:
                raise ProtocolMismatch(
                    f"first message is not a hello: {exc}; host expects wire {WIRE_VERSION!r}"
                ) from exc
            break
        got = (hello.get("wire"), hello.get("runtime")) if hello is not None else None
        if hello is None or got != (WIRE_VERSION, expected_runtime):
            raise ProtocolMismatch(
                f"worker hello gave (wire, runtime) = {got!r}; host expects ({WIRE_VERSION!r}, {expected_runtime!r})"
            )
        return hello

    def _send(self, line: bytes, deadline: Deadline, *, stopping: bool = False) -> None:
        """Write `line` by non-blocking writes, each under the channel lock and only while the client is open.

        With `stopping`, the line is written though the client is closed, for as long as its stdin is open.
        """
        assert self._proc is not None and self._proc.stdin is not None
        stdin = self._proc.stdin
        view = memoryview(line)
        with self._wake.held() as wake, selectors.DefaultSelector() as sel:
            if wake >= 0:
                sel.register(wake, selectors.EVENT_READ)
            watched = False
            while view:
                with self._channel_lock:
                    if (self._closed and not stopping) or stdin.closed:
                        raise WorkerLost("the client was closed while sending to the worker")
                    fd = stdin.fileno()
                    if not watched:
                        sel.register(fd, selectors.EVENT_WRITE)
                        watched = True
                    try:
                        view = view[os.write(fd, view) :]
                        continue
                    except BlockingIOError:
                        pass
                    except OSError as exc:
                        raise WorkerLost(f"cannot write to the worker: {exc}") from exc
                deadline.check("sending to the worker")
                self._clock.select(sel, deadline.remaining())

    def _write_stop(self) -> None:
        """Write the stop line if the pipe takes it at once."""
        with contextlib.suppress(WorkerLost, TimeoutError):
            self._send(dump_line({"stop": True}, "stop"), Deadline(0.0, self._clock.now), stopping=True)

    def _retire_channel(self) -> None:
        """Close the worker's stdin under the channel lock, then wake a `_send` waiting on it."""
        assert self._proc is not None and self._proc.stdin is not None
        with self._channel_lock:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        self._wake.set()

    def _receive(self, deadline: Deadline, what: str, *kinds: Kind) -> dict[str, Any]:
        """Return the next line as a message of one of `kinds`, the first that has its key; a `fatal` raises."""
        assert self._proc is not None
        try:
            line = self._lines.get(deadline)
        except queue.Empty:
            deadline.check(what)
            raise TimeoutError(f"{what} did not finish in time") from None
        if line is None:
            self._lines.put(None)
            if self._closed_by_caller:
                raise WorkerLost(f"the client was closed while {what}")
            raise WorkerLost(f"worker closed its output while {what}")
        if len(line) > self._max_line_bytes:
            raise LineTooLarge(len(line), self._max_line_bytes)
        msg = parse_line(line)
        if "fatal" in msg:
            raise WorkerFatal(_fatal_record(validate_message(msg, "fatal")["error"]), from_load="ready" in kinds)
        kind = next((k for k in kinds if k in msg), kinds[-1])
        return validate_message(msg, kind)

    def _read_replies(self, request: dict[str, Any], deadline: Deadline) -> list[dict[str, Any]]:
        """Read one result line per item, in request order, then `done`."""
        replies = []
        shared: dict[str, numpy.ndarray] = {}
        for item in request["items"]:
            reply = self._receive(deadline, "running the request", "result")
            if (reply["id"], reply["item"]) != (request["id"], item["id"]):
                raise ProtocolError(
                    f"expected the result of item {item['id']!r} of request {request['id']!r}, "
                    f"got item {reply['item']!r} of request {reply['id']!r}"
                )
            replies.append(self._decode_result(reply, deadline, shared))
        done = self._receive(deadline, "running the request", "done")
        if (done["id"], done["done"]) != (request["id"], len(request["items"])):
            raise ProtocolError(
                f"expected done for {len(request['items'])} items of request {request['id']!r}, got {done!r}"
            )
        device = (done["device_peak_bytes"], done["device_allocated_bytes"]) if "device_peak_bytes" in done else None
        request_reports.record(
            len(request["items"]), since_load=done.get("since_load"), load_s=done.get("load_s"), device=device
        )
        return replies

    def _decode_result(
        self, result: dict[str, Any], deadline: Deadline, shared: dict[str, numpy.ndarray]
    ) -> dict[str, Any]:
        if "error" in result:
            return item_error(result["item"], result["error"])
        try:
            outputs = from_wire(
                result["outputs"],
                array_dir=self._array_dir,
                deadline=deadline,
                shared=shared,
            )
        except ArrayIntegrityError as exc:
            return {"id": result["item"], "error": _mapped(error_record(exc))}
        return {"id": result["item"], "outputs": outputs}

    def _owned(self, paths: set[Path]) -> set[str]:
        root = self._array_dir.resolve()
        return {p.name for p in paths if p.parent.resolve() == root}

    def _remove_arrays(self, *, keep: set[str]) -> None:
        try:
            names = os.listdir(self._array_dir)
        except Exception as exc:  # noqa: BLE001 - cleanup is total; it never replaces a result
            logger.warning("cannot list array directory %s: %s", self._array_dir, exc)
            return
        for name in names:
            if name in keep:
                continue
            path = self._array_dir / name
            try:
                remove_owned(self._array_dir, path, pattern=ARRAY_FILE)
            except Exception as exc:  # noqa: BLE001 - cleanup is total; it never replaces a result
                logger.warning("cannot remove array file %s: %s", path, exc)

    def _fail(self, exc: BaseException) -> None:
        """Stop the worker for the host fault `exc`, then give `exc` the exit code and the stderr tail."""
        self._closed = True
        if isinstance(exc, WorkerLost) and not self._closed_by_caller:
            self._await_leader(self._graces.exit_code_wait, self._clock)
        self._shutdown(graceful=isinstance(exc, ProtocolMismatch))
        if isinstance(exc, WorkerLost) and exc.returncode is None:
            exc.returncode = self.returncode
        if isinstance(exc, (InfrastructureFault, TimeoutError)):
            exc.add_note(
                f"worker exit code {_code_text(self.returncode)}; stderr, last {len(self._stderr)} lines:\n"
                + "\n".join(self._stderr)
            )

    def _typed(self, exc: BaseException) -> BaseException:
        """Return the resource fault a host fault is, its notes kept: a timeout, or a SIGKILL under an OOM kill."""
        if isinstance(exc, TimeoutError) and not isinstance(exc, ResourceFault):
            typed: BaseException = WorkerTimeout(str(exc))
        elif isinstance(exc, WorkerLost) and exc.returncode == -signal.SIGKILL and self._oom_killed():
            typed = WorkerOOMKilled(f"the worker was killed for memory: {exc}", returncode=exc.returncode)
        else:
            return exc
        for note in getattr(exc, "__notes__", ()):
            typed.add_note(note)
        return typed

    def _oom_killed(self) -> bool:
        """Whether the cgroup recorded an out-of-memory kill since this client started."""
        now = oom_kills(self._memory_events)
        return self._oom_baseline is not None and now is not None and now > self._oom_baseline

    def _shutdown(self, *, graceful: bool) -> None:
        """Run each shutdown step not yet completed: stop the group, then, once no run is in flight, remove files.

        If the steps are interrupted, the group is SIGKILLed and the steps are finished, with signals held,
        before the interruption propagates.
        """
        if self._foreign():
            self._disown()
            return
        me = threading.get_ident()
        if me in self._shutting_down:
            return
        try:
            self._shutting_down.add(me)
            self._closed = True
            try:
                with _signals_deferred(escalate=True, request_hint=self._lines.request_hint):
                    self._steps(graceful=graceful, me=me)
            except BaseException:
                with _signals_deferred(escalate=False):
                    try:
                        self._kill_group_now()
                        self._steps(graceful=False, me=me)
                    except BaseException:  # noqa: BLE001 - the first interruption is the one raised
                        logger.exception("finishing an interrupted shutdown failed")
                raise
        finally:
            self._shutting_down.discard(me)

    def _steps(self, *, graceful: bool, me: int) -> None:
        bound = Deadline(self._graces.bound, self._clock.now)
        if self._acquire_shutdown(bound):
            try:
                if not self._stopped:
                    self._stop(graceful=graceful)
            finally:
                self._shutdown_lock.release()
        if self._run_owner not in (None, me):
            self._clock.wait(self._run_idle, bound.remaining() or 0.0)
        if self._acquire_shutdown(bound):
            try:
                if not self._released and self._run_owner in (None, me):
                    self._release()
            finally:
                self._shutdown_lock.release()

    def _acquire_shutdown(self, bound: Deadline) -> bool:
        if self._shutdown_lock.acquire(timeout=max(bound.remaining() or 0.0, 0.0)):
            return True
        logger.error("another thread's shutdown of this client did not finish within %s s", self._graces.bound)
        return False

    def _stop(self, *, graceful: bool) -> None:
        try:
            self._terminate(graceful=graceful)
        except Exception:  # noqa: BLE001 - shutdown is total
            logger.exception("stopping the worker failed")
            self._kill_group_now()
            return
        self._stopped = True

    def _kill_group_now(self) -> None:
        """SIGKILL the group if its leader is still this client's child."""
        proc = self._proc
        if proc is not None and (
            not _exit_seen(proc.pid, self._exited)
            or _leader_held(proc.pid, self._exited, self._settings.leader_probe_s)
        ):
            self._sigkill_group()

    def _signal_leader_group(self, sig: signal.Signals) -> bool:
        """Send `sig` to the leader's group; return whether it was sent.

        Nothing is sent once the leader is reaped or left to the supervisor. Every signal to the group comes here.
        """
        proc = self._proc
        if proc is None or proc.returncode is not None or self._left_to_supervisor:
            return False
        pid = proc.pid
        return _signal_group(pid, sig, leader_exited=lambda: _exit_seen(pid, self._exited))

    def _await_leader(
        self, timeout: float, clock: Clock, *, group: bool = False, reap: bool = False, reaper: bool = False
    ) -> bool | None:
        """Wait up to `timeout` on `clock` for the leader's exit and, with `group`, its group to empty; then reap it.

        Returns whether that was seen, or None, at once, once the leader is left to the supervisor. With `reap`, a
        leader seen to exit is reaped, and one not seen by its reap deadline is left to the supervisor and logged.
        With `reaper`, waits instead for the reaper thread to finish. Every wait on the leader comes here.
        """
        proc = self._proc
        if proc is None or self._left_to_supervisor:
            return None
        if reaper:
            return clock.wait(self._reaped, timeout)
        pid, poll_max_s = proc.pid, self._settings.group_poll_max_s
        if group:
            live = self._supervisor.group_live
            seen = _members_gone(pid, self._exited, Deadline(timeout, clock.now), live, clock, poll_max_s)
        else:
            seen = proc.returncode is not None or _wait_for_exit(pid, self._exited, timeout, clock, poll_max_s)
        if reap and seen and proc.returncode is None:
            self._supervisor.released(pid)
            proc.wait()
        elif reap and not seen and self._reap_deadline is not None:
            self._left_to_supervisor = True
            logger.error(UNKILLED_LEADER, pid)
        return seen

    def _sigkill_group(self) -> None:
        """SIGKILL the leader's group; once sent, reap the leader within its reap deadline.

        The first SIGKILL sent starts that deadline, `sigkill_reap_cap_s` on the reap clock.
        """
        if self._signal_leader_group(signal.SIGKILL):
            if self._reap_deadline is None:
                self._reap_deadline = Deadline(self._settings.sigkill_reap_cap_s, self._reap_clock.now)
            self._reap_leader()

    def _reap_leader(self) -> None:
        """Reap the leader once its exit is seen, waiting on the reap clock until its reap deadline (none unset)."""
        deadline = self._reap_deadline
        self._await_leader(0.0 if deadline is None else deadline.remaining() or 0.0, self._reap_clock, reap=True)

    def _release(self) -> None:
        self._remove_arrays(keep=set())
        try:
            os.rmdir(self._array_dir)
        except FileNotFoundError:
            pass
        except OSError:
            try:
                left = sorted(os.listdir(self._array_dir))
            except OSError:
                left = []
            logger.warning("left %s: it holds names this client did not write: %s", self._array_dir, left)
        self._close_wake()
        self._released = True

    def _signal_group_until_gone(self, pgid: int, stop: Deadline) -> None:
        self._signal_leader_group(signal.SIGTERM)
        self._signal_leader_group(signal.SIGCONT)
        if not self._await_leader(stop.remaining() or 0.0, self._clock, group=True):
            self._sigkill_group()
            if self._await_leader(self._graces.kill, self._clock, group=True) is False:
                logger.error("worker process group %d still has members after SIGKILL", pgid)

    def _stop_group(self, proc: subprocess.Popen[bytes], stop: Deadline) -> None:
        """Signal the unreaped leader's group until gone in `stop`; reap the leader once it exited or was SIGKILLed."""
        pgid = proc.pid
        held = _leader_held(pgid, self._exited, self._settings.leader_probe_s)
        if held:
            try:
                self._signal_group_until_gone(pgid, stop)
            except Exception:
                logger.exception("stopping worker process group %d failed; sending SIGKILL", pgid)
                self._sigkill_group()
                self._await_leader(self._graces.kill, self._clock)
        elif held is None:
            logger.warning(
                "worker %d: cannot tell whether it is still unreaped; its process group is not signalled", pgid
            )
        else:
            logger.warning("worker %d was reaped outside this client; its process group is not signalled", pgid)
            self._supervisor.released(pgid)
        if self._exited.is_set():
            self._reap_leader()

    def _terminate(self, *, graceful: bool) -> None:
        """Stop the group and reap its leader, then stop the pipe readers; each part may be run again."""
        proc = self._proc
        if proc is None:
            return
        assert proc.stdout is not None and proc.stderr is not None
        pgid = proc.pid
        stop = Deadline(self._graces.stop, self._clock.now)
        if graceful and not self._exited.is_set():
            self._write_stop()
        self._retire_channel()
        if graceful:
            self._await_leader(max((stop.remaining() or 0.0) - self._graces.term, 0.0), self._clock)
        if proc.returncode is None:
            self._stop_group(proc, stop)
        join = Deadline(0.0 if sys.is_finalizing() else self._graces.join, self._clock.now)
        for pump in self._pumps:
            pump.finish()
        ended = [pump.ended for pump in self._pumps]
        for event in ended:
            self._clock.wait(event, join.remaining() or 0.0)
        reaped = not self._pumps or self._await_leader(join.remaining() or 0.0, self._clock, reaper=True)
        self._lines.put(None)
        if not (reaped and all(event.is_set() for event in ended)):
            if reaped is not None and not sys.is_finalizing():
                logger.warning(
                    "worker %d: pipe readers did not stop within %s s; its pipes stay open", pgid, self._graces.join
                )
            return
        for pump in self._pumps:
            pump.close()
        proc.stdout.close()
        proc.stderr.close()


def _request_line(
    request_id: str,
    sent: list[tuple[int, dict[str, Any]]],
    params: object,
    results: list[dict[str, Any]],
    limit: int,
) -> tuple[list[tuple[int, dict[str, Any]]], bytes]:
    """Return the items left to send and their request line; no items and an empty line if none is left.

    An item whose request alone, with `params`, cannot fit one line of `limit` bytes gets its
    `ValueTooLarge` in `results` and is left off.

    Raises:
        ValueTooLarge: if `params` with an empty item cannot fit one line, or the items that each
            fit alone do not fit together.
    """

    def dump(items: list[dict[str, Any]]) -> bytes:
        return dump_line({"id": request_id, "items": items, "params": params}, "request", limit=limit)

    if not sent:
        return sent, b""
    try:
        return sent, dump([wire for _, wire in sent])
    except LineTooLarge as exc:
        whole = exc
    empty = {"id": "", "inputs": {}}
    try:
        frame = len(dump([empty])) - wire_size(empty)
    except LineTooLarge as exc:
        raise ValueTooLarge(f"params do not fit one wire line with any item: {exc}") from exc
    kept: list[tuple[int, dict[str, Any]]] = []
    for i, wire in sent:
        size = frame + wire_size(wire)
        if size > limit:
            fault = ValueTooLarge(f"item {wire['id']!r} needs a {size}-byte request line; limit {limit}")
            results[i] = {"id": wire["id"], "error": _mapped(error_record(fault))}
        else:
            kept.append((i, wire))
    if not kept:
        return kept, b""
    try:
        if len(kept) == len(sent):
            raise whole
        return kept, dump([wire for _, wire in kept])
    except LineTooLarge as exc:
        raise ValueTooLarge(f"request of {len(kept)} items does not fit one line; send fewer items: {exc}") from exc


def item_error(item_id: str, record: dict[str, Any]) -> dict[str, Any]:
    """Return the result of item `item_id` failing with the error record `record`; log a classification gap."""
    error = _mapped(record)
    if error["gap"]:
        logger.warning("worker fault classification gap: %s: %s", error["type"], error["message"])
    return {"id": item_id, "error": error}


def _mapped(error: dict[str, Any]) -> dict[str, Any]:
    """Return a validated wire error record with `fault` as a `FaultClass`."""
    return {**error, "fault": FaultClass(error["fault"])}


def _fatal_record(error: object) -> dict[str, Any]:
    """Return a `fatal` message's error object as an error record; total over any JSON value.

    `type` and `message` are kept when they are strings, else replaced by placeholders naming what
    was received. A missing or unknown `fault`, or a `gap` that is not a bool, makes the record
    `infrastructure` with `gap: true`.
    """
    fields: dict[str, Any] = dict(error) if type(error) is dict else {}
    record: dict[str, Any] = {**fields}
    record["type"] = fields["type"] if type(fields.get("type")) is str else "<unknown>"
    if type(fields.get("message")) is str:
        record["message"] = fields["message"]
    else:
        record["message"] = wire_text(f"<no message; the worker sent {json.dumps(error)[:_LOGGED_LINE_BYTES]}>")
    record["traceback"] = fields["traceback"] if type(fields.get("traceback")) is str else ""
    fault = fields.get("fault")
    known = type(fault) is str and fault in FAULTS and type(fields.get("gap")) is bool
    record["fault"] = FaultClass(fault) if known else FaultClass.INFRASTRUCTURE
    record["gap"] = fields["gap"] if known else True
    return record
