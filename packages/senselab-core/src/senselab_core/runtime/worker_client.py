"""The host side of the worker wire protocol: talk to a worker in its process group, map its faults, stop it."""

import collections
import contextlib
import json
import logging
import math
import os
import queue
import selectors
import subprocess
import sys
import tempfile
import threading
import uuid
import warnings
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Protocol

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
    MAX_TEXT_CHARS,
    ArrayIntegrityError,
    FaultClass,
    InfrastructureFault,
    ProtocolError,
    ResourceFault,
    ValueTooLarge,
    at_load,
    error_record,
    wire_escape,
    wire_text,
)
from senselab_worker.ownership import ARRAY_FILE, remove_owned

from senselab_core.runtime import request_reports
from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.execution_settings import WorkerSettings
from senselab_core.runtime.hardware import read_start_time
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.worker_pipes import Lines, Pump, WakeEvent

LAUNCHER = "senselab_worker.launch"
STDERR_TAIL_LINES = 100
_STDERR_LINE_BYTES: Final = 64 * 2**10  # invariant: the longest stderr line kept in a failure's tail, a diagnostic cut
_LOGGED_LINE_BYTES: Final = 200  # invariant: the longest worker line quoted in a log message, a diagnostic cut

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShutdownGraces:
    """How long each step of stopping a worker may take, in seconds.

    Every grace is a positive finite real number, and `bound` is at most `threading.TIMEOUT_MAX`.

    Raises:
        ValueError: on construction with a grace outside those ranges, or one that is not a real number.
    """

    stop: float
    """From the stop line (or, ungraceful, SIGTERM) to SIGKILL."""
    kill: float
    """After SIGKILL, for the group to be gone."""
    join: float
    """For the exit watcher and the pipe readers to stop."""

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
            if value <= 0 or value > threading.TIMEOUT_MAX:
                raise ValueError(f"grace {f.name} must be positive and at most {threading.TIMEOUT_MAX} s, got {value}")
        if self.bound > threading.TIMEOUT_MAX:
            raise ValueError(f"graces bound {self.bound} s exceeds threading.TIMEOUT_MAX ({threading.TIMEOUT_MAX})")

    @classmethod
    def of(cls, settings: WorkerSettings) -> "ShutdownGraces":
        """Return the graces of the profile's `worker` section."""
        return cls(stop=settings.stop_s, kill=settings.kill_s, join=settings.join_s)

    @property
    def bound(self) -> float:
        """The longest `close` and every host fault take, before pydra's one-second reap of the group's leader."""
        return self.stop + self.kill + self.join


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

    @property
    def carried_raised(self) -> object:
        """The class and the place the worker's error object states."""
        return self.error.get("raised")


class WorkerTimeout(ResourceFault, TimeoutError):
    """The worker did not load, or answer a request, within its timeout; it was stopped."""


class WorkerOOMKilled(ResourceFault):
    """The worker was lost while its cgroup recorded an out-of-memory kill; `returncode` is its code."""

    def __init__(self, message: str, *, returncode: int | None) -> None:
        """Carry the message and the worker's exit code."""
        super().__init__(message)
        self.returncode = returncode


class ConcurrentUse(InfrastructureFault):
    """`run` was called while another `run` on the same client was in flight."""


class WorkerGroup(Protocol):
    """A started process group whose leader runs the worker with its stdin, stdout and stderr piped.

    `pydra.engine.procgroup.ProcessGroup` is one.
    """

    proc: "subprocess.Popen[bytes]"

    def members(self) -> list[int]:
        """The pids of the group's live members and descendants."""

    def stop(self, term_timeout: float, kill_timeout: float) -> None:
        """SIGTERM the group, SIGKILL it after `term_timeout`, wait up to `kill_timeout` and reap; then nothing."""


def _watch_exit(  # noqa: PLR0913 - the worker, its start, its output, the stop, the end and the period
    pid: int, start: str | None, stdout: Pump, closed: threading.Event, done: threading.Event, poll_s: float
) -> None:
    """Finish the stdout pump once process `pid` has gone, looking every `poll_s` real seconds until `closed`.

    It has gone when no process has its pid or the start time there is not `start` (when known); a look that fails
    looks again. A descendant holding the worker's stdout keeps its group alive after it exits; finishing the pump
    ends the reply the client awaits. `done` is set on return.
    """
    try:
        while not closed.wait(poll_s):
            try:
                now = read_start_time(pid, poll_s)
            except LookupError:
                continue
            if now is None or (start is not None and now != start):
                stdout.finish()
                return
    finally:
        done.set()


def _check_arguments(init: dict[str, Any], graces: object, max_line_bytes: object) -> None:
    """Raise the `ValueError` or `TypeError` a `WorkerClient`'s arguments earn."""
    if "array_dir" in init:
        raise ValueError("init key 'array_dir' is reserved")
    if graces is not None and type(graces) is not ShutdownGraces:
        raise TypeError(f"graces must be a ShutdownGraces, got {type(graces).__name__}")
    if type(max_line_bytes) is not int or not 0 < max_line_bytes <= MAX_LINE_BYTES:
        raise ValueError(f"max_line_bytes must be an int in [1, {MAX_LINE_BYTES}], got {max_line_bytes!r}")


def _code_text(returncode: int | None) -> str:
    return "unknown" if returncode is None else str(returncode)


class WorkerClient:
    """The client of a worker running `python -I -m senselab_worker.launch <module>` in `group`, over the wire.

    `module` defines `load` and `handle` (see `senselab_worker.launch`). The client makes its own
    `array_dir` under `array_parent` (the system temporary directory if `None`) and deletes only the
    array files in it, never other names: after each request every array file except those `init`
    references, and on close all of them and then the directory if it is empty. The client owns `group`:
    `close` and every host fault stop it (`WorkerGroup.stop`) within its graces' `bound`. One `run` may be in
    flight at a time. Host faults (`ProtocolMismatch`, `ProtocolError`, `WorkerLost`, `WorkerFatal`,
    `WorkerTimeout`) discard the worker and carry its exit code and last stderr lines as a note.
    `hello` holds the worker's hello.

    Shutdown is two steps, stopping the group and then removing the files, each recorded only once it has
    completed and each run once; an interrupted shutdown removes the files before the interruption propagates, and a
    group whose own stop was interrupted is ended by its lifeline. A copy of the client in a forked child is foreign:
    closing or collecting it closes only the child's descriptors.
    """

    def __init__(  # noqa: PLR0913, PLR0915 - keyword-only options; rolling the start back on failure
        self,
        group: WorkerGroup,
        *,
        init: dict[str, Any],
        array_parent: Path | None = None,
        expect_runtime: str | None = None,
        load_timeout: float | None = None,
        request_timeout: float | None = None,
        settings: WorkerSettings | None = None,
        graces: ShutdownGraces | None = None,
        max_line_bytes: int = MAX_LINE_BYTES,
        clock: Clock = SystemClock(),  # noqa: B008 - stateless
    ) -> None:
        """Check the worker's hello and wait until it has loaded `init`; stop `group` within `graces` if that fails.

        `max_line_bytes` bounds every line the client sends and every reply line it accepts after the hello;
        a longer reply is `LineTooLarge`, a `ProtocolError`. Every timeout is read and waited on `clock`; the graces
        of the group's stop are real seconds. `settings` is the profile's `worker` section (the packaged profile's
        when None).

        Raises:
            ValueError: if `init` uses the reserved key `array_dir` or has no wire form, `max_line_bytes` is
                not an int in `[1, MAX_LINE_BYTES]`, or the group's leader was started without its stdio piped.
            TypeError: if `graces` is not a `ShutdownGraces`.
            ProtocolMismatch: if the worker's first message is not a hello, its wire or runtime differ
                from the host's (`expect_runtime` overrides the host's runtime identity), or no hello
                arrives within `settings.hello_s`.
            WorkerLost: if the worker exits or closes its output before it is ready.
            WorkerFatal: if loading fails.
            WorkerTimeout: if sending `init` and loading exceed `load_timeout`.
        """
        self._closed = True
        self._owner_pid = os.getpid()
        _check_arguments(init, graces, max_line_bytes)
        self._group = group
        self._max_line_bytes, self._request_timeout = max_line_bytes, request_timeout
        self._settings = settings if settings is not None else ExecutionProfile.packaged().worker
        self._graces = graces if graces is not None else ShutdownGraces.of(self._settings)
        self._clock = clock
        self._stderr: collections.deque[str] = collections.deque(maxlen=STDERR_TAIL_LINES)
        self._lines = Lines(clock)
        self._proc: subprocess.Popen[bytes] | None = None
        self._pumps: list[Pump] = []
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
        self._unwatch, self._unwatched = threading.Event(), threading.Event()
        self._unwatched.set()
        try:
            self._array_dir = Path(tempfile.mkdtemp(prefix="senselab-arrays-", dir=array_parent)).absolute()
        except BaseException:
            self._close_wake()
            self._released = True
            self._shutdown(graceful=False)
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
            self._start()
            self.hello = self._handshake(expect_runtime or runtime_identity())
            self._watch(self.hello["pid"])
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
    def settings(self) -> WorkerSettings:
        """The profile's `worker` section this client runs under."""
        return self._settings

    @property
    def graces(self) -> ShutdownGraces:
        """The graces this client stops its worker within, fixed at construction."""
        return self._graces

    @property
    def request_timeout(self) -> float | None:
        """The seconds one `run` may take, fixed at construction; None: the caller bounds it."""
        return self._request_timeout

    @property
    def group(self) -> WorkerGroup:
        """The process group the worker runs in."""
        return self._group

    @property
    def alive(self) -> bool:
        """Whether the worker's output is open and the client has not discarded it."""
        return not self._closed and bool(self._pumps) and not self._pumps[0].ended.is_set()

    @property
    def returncode(self) -> int | None:
        """The exit code of the group's leader (the worker's own) once the group is stopped, else `None`."""
        return self._group.proc.returncode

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
        for event in (self._wake, self._run_idle, *(pump.ended for pump in self._pumps)):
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

    def _start(self) -> None:
        proc = self._group.proc
        if proc.stdin is None or proc.stdout is None or proc.stderr is None:
            raise ValueError("the worker's group was started without its stdin, stdout and stderr piped")
        self._proc = proc
        os.set_blocking(proc.stdin.fileno(), False)
        tail = self._stderr

        def keep(line: bytes | None) -> None:
            if line is not None:
                tail.append(line.decode("utf-8", "replace").rstrip("\n"))

        stdout = Pump(proc.stdout.fileno(), MAX_LINE_BYTES + 1, self._lines.put, keep_partial=False)
        self._pumps = [stdout, Pump(proc.stderr.fileno(), _STDERR_LINE_BYTES, keep, keep_partial=True)]

    def _watch(self, pid: int) -> None:
        """Start the thread that ends an awaited reply once the worker has exited (`_watch_exit`)."""
        poll_s = self._settings.exit_poll_s
        try:
            start = read_start_time(pid, poll_s)
        except LookupError:
            start = None
        else:
            if start is None:
                self._pumps[0].finish()
                return
        self._unwatched.clear()
        threading.Thread(
            target=_watch_exit,
            args=(pid, start, self._pumps[0], self._unwatch, self._unwatched, poll_s),
            name="senselab-worker-exit",
            daemon=True,
        ).start()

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
        tail = RequestTail(lambda: self._caught_up_tail(deadline))
        for item in request["items"]:
            reply = self._receive(deadline, "running the request", "result")
            if (reply["id"], reply["item"]) != (request["id"], item["id"]):
                raise ProtocolError(
                    f"expected the result of item {item['id']!r} of request {request['id']!r}, "
                    f"got item {reply['item']!r} of request {reply['id']!r}"
                )
            replies.append(self._decode_result(reply, deadline, shared, tail))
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
        self, result: dict[str, Any], deadline: Deadline, shared: dict[str, numpy.ndarray], tail: "RequestTail"
    ) -> dict[str, Any]:
        if "error" in result:
            error = result["error"]
            if error.get("fault") == FaultClass.INFRASTRUCTURE.value:
                error = {**error, "message": with_tail(str(error.get("message")), tail())}
            return item_error(result["item"], error)
        try:
            outputs = from_wire(
                result["outputs"],
                array_dir=self._array_dir,
                deadline=deadline,
                shared=shared,
            )
        except ArrayIntegrityError as exc:
            return {"id": result["item"], "error": _mapped(error_record(exc))}
        return {"id": result["item"], "outputs": outputs, **({"notes": result["notes"]} if "notes" in result else {})}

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
        self._shutdown(graceful=isinstance(exc, ProtocolMismatch))
        if isinstance(exc, WorkerLost) and exc.returncode is None:
            exc.returncode = self.returncode
        if isinstance(exc, (InfrastructureFault, TimeoutError)):
            exc.add_note(f"worker exit code {_code_text(self.returncode)}; {self._output_tail()}")

    def _output_tail(self) -> str:
        """Return the worker's last output lines (its stdout and stderr, one pipe), as a fault's note names them."""
        return f"stderr, last {len(self._stderr)} lines:\n" + "\n".join(self._stderr)

    def _caught_up_tail(self, deadline: Deadline) -> str:
        """Return `_output_tail` once the worker's output pipe holds nothing unread, or once `deadline` passes."""
        pump = self._pumps[1]
        while not pump.caught_up() and not deadline.expired():
            pump.ended.wait(self._settings.exit_poll_s)
        return self._output_tail()

    def _typed(self, exc: BaseException) -> BaseException:
        """Return the resource fault a host timeout is, its notes kept."""
        if not isinstance(exc, TimeoutError) or isinstance(exc, ResourceFault):
            return exc
        typed = WorkerTimeout(str(exc))
        for note in getattr(exc, "__notes__", ()):
            typed.add_note(note)
        return typed

    def _shutdown(self, *, graceful: bool) -> None:
        """Run each shutdown step not yet completed: stop the group, then, once no run is in flight, remove files.

        If the steps are interrupted, they are finished before the interruption propagates.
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
                self._steps(graceful=graceful, me=me)
            except BaseException:
                try:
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
            return
        self._stopped = True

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

    def _terminate(self, *, graceful: bool) -> None:
        """Close the channel; when `graceful`, send the stop line first and give the worker the `stop` window to exit.

        Then stop the exit watcher, stop what is left of the group, and stop the pipe readers.
        """
        proc = self._proc
        stop = Deadline(self._graces.stop, self._clock.now)
        if proc is not None:
            stdout = self._pumps[0].ended
            if graceful and not stdout.is_set():
                self._write_stop()
            self._retire_channel()
            if graceful:
                self._clock.wait(stdout, stop.remaining() or 0.0)
        join = Deadline(0.0 if sys.is_finalizing() else self._graces.join, self._clock.now)
        self._unwatch.set()
        self._clock.wait(self._unwatched, join.remaining() or 0.0)
        self._group.stop(stop.remaining() or 0.0, self._graces.kill)
        if proc is None:
            return
        assert proc.stdout is not None and proc.stderr is not None
        for pump in self._pumps:
            pump.finish()
        ended = [pump.ended for pump in self._pumps]
        for event in ended:
            self._clock.wait(event, join.remaining() or 0.0)
        self._lines.put(None)
        if not all(event.is_set() for event in ended):
            if not sys.is_finalizing():
                logger.warning(
                    "worker %d: pipe readers did not stop within %s s; its pipes stay open", proc.pid, self._graces.join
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


class RequestTail:
    """The worker's output tail for one request: read on first use, then the same text for every item that asks."""

    def __init__(self, read: Callable[[], str]) -> None:
        """Read the tail with `read`, at most once."""
        self._read = read
        self._text: str | None = None

    def __call__(self) -> str:
        """Return the tail, reading it the first time."""
        if self._text is None:
            self._text = self._read()
        return self._text


def with_tail(message: str, tail: str) -> str:
    """Return an item's error `message` and the worker's output `tail` as one wire text of at most `MAX_TEXT_CHARS`.

    The message keeps at most half the bound; the tail fills the rest from its end, where the root cause is.
    """
    head = wire_text(message)[: MAX_TEXT_CHARS // 2] + "\nworker "
    return head + wire_escape(tail)[-(MAX_TEXT_CHARS - len(head)) :]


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
