"""A worker that times out is stopped through its pydra process group; each timeout is read on the test clock."""

import contextlib
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from lease_clock_fixture import Called, ManualClock
from lifecycle_probes_fixture import Gate, gate, recorded_pids
from senselab_core.runtime import worker_client
from senselab_core.runtime.execution.providers import open_worker
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.worker_client import ShutdownGraces, WorkerClient, WorkerTimeout
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.processes import alive, state
from senselab_core.testing.waits import until
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import error_record

FAKE = "senselab_worker.fake"
PYTHON = source_tree_python()
pytestmark = pytest.mark.usefixtures("no_leaked_processes")

REQUEST_TIMEOUT_S = 8.0
"""A request timeout on the test clock, which a test reaches by advancing it."""


UNREACHED_S = 2.0**20
"""A wait no test advances the clock to."""


STOP_S = 2.0
"""The stop grace: real seconds the group has after SIGTERM, which only a stopped worker waits out."""


GRACES = ShutdownGraces(stop=STOP_S, kill=STOP_S, join=STOP_S)


def _waiting(clock: ManualClock, call: Called) -> None:
    """Assert `call` is parked on `clock`, then still parked after the clock passed half of `REQUEST_TIMEOUT_S`."""
    assert clock.parked(call.thread), "the call ended before it waited"
    clock.advance(REQUEST_TIMEOUT_S / 2)
    assert clock.parked(call.thread), "the call gave up before its timeout"


def _timed_out(clock: ManualClock, call: Called) -> BaseException:
    """Advance `clock` to the timeout of a call parked on it, then drive its stop; return what the call raised."""
    _waiting(clock, call)
    clock.advance_to(REQUEST_TIMEOUT_S)
    with pytest.raises(TimeoutError) as info:
        call.result()
    return info.value


def _hung_forking_client(  # noqa: PLR0913 - the clock, where the worker reports, and the variants of the request
    clock: ManualClock,
    pid_file: Path,
    g: Gate,
    array_parent: Path | None = None,
    mode: str = "hang",
    graces: ShutdownGraces = GRACES,
) -> tuple[WorkerClient, Called]:
    """A client over the forking backend, in a `mode` request that has recorded its grandchildren; it and the call."""
    client = open_worker(
        PYTHON,
        "backends.forking_backend_fixture",
        init={"pid_file": str(pid_file), "gate_port": g.port},
        array_parent=array_parent,
        request_timeout=REQUEST_TIMEOUT_S,
        graces=graces,
        clock=clock,
    )
    call = Called(lambda: client.run([{"id": "a", "inputs": {}}], {"mode": mode}), hang_s=clock.hang_s)
    g.entered()
    return client, call


@pytest.fixture
def hang_s(slack_tests: dict[str, Any]) -> float:
    """The real seconds a lost wake may last in these stop-path tests."""
    return float(slack_tests["stop_test"]["hang_s"])


@pytest.mark.logic
def test_timeout_is_resource_fault(
    array_parent: Path, lease_clock: Callable[..., ManualClock], slack_tests: dict[str, Any]
) -> None:
    """A request past its timeout is `WorkerTimeout`, a typed resource fault, and the worker is killed.

    A lost wake fails within `stop_test.hang_s` real seconds, not at the tier's budget.
    """
    hang_s = slack_tests["stop_test"]["hang_s"]
    clock = lease_clock(spends="park", hang_s=hang_s)
    client = open_worker(
        PYTHON,
        FAKE,
        init={},
        array_parent=array_parent,
        request_timeout=REQUEST_TIMEOUT_S,
        graces=GRACES,
        clock=clock,
    )
    call = Called(lambda: client.run([{"id": "a", "inputs": {}}], {FAULT_KEY: {"latency_s": 60}}), hang_s=clock.hang_s)
    error = _timed_out(clock, call)
    record = error_record(error)
    assert (record["fault"], record["gap"]) == ("resource", False) and isinstance(error, WorkerTimeout)
    assert not client.alive and error.__notes__
    client.close()


@pytest.mark.logic
def test_load_timeout_is_resource_fault(
    array_parent: Path, backends_importable: None, lease_clock: Callable[..., ManualClock], hang_s: float
) -> None:
    """A load not answered within its timeout is `WorkerTimeout`; the worker cannot answer first."""
    with pytest.raises(WorkerTimeout):
        open_worker(
            PYTHON,
            "backends.forking_backend_fixture",
            init={"load_mode": "hang"},
            array_parent=array_parent,
            load_timeout=0.0,
            graces=GRACES,
            clock=lease_clock(spends=False, hang_s=hang_s),
        )


@pytest.mark.contract
def test_forking_backend_leaves_no_survivor(
    tmp_path: Path, backends_importable: None, lease_clock: Callable[..., ManualClock]
) -> None:
    """A timed-out request leaves no grandchild running and the group stopped."""
    pid_file = tmp_path / "pids"
    clock = lease_clock(spends="park")
    with gate() as g:
        client, call = _hung_forking_client(clock, pid_file, g)
        _timed_out(clock, call)
    pids = recorded_pids(pid_file)
    assert len(pids) == 2 and not any(map(alive, pids))
    assert client.group.members() == []
    client.close()


@pytest.mark.contract
def test_timeout_returns_though_a_grandchild_holds_stderr(
    tmp_path: Path, backends_importable: None, lease_clock: Callable[..., ManualClock]
) -> None:
    """A backend that leaves a grandchild on stderr and hangs: `run` alone returns and kills it.

    The grandchildren start in `load`, so they exist before the request's timeout starts.
    """
    pid_file = tmp_path / "pids"
    init = {"pid_file": str(pid_file), "spawn_at_load": True}
    clock = lease_clock(spends="park")
    client = open_worker(
        PYTHON,
        "backends.forking_backend_fixture",
        init=init,
        request_timeout=REQUEST_TIMEOUT_S,
        graces=GRACES,
        clock=clock,
    )
    assert len(recorded_pids(pid_file)) == 2
    call = Called(lambda: client.run([{"id": "a", "inputs": {}}], {"mode": "hang"}), hang_s=clock.hang_s)
    _timed_out(clock, call)
    assert not client.alive and not any(map(alive, recorded_pids(pid_file)))
    client.close()


@pytest.mark.contract
def test_send_to_wedged_worker_respects_deadline(
    array_parent: Path, backends_importable: None, lease_clock: Callable[..., ManualClock]
) -> None:
    """An 8 MB request to a worker that has stopped reading times out at `request_timeout`, not before."""
    clock = lease_clock(spends="park")
    client = open_worker(
        PYTHON,
        "backends.slow_reader_backend_fixture",
        init={},
        array_parent=array_parent,
        request_timeout=REQUEST_TIMEOUT_S,
        graces=GRACES,
        clock=clock,
    )
    client.run([{"id": "a", "inputs": {}}], {"mode": "stop_reading"})
    pid = client.hello["pid"]
    until(lambda: state(pid).startswith("T"), f"worker {pid} stopped", poll_s=0.01, hang_s=clock.hang_s)
    call = Called(lambda: client.run([{"id": "a", "inputs": {}}], {"blob": "x" * 8 * 2**20}), hang_s=clock.hang_s)
    _timed_out(clock, call)
    assert client.group.members() == []
    client.close()


GUARD_S = 0.2
"""The hang guard of the test that the guard fires: short, since that test waits it out in real time."""


@pytest.mark.logic
def test_a_wait_nobody_ends_fails_within_the_hang_guard(lease_clock: Callable[..., ManualClock]) -> None:
    """A wait on a clock nobody advances is a failure after the hang guard's real seconds, in the waiting thread."""
    clock = lease_clock(spends="park", hang_s=GUARD_S)
    parked = Called(lambda: clock.wait(threading.Event(), UNREACHED_S), hang_s=GUARD_S * 10)
    with pytest.raises(AssertionError, match="nobody advanced"):
        parked.result()
    clock.tripped.clear()


@pytest.mark.logic
def test_a_trip_swallowed_by_the_code_under_test_is_recorded(lease_clock: Callable[..., ManualClock]) -> None:
    """A guard trip that product code catches stays on `tripped`, which the fixture fails the test on."""
    clock = lease_clock(spends="park", hang_s=GUARD_S)

    def swallowing() -> None:
        with contextlib.suppress(Exception):
            clock.wait(threading.Event(), UNREACHED_S)

    Called(swallowing, hang_s=GUARD_S * 10).result()
    assert len(clock.tripped) == 1
    clock.tripped.clear()


@pytest.mark.logic
def test_a_sleep_on_a_clock_that_never_advances_yields_until_the_guard(lease_clock: Callable[..., ManualClock]) -> None:
    """`sleep` on a `spends=False` clock waits for the guard without spinning a core."""
    clock = lease_clock(spends=False, hang_s=GUARD_S)
    cpu, wall = time.process_time(), time.monotonic()
    with pytest.raises(AssertionError, match="never advances"):
        while True:
            clock.sleep(1.0)
    assert time.process_time() - cpu < (time.monotonic() - wall) / 2
    clock.tripped.clear()


@pytest.mark.logic
@pytest.mark.parametrize("hello_s", [3.0, 9.0])
def test_a_worker_that_never_says_hello_is_given_hello_s(
    array_parent: Path, backends_importable: None, hang_s: float, hello_s: float
) -> None:
    """The first wait of a client for its worker is `worker.hello_s`, on the client's clock."""
    waits: list[float] = []

    class Clock(ManualClock):
        def wait(self, event: threading.Event, timeout: float) -> bool:
            waits.append(timeout)
            return super().wait(event, timeout)

    clock = Clock(poll_s=0.01, hang_s=hang_s, waits="spend")
    settings = ExecutionProfile.packaged().worker.model_copy(update={"hello_s": hello_s})
    with pytest.raises(worker_client.ProtocolMismatch, match=r"\(wire, runtime\) = None"):
        open_worker(
            PYTHON, "backends.silent_import_fixture", init={}, array_parent=array_parent, settings=settings, clock=clock
        )
    assert waits[0] == hello_s
