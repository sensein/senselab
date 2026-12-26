"""The worker's output tail on an item's infrastructure fault: cut from its end, read once, read caught up."""

from types import SimpleNamespace

import pytest
from senselab_core.runtime.worker_client import RequestTail, WorkerClient, with_tail
from senselab_worker.codec import Deadline
from senselab_worker.faults import MAX_TEXT_CHARS

pytestmark = pytest.mark.logic
POLL_S = 0.5


def test_a_long_tail_is_cut_to_the_wire_bound_and_keeps_its_last_line() -> None:
    """A hundred long lines of output stay within `MAX_TEXT_CHARS`: the error first, the root cause last."""
    tail = "\n".join([*(f"{i}: " + "x" * 10_000 for i in range(99)), "the root cause"])
    message = with_tail("the engine did not start", tail)
    assert len(message) <= MAX_TEXT_CHARS
    assert message.startswith("the engine did not start") and message.endswith("the root cause")


def test_the_items_of_one_request_share_one_read_of_the_tail() -> None:
    """Every infrastructure item of a request is given the tail read for the first of them."""
    reads: list[int] = []

    def read() -> str:
        reads.append(1)
        return f"tail {len(reads)}"

    tail = RequestTail(read)
    assert [tail() for _ in range(3)] == ["tail 1"] * 3 and len(reads) == 1


class _Ended:
    def __init__(self) -> None:
        self.waits: list[float] = []

    def wait(self, timeout: float) -> bool:
        self.waits.append(timeout)
        return False


class _Pump:
    """A pump that answers `caught_up` from `answers`, counting the checks."""

    def __init__(self, *answers: bool) -> None:
        self.answers, self.checks, self.ended = list(answers), 0, _Ended()

    def caught_up(self) -> bool:
        self.checks += 1
        return self.answers.pop(0)


class _Client:
    """What `_caught_up_tail` reads of a client: its pumps, its settings, and its tail, noting the check it follows."""

    def __init__(self, pump: _Pump) -> None:
        self._pumps = [None, pump]
        self._settings = SimpleNamespace(exit_poll_s=POLL_S)
        self.read_after: int | None = None

    def _output_tail(self) -> str:
        self.read_after = self._pumps[1].checks if self._pumps[1] is not None else None
        return "tail"


def test_the_tail_is_read_once_the_pump_has_caught_up() -> None:
    """The tail waits on the pump until it is caught up: two waits, then the read after the third check."""
    pump = _Pump(False, False, True)
    client = _Client(pump)
    assert WorkerClient._caught_up_tail(client, Deadline(None)) == "tail"  # type: ignore[arg-type]  # noqa: SLF001
    assert client.read_after == 3 and pump.ended.waits == [POLL_S, POLL_S]


def test_a_passed_deadline_reads_the_tail_after_one_check_and_no_wait() -> None:
    """With the request's deadline passed, the tail is read after one check, without waiting."""
    pump = _Pump(False)
    client = _Client(pump)
    assert WorkerClient._caught_up_tail(client, Deadline(0.0, now=lambda: 0.0)) == "tail"  # type: ignore[arg-type]  # noqa: SLF001
    assert client.read_after == 1 and pump.ended.waits == []
