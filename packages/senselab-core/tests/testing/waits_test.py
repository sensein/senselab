"""`until` polls a predicate on its clock and fails, naming the wait, only past its hang cap."""

import pytest
from senselab_core.runtime.clock import SystemClock
from senselab_core.testing.waits import HANG_S, until

pytestmark = pytest.mark.logic


class _Fake(SystemClock):
    """A clock that only moves when slept on, recording each sleep."""

    def __init__(self) -> None:
        self.t = 0.0
        self.slept: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.t += seconds


def test_until_returns_once_the_predicate_holds_sleeping_its_poll_between_looks() -> None:
    """Two failed looks, then a held one: two sleeps of `poll_s`, then a return."""
    clock, looks = _Fake(), iter([False, False, True])
    until(lambda: next(looks), "never", poll_s=0.5, clock=clock)
    assert clock.slept == [0.5, 0.5]


def test_until_fails_naming_the_wait_once_its_hang_cap_has_passed() -> None:
    """A predicate that never holds fails with the wait's description once the default cap has passed."""
    clock = _Fake()
    with pytest.raises(AssertionError, match="the claim never appeared"):
        until(lambda: False, "the claim never appeared", poll_s=1.0, clock=clock)
    assert clock.t >= HANG_S


def test_the_default_hang_cap_is_a_generous_one() -> None:
    """The default cap is at least 30 s, a cap against a hang and never a speed bound."""
    assert HANG_S >= 30
