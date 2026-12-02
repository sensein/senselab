"""`ManualClock`'s hang guard bounds each wait, not the real time since the clock was built."""

import threading
from collections.abc import Callable

import pytest
from lease_clock_fixture import ManualClock


def _never_advancing(lease_clock: Callable[..., ManualClock]) -> tuple[ManualClock, list[float]]:
    real = [0.0]
    return lease_clock(spends=False, real=lambda: real[0]), real


@pytest.mark.logic
def test_a_sleep_wait_after_a_long_start_is_bounded_from_its_first_sleep(
    lease_clock: Callable[..., ManualClock],
) -> None:
    """Real time spent before a wait does not count; the wait itself fails once it outlives the hang bound."""
    clock, real = _never_advancing(lease_clock)
    real[0] += 2 * clock.hang_s
    clock.sleep(0.0)
    real[0] += clock.hang_s / 2
    clock.sleep(0.0)
    assert clock.tripped == []
    real[0] += clock.hang_s
    with pytest.raises(AssertionError, match="never advances"):
        clock.sleep(0.0)
    clock.tripped.clear()


@pytest.mark.logic
@pytest.mark.parametrize("between", ["advance", "park"])
def test_an_advance_or_a_park_ends_a_sleep_wait(lease_clock: Callable[..., ManualClock], between: str) -> None:
    """A sleep after the clock advanced, or after the thread parked, starts a new wait with a fresh bound."""
    clock, real = _never_advancing(lease_clock)
    clock.sleep(0.0)
    real[0] += clock.hang_s / 2
    if between == "advance":
        clock.advance(clock.step_s)
    else:
        done = threading.Event()
        done.set()
        assert clock.wait(done, 0.0)
    clock.sleep(0.0)
    real[0] += clock.hang_s * 3 / 4
    clock.sleep(0.0)
    assert clock.tripped == []
