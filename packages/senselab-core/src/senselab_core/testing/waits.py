"""A test's wait on an observable condition, capped only against a hang."""

from collections.abc import Callable
from typing import Final

from senselab_core.runtime.clock import Clock, SystemClock

HANG_S: Final = 30.0  # invariant: a hang cap, far past any condition a test waits on; never a speed bound


def until(
    predicate: Callable[[], bool],
    what: str,
    *,
    poll_s: float,
    hang_s: float = HANG_S,
    clock: Clock = SystemClock(),  # noqa: B008 - stateless
) -> None:
    """Return once `predicate()` holds, looking every `poll_s` on `clock`; fail with `what` after `hang_s`."""
    deadline = clock.now() + hang_s
    while not predicate():
        if clock.now() >= deadline:
            raise AssertionError(f"{what} (within {hang_s} s)")
        clock.sleep(poll_s)
