"""`time_limit`: ends a function that runs in this process after some seconds."""

import contextlib
import signal
import threading
import time
from collections.abc import Iterator
from types import FrameType

from senselab_worker.faults import FaultClass


class TimeLimitReached(BaseException):
    """The time limit of a call was reached. It is not an `Exception`, so a function that catches those still ends."""

    carried_class = (FaultClass.RESOURCE, False)


def can_limit() -> bool:
    """Whether `time_limit` works here: it needs the main thread and a system with interval timers, not Windows."""
    return hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()


@contextlib.contextmanager
def time_limit(seconds: float | None) -> Iterator[None]:
    """Raise `TimeLimitReached` in the block after `seconds`; do nothing with None, or where `can_limit` is false.

    It is raised between two steps of Python code, so one long call into compiled code ends first. A timer somebody
    else set that would ring sooner is left in charge.
    """
    if seconds is None or not can_limit() or 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= seconds:
        yield
        return

    def ring(signum: int, frame: FrameType | None) -> None:  # noqa: ARG001 - a signal handler
        raise TimeLimitReached(f"stopped after the time limit of {seconds:g} s")

    handler = signal.signal(signal.SIGALRM, ring)
    waiting, again = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        left, _ = signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
        if waiting:
            soonest = time.get_clock_info("monotonic").resolution  # 0 would stop it
            signal.setitimer(signal.ITIMER_REAL, max(waiting - (seconds - left), soonest), again)
