"""`time_limit`: ends a function that runs in this process after some seconds."""

import contextlib
import signal
import threading
import time
from collections.abc import Iterator
from types import FrameType

from senselab_worker.faults import FaultClass

from senselab.evaluation.conditions import SETTINGS


class TimeLimitReached(BaseException):
    """The time limit of a call was reached. It is not an `Exception`, so a function that catches those still ends."""

    carried_class = (FaultClass.RESOURCE, False)


def can_limit() -> bool:
    """Whether `time_limit` works here: it needs the main thread and a system with interval timers, not Windows."""
    return hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()


@contextlib.contextmanager
def time_limit(seconds: float | None, again_s: float = SETTINGS["again_s"]) -> Iterator[None]:
    """Raise `TimeLimitReached` in the block after `seconds`; do nothing with None, or where `can_limit` is false.

    It is raised between two steps of Python code, so one long call into compiled code ends first, and again every
    `again_s` while the block goes on. A block that caught it and ended by itself, or with another
    error, still raises it at its end. A timer somebody else set that would ring sooner is left in charge.
    """
    if seconds is None or not can_limit() or 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= seconds:
        yield
        return
    rung, over = False, False

    def ring(signum: int, frame: FrameType | None) -> None:  # noqa: ARG001 - a signal handler
        nonlocal rung
        rung = True
        if not over:
            raise TimeLimitReached(f"stopped after the time limit of {seconds:g} s")

    began = time.monotonic()
    handler = signal.signal(signal.SIGALRM, ring)
    waiting, again = signal.setitimer(signal.ITIMER_REAL, seconds, again_s)
    try:
        yield
    except TimeLimitReached:
        raise
    except Exception as error:
        if rung:
            raise TimeLimitReached(f"stopped after the time limit of {seconds:g} s") from error
        raise
    else:
        if rung:
            raise TimeLimitReached(f"it went on after the time limit of {seconds:g} s")
    finally:
        over = True
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
        if waiting:
            soonest = time.get_clock_info("monotonic").resolution  # 0 would stop it
            signal.setitimer(signal.ITIMER_REAL, max(waiting - (time.monotonic() - began), soonest), again)
