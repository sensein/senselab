"""Retry of a call on a transient fault (`faults.is_transient`), under an explicit `RetryPolicy`."""

import logging
from collections.abc import Callable
from typing import Annotated, TypeVar

from pydantic import Field
from senselab_worker.faults import without_queries

from senselab_core.kernel.formats import FormatTag, Formatted
from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.faults import is_transient

logger = logging.getLogger("senselab")

RETRY_POLICY_FORMAT = "retry-policy@1.0"

_T = TypeVar("_T")


class RetryPolicy(Formatted):
    """How often a call that raised a transient fault is tried, and how long to wait first.

    Attributes:
        attempts: Tries in all, the first included.
        first_backoff_s: Seconds before the second try; each further wait doubles.
    """

    format: FormatTag = RETRY_POLICY_FORMAT
    attempts: Annotated[int, Field(strict=True, ge=1)]
    first_backoff_s: Annotated[float, Field(ge=0)]


def retry_on_transient_error(
    fn: Callable[[], _T],
    policy: RetryPolicy,
    *,
    clock: Clock = SystemClock(),  # noqa: B008 - stateless
) -> _T:
    """Return `fn()`, trying again after a transient fault while `policy` allows.

    The waits, slept on `clock`, are `policy.first_backoff_s`, then doubling. A permanent fault, or a transient one on
    the last attempt, is raised as is.
    """
    for attempt in range(policy.attempts):
        try:
            return fn()
        except Exception as exc:
            if attempt == policy.attempts - 1 or not is_transient(exc):
                raise
            wait = policy.first_backoff_s * 2**attempt
            logger.warning(
                "Transient error on attempt %d/%d: %s. Retrying in %ss...",
                attempt + 1,
                policy.attempts,
                without_queries(str(exc)),
                wait,
            )
            clock.sleep(wait)
    raise AssertionError("unreachable: RetryPolicy.attempts is at least 1")
