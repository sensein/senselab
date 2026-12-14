"""A worker that returns its series input, for checking the `like_keeps_class` contract case can fail.

`load_stub["accelerometry"]` is how accelerometry is handled: `keep` returns it as it is, `bare` returns a bare regular
group, `fault` raises a `ContentFault` and `unsupported` raises `UnsupportedInput`. Audio is always kept.
"""

from typing import Any

from senselab_worker.faults import ContentFault, UnsupportedInput

from senselab_core.kernel.signals import Accelerometry
from senselab_core.kernel.wire import from_wire_form, wire_form

MODES = ("keep", "bare", "fault", "unsupported")


def load(init: dict[str, Any]) -> str:
    """Return how accelerometry is handled, from `init["accelerometry"]`.

    Raises:
        ValueError: if it is not one of `MODES`.
    """
    mode = str(init.get("accelerometry", "keep"))
    if mode not in MODES:
        raise ValueError(f"accelerometry is one of {MODES}, got {mode!r}")
    return mode


def handle(state: str, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return each item's series as it is, or as `state` says for accelerometry."""
    results: list[dict[str, Any]] = []
    for item in items:
        value = from_wire_form(item["inputs"]["series"])
        try:
            if isinstance(value, Accelerometry) and state != "keep":
                if state == "bare":
                    value = value.group
                else:
                    raise (UnsupportedInput if state == "unsupported" else ContentFault)("accelerometry")
            results.append({"outputs": {"series": wire_form(value)}})
        except ContentFault as exc:
            results.append({"error": exc})
    return results
