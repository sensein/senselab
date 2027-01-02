"""The worker side of the backends of `text.pii_spans` that scan a text with fixed categories, not from a prompt."""

from collections.abc import Collection, Sequence
from typing import Any, Protocol

from senselab_worker.faults import ContentFault, FaultClass, InfrastructureFault, ResourceFault, classify

from senselab.text.tasks.pii_spans.coverage import not_looked_for
from senselab.text.tasks.pii_spans.engine import digit_runs, each_text, joined, located


class Scanner(Protocol):
    """A loaded finder of private details."""

    def scan(self, text: str, categories: Sequence[str]) -> list[tuple[int, int, str, float]]:
        """Return `(start, end, category, score)` of the spans of `text` in `categories`, ordered by start."""
        ...


class StubScanner:
    """The fake stack's model: every digit run of the text as one `ID` span."""

    def scan(self, text: str, categories: Sequence[str]) -> list[tuple[int, int, str, float]]:
        """Return the digit runs of `text`, when `ID` is among `categories`."""
        return located([(run, "ID", 0.5) for run in digit_runs(text)], text, categories) if "ID" in categories else []


def scanned(
    items: list[dict[str, Any]],
    params: dict[str, Any],
    model: Scanner,
    covered: Collection[str],
    backend: str,
) -> list[dict[str, Any]]:
    """Return one result per item with the spans `model` finds, as `engine.each_text` states it.

    `params` holds the task's `profile` and the (empty) `backend_params`. A text with no word gives no spans, and the
    model is not asked. An item's note names the categories of the profile that are not in `covered`. An error of the
    model is the item's fault by its type alone.

    Raises:
        ValueError: on a backend param, a category outside the packaged profile's, or a profile with no category in
            `covered`.
    """
    names = [c["name"] for c in params["profile"]["categories"]]
    unsought = not_looked_for(names, covered, backend)

    def spans_of(text: str, counts: dict[str, int]) -> list[tuple[int, int, str, float]]:
        counts.update(unsought)
        try:
            found = model.scan(text, names)
        except ContentFault:
            raise
        except (ValueError, TypeError, KeyError) as exc:  # its message may quote the text or the answer
            raise ContentFault(f"the model's code failed on the text ({type(exc).__name__})") from None
        except Exception as exc:  # noqa: BLE001 - every other message may quote them too
            short = classify(exc) is FaultClass.RESOURCE
            fault, said = (ResourceFault, "ran out of memory or time") if short else (InfrastructureFault, "failed")
            raise fault(f"the model's code {said} on a text ({type(exc).__name__})") from None
        return joined(found, names, counts)

    return each_text(items, params, spans_of, backend)
