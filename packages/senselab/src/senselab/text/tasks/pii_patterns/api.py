"""The task `text.pii_patterns`: private details of a text found by their form."""

from senselab_core.kernel.declare import task
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import Text


@task(
    name="text.pii_patterns",
    version="1",
    kind="transform",
    other_counts={
        "two_categories": "spans joined to an overlapping span of another category, which names both",
        "PERSON_not_looked_for": "always 1: no name is found",
        "LOCATION_not_looked_for": "always 1: no place is found",
        "ORGANIZATION_not_looked_for": "always 1: no organization is found",
        "CONDITION_not_looked_for": "always 1: no health condition is found",
        "OTHER_not_looked_for": "always 1: no other identifying detail is found",
    },
)
class PiiPatterns:
    """Find private details by their form, with no model; names, places and much else are not found.

    Not found: names, places, organizations, health conditions and other identifying details, dates in words, years,
    ZIP codes, card numbers and bare ten-digit numbers. So this is never enough alone to make a text safe to share.

    Found: e-mail addresses, web and IPv4 addresses, telephone numbers of ten digits with separators, US social
    security numbers written with hyphens, numeric dates, ages over 89, and a number after a label such as `MRN`.
    `spans` are `TextSpans` in the categories `CONTACT`, `DATE_TIME` and `ID` of `text.pii_spans`, each with a score.
    """

    inputs = {"text": Text}
    outputs = {"spans": TextSpans}
