"""Backend `rules` of `text.pii_spans`: the general forms only, on the host, with no model."""

from senselab.signal.tasks import series
from senselab.text.tasks.pii_spans.rules import WORKER_MODULE


@series.host_backend("text.pii_spans", WORKER_MODULE, name="rules", requirements=("numpy",))
class Rules:
    """The patterns of 1.x's `rules.py`: contact details, identifying numbers, numeric dates and ages over 89."""
