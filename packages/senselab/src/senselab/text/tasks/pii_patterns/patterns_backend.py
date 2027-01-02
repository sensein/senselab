"""Backend `patterns` of `text.pii_patterns`: regular expressions, on the host."""

from senselab.signal.tasks import series
from senselab.text.tasks.pii_patterns.patterns import WORKER_MODULE


@series.host_backend("text.pii_patterns", WORKER_MODULE, name="patterns", requirements=("numpy",))
class Patterns:
    """The patterns of 1.x's `rules.py`: contact details, identifying numbers, numeric dates and ages over 89."""
