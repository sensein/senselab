"""What a refusal of an audio says."""

import numpy
import pytest
from senselab.item_faults import in_seconds, mono_check
from senselab_worker.faults import ContentFault

pytestmark = pytest.mark.logic


@pytest.mark.parametrize(
    ("duration_ns", "said"), [(60 * 10**9, "60 s"), (25 * 10**6, "0.025 s"), (1_049_354_687_500, "1049.35 s")]
)
def test_a_duration_is_said_in_seconds(duration_ns: int, said: str) -> None:
    """Whole ones without decimals."""
    assert in_seconds(duration_ns) == said


def test_an_audio_that_is_too_short_is_told_both_lengths_in_seconds() -> None:
    """What is needed, and what it has."""
    with pytest.raises(ContentFault, match=r"model needs at least 0\.025 s of audio, got 0\.02 s"):
        mono_check(numpy.zeros((1, 320)), 16000.0, "clock", 16000, "model", 25 * 10**6)
