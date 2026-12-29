"""`signal.pad`: zeros added at one end to reach a length, said in `added`, with every sample at its right time."""

from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.signal.tasks import pad as pd
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Accelerometry, Audio, RegularGroup
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Run
from senselab_core.testing.synth import accelerometry

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 1000.0
MS = 1_000_000
"""One sample at `RATE`, in ns."""


def _audio(*channels: list[float], absolute_start_ns: int | None = None) -> Audio:
    made = Audio.from_array(numpy.array(channels, dtype=numpy.float32), RATE)
    anchor = TimeAnchor(clock_id="session", absolute_start_ns=absolute_start_ns)
    return made.model_copy(update={"anchor": anchor})


def _pad(run: Run, series: Any, length_s: float, side: str = "right") -> tuple[Any, list[tuple[int, int]]]:  # noqa: ANN401
    out = run(pd, {"length_s": length_s, "side": side}, series=series)
    added = out["added"]
    if not isinstance(series, RegularGroup):
        assert added.clock_id == out["padded"].anchor.clock_id
    return out["padded"], list(zip(added.start_ns.tolist(), added.end_ns.tolist(), strict=True))


@pytest.mark.logic
def test_zeros_after_the_samples_leave_their_times(run: Run) -> None:
    """Three samples made to last 5 ms: two zeros from 3 ms, on the recording's own clock."""
    series = _audio([1, 2, 3], [4, 5, 6], absolute_start_ns=7 * MS)
    out, added = _pad(run, series, 0.005)
    numpy.testing.assert_array_equal(out.read(), [[1, 2, 3, 0, 0], [4, 5, 6, 0, 0]])
    assert added == [(3 * MS, 5 * MS)]
    assert out.anchor == series.anchor and out.channels == series.channels and out.read().dtype == numpy.float32


@pytest.mark.logic
def test_zeros_before_the_samples_give_a_clock_of_its_own(run: Run) -> None:
    """The samples move by 2 ms, so the result is not on the recording's clock and starts 2 ms before it."""
    series = _audio([1, 2, 3], absolute_start_ns=7 * MS)
    out, added = _pad(run, series, 0.005, side="left")
    numpy.testing.assert_array_equal(out.read(), [[0, 0, 1, 2, 3]])
    assert added == [(0, 2 * MS)]
    assert out.anchor == TimeAnchor(clock_id=out.identity, absolute_start_ns=5 * MS)


@pytest.mark.logic
@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("length_s", [0.003, 0.001])
def test_a_series_long_enough_is_unchanged(run: Run, side: str, length_s: float) -> None:
    """Nothing is added or cut, and the clock is the recording's on either side."""
    series = _audio([1, 2, 3])
    out, added = _pad(run, series, length_s, side)
    assert (out.identity, out.anchor, added) == (series.identity, series.anchor, [])


@pytest.mark.logic
def test_a_series_without_samples_becomes_zeros(run: Run) -> None:
    """All of the result is added."""
    empty = RegularGroup(channels=_audio([1]).channels, sampling_rate=RATE, data=numpy.zeros((1, 0), numpy.float32))
    out, added = _pad(run, empty, 0.003)
    assert type(out) is RegularGroup and out.read().tolist() == [[0, 0, 0]] and added == [(0, 3 * MS)]


@pytest.mark.logic
def test_the_class_is_kept(run: Run) -> None:
    """Accelerometry stays accelerometry."""
    assert isinstance(_pad(run, accelerometry(0.1, 50.0), 0.5)[0], Accelerometry)


@pytest.mark.logic
@pytest.mark.parametrize("wrong", [{"length_s": 0}, {"length_s": float("inf")}, {"length_s": 1, "side": "both"}, {}])
def test_a_wrong_setting_is_refused_by_name(wrong: dict[str, Any]) -> None:
    """The length is given, positive and finite, and the side is one of two."""
    with pytest.raises(ValidationError, match="side" if "side" in wrong else "length_s"):
        pd.PadParams.model_validate(wrong)


@pytest.mark.logic
@settings(max_examples=60)
@given(frames=st.integers(0, 60), wanted=st.integers(1, 90), rate=st.sampled_from([44_100.0, 48_000.0, 3.0]))
def test_a_length_of_whole_samples_gives_as_many(frames: int, wanted: int, rate: float) -> None:
    """`n / rate` seconds are `n` samples at any rate, though a sample does not last whole nanoseconds."""
    group = RegularGroup(channels=_audio([1]).channels, sampling_rate=rate, data=numpy.ones((1, frames), numpy.float32))
    out, _ = pd.pad_series(group, wanted / rate, "left")
    assert out.frames == max(frames, wanted) and out.read().sum() == frames


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.pad::", "signal.pad/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
