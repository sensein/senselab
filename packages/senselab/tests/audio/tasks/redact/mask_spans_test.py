"""`audio.mask_spans`: the stretches of a recording that are given, silenced or bleeped."""

from typing import Any

import numpy
import pytest
import redact_fixture as fx
from pydantic import ValidationError
from senselab.audio.tasks.redact import mask_spans
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases

LOCK_RECORDS = packaged_lock_records("senselab")
MS = fx.MS


def _spans(*rows: tuple[int, int, str]) -> Intervals:
    return Intervals(
        start_ns=numpy.array([a * MS for a, _, _ in rows], dtype=numpy.int64),
        end_ns=numpy.array([b * MS for _, b, _ in rows], dtype=numpy.int64),
        label=numpy.array([label for _, _, label in rows], dtype=str),
        clock_id=fx.CLOCK,
        time_step_ns=1,
    )


def _masked(*spans: Intervals, channels: int = 1, **params: Any) -> tuple[numpy.ndarray, numpy.ndarray, list[Any]]:  # noqa: ANN401
    """Return the samples before and after, and the masked rows in ms."""
    audio = fx.audio(channels=channels)
    item = {"id": "a", "inputs": {"audio": audio, "spans": list(spans)}}
    [result] = mask_spans.handle(None, [item], {"pad_s": 0.0, "fill": "silence", **params})
    if "error" in result:
        raise result["error"]
    sound, masked = (from_wire_form(result["outputs"][port]) for port in ("audio", "masked"))
    assert isinstance(sound, Audio) and isinstance(masked, Intervals)
    rows = zip(masked.start_ns, masked.end_ns, masked.label, strict=True)
    return fx.samples(audio), fx.samples(sound), [(a / MS, b / MS, str(x)) for a, b, x in rows]


@pytest.mark.logic
def test_the_given_stretches_are_silent_and_nothing_else_changes() -> None:
    """Two lists that meet are one mask with both labels; every channel is masked."""
    before, after, rows = _masked(_spans((100, 300, "NAME")), _spans((200, 400, "GAP"), (900, 950, "GAP")), channels=2)
    assert rows == [(100, 400, "NAME+GAP"), (900, 950, "GAP")]
    kept = numpy.ones(before.shape[1], bool)
    kept[100:400] = kept[900:950] = False
    assert (after[:, ~kept] == 0).all() and numpy.array_equal(after[:, kept], before[:, kept])


@pytest.mark.logic
def test_a_mask_grows_by_the_pad_and_stops_at_the_edges() -> None:
    """0.05 s on both sides, and not before the start."""
    assert _masked(_spans((20, 100, "x")), pad_s=0.05)[2] == [(0, 150, "x")]


@pytest.mark.logic
def test_an_empty_stretch_masks_nothing() -> None:
    """A row without a duration, and no row at all, leave the sound as it is."""
    for spans in (_spans(), _spans((100, 100, "x"))):
        before, after, rows = _masked(spans, pad_s=0.1)
        assert rows == [] and numpy.array_equal(before, after)


@pytest.mark.logic
def test_a_bleep_is_no_louder_than_what_it_replaces() -> None:
    """The tone stands only where the mask is."""
    before, after, _ = _masked(_spans((100, 300, "x")), fill="bleep", bleep_hz=100.0)
    assert 0 < numpy.abs(after[:, 100:300]).max() <= numpy.abs(before[:, 100:300]).max()
    assert numpy.array_equal(after[:, 300:], before[:, 300:])
    with pytest.raises(ValidationError, match="bleep_hz"):
        mask_spans.MaskSpansParams(pad_s=0.0, fill="bleep")


@pytest.mark.logic
def test_a_stretch_past_the_end_is_masked_to_the_end_and_one_after_it_masks_nothing() -> None:
    """Nothing of a recording is after its end."""
    assert _masked(_spans((1900, 2100, "x")))[2] == [(1900, 2000, "x")]
    assert _masked(_spans((2100, 2200, "x")))[2] == []


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.mask_spans::", "audio.mask_spans/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
