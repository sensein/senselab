"""Two inputs of one run with the same content and different starts or clock names are refused when it is planned."""

from pathlib import Path

import numpy
import pytest
import soundfile
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.call import InputMismatch
from senselab_core.runtime.planner import Plan

import senselab as sl

pytestmark = pytest.mark.logic

RATE = 16_000
MORNING, NOON = 1_000 * 10**9, 5_000 * 10**9


def _tone(hz: float = 0.0) -> Audio:
    return Audio.from_array(numpy.sin(numpy.arange(RATE) * 2 * numpy.pi * hz / RATE).astype("float32"), RATE)


def _on(audio: Audio, start_ns: int | None = None, clock: str | None = None) -> Audio:
    return audio.model_copy(update={"anchor": TimeAnchor(clock_id=clock or audio.identity, absolute_start_ns=start_ns)})


def _plan(records: dict[str, dict[str, object]]) -> Plan:
    """Plan one step per input of `records`, which all have the same inputs."""
    pipeline = sl.Pipeline("two")
    steps = {}
    for port in next(iter(records.values())):
        read = pipeline.map(pipeline.input(port, "list[Audio]"))
        steps[port] = pipeline.add(sl.signal.Resample(target_rate=8_000), id=f"read_{port}", series=read).out.series
    pipeline.output(**steps)
    return sl.plan(pipeline, sl.Dataset.from_records([{"id": r, "inputs": given} for r, given in records.items()]))


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize(
    "pair",
    [
        (_on(_tone(), MORNING), _on(_tone(), NOON)),
        (_on(_tone(), MORNING), _tone()),
        (_on(_tone(), clock="left"), _on(_tone(), clock="right")),
    ],
    ids=["two starts", "one start", "two clock names"],
)
def test_two_recordings_of_one_content_on_two_clocks_are_refused(pair: tuple[Audio, Audio], *, swapped: bool) -> None:
    """In either order; the message names both and what to do."""
    first, second = reversed(pair) if swapped else pair
    with pytest.raises(InputMismatch, match=r"record 'a' .* record 'b' .* run them separately, or leave the starts"):
        _plan({"a": {"audio": first}, "b": {"audio": second}})


def test_two_inputs_of_one_record_on_two_clocks_are_refused() -> None:
    """The message names the inputs."""
    with pytest.raises(InputMismatch, match="input 'left' of record 'a' and input 'right' of record 'a'"):
        _plan({"a": {"left": _on(_tone(), MORNING), "right": _on(_tone(), NOON)}})


def test_what_shares_its_clock_or_differs_in_content_is_planned(tmp_path: Path) -> None:
    """The same start and name twice, other samples on another start, and two files of the same bytes."""
    files = [tmp_path / "a.wav", tmp_path / "b.wav"]
    for path in files:
        soundfile.write(path, numpy.zeros(RATE), RATE)
    for first, second in (
        (_on(_tone(), MORNING, "room"), _on(_tone(), MORNING, "room")),
        (_on(_tone(), MORNING), _on(_tone(440.0), NOON)),
        files,
    ):
        assert len(_plan({"a": {"audio": first}, "b": {"audio": second}}).manifest.rows) == 2
