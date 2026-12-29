"""`signal.stack`: recordings made together as the channels of one, each channel named by its place in the list."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.call import task_spec
from senselab.signal.tasks import stack as sk
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio, ChannelInfo, RegularGroup, RegularRecording
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.execution.ancestry import EntryNode, SourceNode
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_core.testing.synth import accelerometry
from senselab_worker.faults import ContentFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 1000.0
MS = 1_000_000
"""One sample at `RATE`, in ns."""


def _audio(*channels: list[float], start_ns: int | None = None, rate: float = RATE) -> Audio:
    made = Audio.from_array(numpy.array(channels, dtype=numpy.float32), rate)
    anchor = TimeAnchor(clock_id=made.anchor.clock_id, absolute_start_ns=start_ns)
    return made.model_copy(update={"anchor": anchor})


@pytest.mark.logic
def test_every_channel_is_named_by_its_series_and_its_name(run: Run) -> None:
    """A stereo and a mono recording give three channels in list order, on the clock of the first."""
    given = [_audio([1, 2], [3, 4], start_ns=7 * MS), _audio([5, 6])]
    out = run(sk, {}, series=given)["stacked"]
    assert [c.name for c in out.channels] == ["0:ch0", "0:ch1", "1:ch0"]
    numpy.testing.assert_array_equal(out.read(), [[1, 2], [3, 4], [5, 6]])
    assert isinstance(out, Audio) and out.anchor == given[0].anchor


@pytest.mark.logic
def test_channels_of_other_types_keep_their_type_and_units(run: Run) -> None:
    """A heart signal and a breathing signal of one device are one recording."""

    def held(kind: str, units: str) -> RegularRecording:
        channel = ChannelInfo(name="lead", type=kind, units=units)
        return RegularRecording.from_group(RegularGroup(channels=(channel,), sampling_rate=RATE, data=[[1.0, 2.0]]))

    out = run(sk, {}, series=[held("ecg", "mV"), held("respiration", "L")])["stacked"]
    assert [(c.name, c.type, c.units) for c in out.channels] == [
        ("0:lead", "ecg", "mV"),
        ("1:lead", "respiration", "L"),
    ]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("series", "said"),
    [
        ([], ["no series"]),
        ([_audio([1]), _audio([1], rate=2000.0)], ["series 1 is at 2000.0 Hz", "signal.resample"]),
        ([_audio([1]), _audio([1]), _audio([1, 2])], ["series 2 has 2 samples", "signal.crop", "signal.pad"]),
        ([accelerometry(0.1, 50.0)] * 2, ["accelerometry"]),
    ],
    ids=["none", "rate", "length", "class"],
)
def test_series_that_do_not_line_up_are_refused(refused: Refused, series: list[Any], said: list[str]) -> None:
    """The refusal names the position in the list and the tool that makes the series equal."""
    error = refused(sk, {}, series=series)
    assert isinstance(error, ContentFault) and all(words in str(error) for words in said), error


@pytest.mark.contract
def test_the_lineage_names_every_recording_in_the_order_given(tmp_path: Path) -> None:
    """The stack was made from both, by position."""
    given = [_audio([0.1] * 100), _audio([0.2] * 100)]
    with sl.use(store=tmp_path / "store"):
        top, *sources = sl.signal.stack(given).lineage().nodes
    assert isinstance(top, EntryNode) and [(e.port, e.position) for e in top.inputs] == [("series", 0), ("series", 1)]
    assert [s.identity for s in sources if isinstance(s, SourceNode)] == [input_identity(one) for one in given]


@pytest.mark.logic
def test_an_absent_recording_cannot_be_dropped_before_it() -> None:
    """The names of the channels are positions, which a dropped recording would shift."""
    assert "by position" in (task_spec("signal.stack").drop_refusal("series") or "")


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.stack::", "signal.stack/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
