"""`signal.concatenate`: series joined in list order, and the stretch of the join that came from each of them."""

from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.signal.tasks import concatenate as cc
from senselab.signal.tasks import crop as cr
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Accelerometry, Audio, ChannelInfo, RegularGroup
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


def _group(samples: list[list[float]], rate: float = RATE, name: str = "ch0") -> RegularGroup:
    channels = tuple(ChannelInfo(name=f"{name}{i}", type="audio", units="FS") for i in range(len(samples)))
    return RegularGroup(channels=channels, sampling_rate=rate, data=numpy.array(samples, dtype=numpy.float32))


def _audio(samples: list[list[float]], absolute_start_ns: int | None = None) -> Audio:
    made = Audio.from_array(numpy.array(samples, dtype=numpy.float32), RATE)
    anchor = TimeAnchor(clock_id=made.anchor.clock_id, absolute_start_ns=absolute_start_ns)
    return made.model_copy(update={"anchor": anchor})


@pytest.mark.logic
def test_each_series_follows_the_last_and_its_extent_says_where(run: Run) -> None:
    """Of recordings of 2, 3 and 1 samples, the third is at 5 ms, on a clock that is no recording's."""
    given = [_audio([[1, 2], [10, 20]], 5 * MS), _audio([[3, 4, 5], [30, 40, 50]], 900 * MS), _audio([[6], [60]])]
    out = run(cc, {}, series=given)
    joined, extents = out["joined"], out["extents"]
    numpy.testing.assert_array_equal(joined.read(), [[1, 2, 3, 4, 5, 6], [10, 20, 30, 40, 50, 60]])
    assert extents.start_ns.tolist() == [0, 2 * MS, 5 * MS] and extents.end_ns.tolist() == [2 * MS, 5 * MS, 6 * MS]
    assert extents.label.tolist() == [0, 1, 2]
    assert joined.anchor == TimeAnchor(clock_id=joined.identity, absolute_start_ns=None)
    assert extents.clock_id == joined.identity not in {g.anchor.clock_id for g in given}
    assert isinstance(joined, Audio) and joined.channels == given[0].channels


@pytest.mark.logic
def test_a_series_without_samples_has_an_extent_without_length(run: Run) -> None:
    """Every input keeps its place in `extents`, so the rows are the list's."""
    empty = RegularGroup(
        channels=_group([[1]]).channels, sampling_rate=RATE, data=numpy.zeros((1, 0), dtype=numpy.float32)
    )
    out = run(cc, {}, series=[_group([[1]]), empty, _group([[2]])])
    assert out["joined"].read().tolist() == [[1, 2]]
    assert out["extents"].start_ns.tolist() == [0, MS, MS] and out["extents"].end_ns.tolist() == [MS, MS, 2 * MS]


@pytest.mark.logic
def test_one_series_is_itself(run: Run) -> None:
    """A list of one gives the same samples, so the same identity."""
    series = _audio([[1, 2, 3]])
    assert run(cc, {}, series=[series])["joined"].identity == series.identity


@pytest.mark.logic
@pytest.mark.parametrize(
    ("series", "said"),
    [
        ([], "no series to combine"),
        ([_group([[1]]), _group([[1]], rate=2000.0)], "series 1 is at 2000.0 Hz and series 0 at 1000.0 Hz"),
        ([_group([[1]]), _group([[1]]), _group([[1], [2]])], "series 2 has channels"),
        ([_group([[1]]), _group([[1]], name="other")], "series 1 has channels"),
    ],
    ids=["none", "rate", "count", "name"],
)
def test_series_that_do_not_fit_are_refused(refused: Refused, series: list[Any], said: str) -> None:
    """The refusal names the position in the list and both sides."""
    error = refused(cc, {}, series=series)
    assert isinstance(error, ContentFault) and said in str(error)


@pytest.mark.logic
def test_the_class_is_the_first_series(run: Run) -> None:
    """Accelerometry gives accelerometry."""
    series = accelerometry(0.1, 50.0)
    assert isinstance(run(cc, {}, series=[series, series])["joined"], Accelerometry)


@pytest.mark.logic
@settings(max_examples=40)
@given(
    lengths=st.lists(st.integers(1, 20), min_size=1, max_size=6),
    rate=st.sampled_from([16_000.0, 44_100.0, 3.0]),
)
def test_cut_at_its_extents_a_join_gives_its_parts_back(lengths: list[int], rate: float) -> None:
    """`signal.crop` at `extents` returns each input's samples, at any rate."""
    parts = [
        Audio.from_array(numpy.full((1, n), (i + 1) / 10, dtype=numpy.float32), rate) for i, n in enumerate(lengths)
    ]
    clips, _ = cr.crop_series(*cc.concatenate(parts), 0.0)
    assert [c.identity for c in clips] == [p.identity for p in parts]


@pytest.mark.contract
def test_the_lineage_names_every_recording_in_the_order_given(tmp_path: Path) -> None:
    """The join was made from both files, by position; the other order is another result."""
    files = [tmp_path / "one.wav", tmp_path / "two.wav"]
    for value, file in enumerate(files, start=1):
        soundfile.write(file, numpy.full(160, value / 10, dtype=numpy.float32), 16_000, subtype="FLOAT")
    with sl.use(store=tmp_path / "store"):
        given = [sl.signal.channels(file, op="mean").outputs["channels"] for file in files]
        ahead, back = sl.signal.concatenate(given), sl.signal.concatenate(given[::-1])
        top, *sources = ahead.lineage().nodes
    assert isinstance(top, EntryNode) and [(e.port, e.position) for e in top.inputs] == [("series", 0), ("series", 1)]
    assert [s.identity for s in sources if isinstance(s, SourceNode)] == [input_identity(one) for one in given]
    assert ahead.checksum != back.checksum


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.concatenate::", "signal.concatenate/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
