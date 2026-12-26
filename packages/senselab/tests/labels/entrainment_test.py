"""`labels.entrainment`: proximity, convergence and synchrony of turns against seeded re-pairings."""

import math
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.labels.tasks import entrainment
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S


def _turns(speakers: str, **features: Any) -> Intervals:  # noqa: ANN401 - columns of numbers
    start = numpy.arange(len(speakers), dtype=numpy.int64) * NS_PER_S
    return Intervals(
        start_ns=start,
        end_ns=start + NS_PER_S // 2,
        label=numpy.array(list(speakers), dtype=str),
        clock_id="clock:a",
        time_step_ns=1,
        value_names=tuple(features),
        value_units=("Hz",) * len(features),
        values=numpy.array(list(features.values()), dtype=float).T if features else None,
    )


def _run(turns: Intervals, **params: Any) -> dict[str, dict[str, float]]:  # noqa: ANN401
    [out] = entrainment.handle(None, [{"id": "a", "inputs": {"turns": wire_form(turns, READER)}}], params)
    if "error" in out:
        raise out["error"]
    table = from_wire_form(out["outputs"]["entrainment"])
    assert isinstance(table, Intervals) and table.values is not None
    return {
        str(label): dict(zip(table.value_names, row, strict=True))
        for label, row in zip(table.label, table.values.tolist(), strict=True)
    }


@pytest.mark.logic
def test_turns_that_follow_each_other_are_near_and_in_step() -> None:
    """B repeats what A just did: the distance is 0, the correlation 1, and few re-pairings do as well."""
    a = [100.0, 180.0, 130.0, 210.0, 160.0, 240.0, 120.0]
    out = _run(_turns("AB" * 7, pitch=[v for v in a for _ in range(2)]))
    b = out["B"]
    found = [b[f"pitch.{name}"] for name in ("pairs", "adjacent_difference", "synchrony_r")]
    assert found == pytest.approx([7, 0, 1])
    assert b["pitch.proximity"] == b["pitch.other_difference"] > 0
    assert b["pitch.proximity_p"] < 0.05 and b["pitch.synchrony_p"] < 0.05
    assert b["pitch.proximity_surrogate"] < b["pitch.proximity"] and math.isnan(b["pitch.convergence_r"])
    assert out["all"]["pitch.pairs"] == 13 and out["A"]["pitch.pairs"] == 6


@pytest.mark.logic
def test_speakers_who_grow_alike_converge() -> None:
    """A distance that shrinks with time correlates negatively with it."""
    out = _run(_turns("AB" * 6, pitch=[v for i in range(6) for v in (100.0, 100.0 + 60 - 10 * i)]))
    assert out["B"]["pitch.convergence_r"] == pytest.approx(-1) and out["B"]["pitch.convergence_p"] < 0.05


@pytest.mark.logic
def test_the_seed_fixes_a_result_whatever_is_measured_beside_it() -> None:
    """The same seed gives the same surrogates with another measurement present; another seed gives others."""
    rng = numpy.random.default_rng(1)
    pitch, level = rng.normal(150, 20, 16), rng.normal(60, 5, 16)
    alone = _run(_turns("AB" * 8, pitch=pitch), seed=3)["all"]
    beside = _run(_turns("AB" * 8, level=level, pitch=pitch), seed=3)["all"]
    assert {k: beside[k] for k in alone} == alone
    other = _run(_turns("AB" * 8, pitch=pitch), seed=4)["all"]
    assert other["pitch.synchrony_r"] == alone["pitch.synchrony_r"]
    assert other["pitch.synchrony_surrogate_r"] != alone["pitch.synchrony_surrogate_r"]


@pytest.mark.logic
def test_turns_without_a_value_or_the_floor_are_left_out() -> None:
    """A missing value and an embedded turn drop their turn, so its neighbours pair; the flags are not measured."""
    turns = _turns("ABBAB", pitch=[1, 9, 2, math.nan, 3], embedded=[0, 1, 0, 0, 0])
    out = _run(turns, n_surrogates=0)
    assert out["all"]["pitch.pairs"] == 1 and out["all"]["pitch.adjacent_difference"] == 1
    assert not any(name.startswith("embedded") for name in out["all"])
    assert math.isnan(out["all"]["pitch.proximity_p"])


@pytest.mark.logic
def test_nothing_to_measure_is_a_content_fault() -> None:
    """Turns without values, a measurement they lack, and a speaker named as the pooled row are refused."""
    with pytest.raises(ContentFault, match="no measurement"):
        _run(_turns("AB"))
    with pytest.raises(ContentFault, match="energy"):
        _run(_turns("AB", pitch=[1, 2]), features=["energy"])
    named = _turns("AB", pitch=[1, 2]).model_copy(update={"label": numpy.array(["all", "B"])})
    with pytest.raises(ContentFault, match="all"):
        _run(named)


@pytest.mark.logic
@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.sampled_from("ABC"), st.integers(-50, 50)), min_size=1, max_size=20))
def test_the_distance_to_other_turns_is_the_mean_over_each_pair(drawn: list[tuple[str, int]]) -> None:
    """The ranked sums give the mean a loop over the partner's other turns gives."""
    speaker, values = numpy.array([s for s, _ in drawn]), numpy.array([float(v) for _, v in drawn])
    pairs = entrainment.pairs_of(speaker, values, numpy.arange(len(drawn), dtype=float))
    expected = []
    for i in range(1, len(drawn)):
        if speaker[i] != speaker[i - 1]:
            others = [values[j] for j in range(len(drawn)) if speaker[j] == speaker[i - 1] and j != i - 1]
            expected.append(numpy.mean(numpy.abs(values[i] - numpy.array(others))) if others else math.nan)
    assert pairs.other.tolist() == pytest.approx(expected, nan_ok=True, abs=1e-9)
