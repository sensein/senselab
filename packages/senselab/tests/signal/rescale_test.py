"""`signal.rescale`: a series converted to other units of its dimension, by the table in `data/units.yaml`."""

from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.signal.tasks import rescale as rs
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import ACCEL_UNITS, Accelerometry, Audio, ChannelInfo, RegularGroup
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_core.testing.synth import accelerometry
from senselab_worker.faults import ContentFault, UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
STANDARD_GRAVITY = 9.80665
"""Metres per second squared in one g: exact by the definition of standard gravity (ISO 80000-3)."""


def _rescale(run: Run, series: Any, to_units: str) -> Any:  # noqa: ANN401
    return run(rs, {"to_units": to_units}, series=series)["rescaled"]


@pytest.mark.logic
def test_g_to_metres_per_second_squared_multiplies_by_standard_gravity(run: Run) -> None:
    """One g is 9.80665 m/s^2; every channel is relabelled and the series keeps its class and rate."""
    series = accelerometry(0.2, 50.0)
    out = _rescale(run, series, "m/s^2")
    assert isinstance(out, Accelerometry) and out.sampling_rate == series.sampling_rate
    assert {c.units for c in out.channels} == {"m/s^2"} and [c.name for c in out.channels] == ["x", "y", "z"]
    numpy.testing.assert_allclose(out.read(), series.read().astype(numpy.float64) * STANDARD_GRAVITY, rtol=1e-6)
    assert out.read().dtype == numpy.float32


@pytest.mark.logic
def test_the_round_trip_returns_the_samples_to_within_a_float32_step(run: Run) -> None:
    """G to m/s^2 and back is the identity, up to the two float32 roundings."""
    series = accelerometry(0.2, 50.0, seed=3)
    back = _rescale(run, _rescale(run, series, "m/s^2"), "g")
    assert [c.units for c in back.channels] == ["g"] * 3
    numpy.testing.assert_allclose(back.read(), series.read(), rtol=4 * 2.0**-23, atol=0)


@pytest.mark.logic
def test_the_same_units_return_the_samples_unchanged(run: Run) -> None:
    """Rescaling to the units a series is in changes no sample."""
    series = accelerometry(0.2, 50.0)
    numpy.testing.assert_array_equal(_rescale(run, series, "g").read(), series.read())


@pytest.mark.logic
def test_units_with_no_conversion_are_a_content_fault(refused: Refused) -> None:
    """Audio is in full-scale units, which the table does not convert; the item fails and names them."""
    error = refused(rs, {"to_units": "g"}, series=Audio.from_array(numpy.ones((1, 8), dtype=numpy.float32), 16000.0))
    assert isinstance(error, UnsupportedInput) and "FS" in str(error)


@pytest.mark.logic
def test_channels_in_two_dimensions_are_refused(refused: Refused) -> None:
    """One target unit cannot hold a channel of acceleration beside one of something else."""
    mixed = RegularGroup(
        channels=(ChannelInfo(name="a", type="accel", units="g"), ChannelInfo(name="b", type="ecg", units="mV")),
        sampling_rate=50.0,
        data=numpy.zeros((2, 4), dtype=numpy.float32),
    )
    assert isinstance(refused(rs, {"to_units": "m/s^2"}, series=mixed), ContentFault)


@pytest.mark.logic
def test_a_unit_the_table_does_not_hold_is_refused_at_params() -> None:
    """`to_units` is a unit of `data/units.yaml`; the refusal lists them."""
    with pytest.raises(ValidationError, match=r"m/s\^2"):
        rs.RescaleParams(to_units="furlongs")


@pytest.mark.logic
def test_the_acceleration_family_is_the_set_accelerometry_holds() -> None:
    """The table converts exactly the units `Accelerometry` accepts, so a unit is added in both or the load fails."""
    assert set(rs.UNITS["families"]["acceleration"]) == set(ACCEL_UNITS)


@pytest.mark.logic
def test_every_unit_has_one_family_and_a_positive_size() -> None:
    """The table maps each unit to one family and a positive size in the family's base unit."""
    sizes = [size for family in rs.UNITS["families"].values() for size in family.values()]
    assert sizes and all(isinstance(s, float) and s > 0 for s in sizes)
    names = [u for family in rs.UNITS["families"].values() for u in family]
    assert len(names) == len(set(names))


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.rescale::", "signal.rescale/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
