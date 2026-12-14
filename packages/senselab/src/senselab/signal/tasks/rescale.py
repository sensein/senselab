"""`signal.rescale`: a regular series converted to other units of its dimension.

The backend `numpy` and its worker (`load`, `handle`) are this module. The units and their sizes are in
`data/units.yaml` (`UNITS`).
"""

from collections.abc import Mapping
from importlib import resources
from typing import Any

import numpy
from pydantic import Field, field_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.signals import ChannelInfo, RegularSeries
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import UnsupportedInput

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.rescale"
_UNITS_FILE = "signal/data/units.yaml"
UNITS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_UNITS_FILE), "units.yaml")
_FAMILIES: dict[str, dict[str, float]] = UNITS["families"]


def _family(units: str) -> str | None:
    return next((name for name, sizes in _FAMILIES.items() if units in sizes), None)


class RescaleParams(TaskParams):
    """Params of `signal.rescale`: the units `to_units` every channel is converted to."""

    to_units: str = Field(
        description="A unit of `data/units.yaml`.", examples=["m/s^2"], json_schema_extra={"contract_probe": "m/s^2"}
    )

    @field_validator("to_units")
    @classmethod
    def _known(cls, value: str) -> str:
        if _family(value) is None:
            known = sorted(u for sizes in _FAMILIES.values() for u in sizes)
            raise ValueError(f"to_units {value!r} is not a unit of data/units.yaml; one of {known}")
        return value


@task(name="signal.rescale", version="1", kind="transform", like={"rescaled": "series"}, data_sources=(_UNITS_FILE,))
class Rescale:
    """Convert every channel of a regularly sampled series to `to_units`, keeping its rate and class.

    A channel in the units already is unchanged. A channel whose units are not in the table, or in another family
    than `to_units`, is refused. The product is in float64 and the output float32.
    """

    inputs = {"series": RegularSeries}
    outputs = {"rescaled": RegularSeries}
    Params = RescaleParams


@series.host_backend("signal.rescale", WORKER_MODULE, requirements=("numpy", "pyyaml"), data_sources=(_UNITS_FILE,))
class Numpy:
    """The unit conversion in numpy."""


def factor(units: str, to_units: str) -> float:
    """Return how many `to_units` one of `units` is.

    Raises:
        ContentFault: if `units` is not in the table or is in another family than `to_units`.
    """
    family = _family(to_units)
    if family is None or units not in _FAMILIES[family]:
        raise UnsupportedInput(
            f"units {units!r} cannot be converted to {to_units!r}: not in its family of data/units.yaml"
        )
    return _FAMILIES[family][units] / _FAMILIES[family][to_units]


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: RescaleParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    scales = numpy.array([factor(c.units, params.to_units) for c in source.channels])
    out = series.samples_of(source).astype(numpy.float64) * scales[:, None]
    channels = tuple(ChannelInfo.model_validate({**c.model_dump(), "units": params.to_units}) for c in source.channels)
    return {"rescaled": series.like_series(source, channels, source.sampling_rate, out)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"rescaled": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, RescaleParams, _work)
