"""`signal.windows`: regular windows over a series, as intervals on its clock.

The backend `numpy` and its worker (`load`, `handle`) are this module; `windows_of` is the plan on a series' length.
"""

from collections.abc import Mapping
from typing import Any, Literal

import numpy
from pydantic import Field, model_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Sequenced
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series, windowing

WORKER_MODULE = "senselab.signal.tasks.windows"
Tail = Literal["pin", "fold", "drop"]
Align = Literal["time", "frames"]


class WindowsParams(TaskParams):
    """Params of `signal.windows`: the window `length_s`, the `hop_s` between starts, the `tail` rule, `align`."""

    length_s: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Window length in seconds.",
        examples=[1.0],
        json_schema_extra={"contract_probe": 1.0},
    )
    hop_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Seconds between window starts; None is `length_s`, so the windows tile.",
        examples=[0.5],
    )
    tail: Tail = Field(
        default="pin",
        description="What happens past the last whole window. `pin`: one more window ends at the series' end. "
        "`fold`, `drop`: the windows tile and a tail shorter than `min_tail_s` joins the last window or is dropped.",
        examples=["pin"],
    )
    min_tail_s: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="The shortest tail kept as a window of its own, under `fold` or `drop`.",
        examples=[3.0],
    )

    align: Align = Field(
        default="time",
        description="`time`: edges at the plan's instants. `frames`: each edge moves to the first frame time at or "
        "after it, so a window holds whole frames; a video's backend takes it.",
        examples=["frames"],
    )

    @model_validator(mode="after")
    def _tail_rule_fits_the_windows(self) -> "WindowsParams":
        if self.tail == "pin":
            if self.min_tail_s:
                raise ValueError("min_tail_s applies to tail fold or drop; pin keeps every window whole")
        elif self.hop_s not in (None, self.length_s):
            raise ValueError(f"tail {self.tail} tiles the series, so hop_s is None or length_s, not {self.hop_s}")
        if self.min_tail_s > self.length_s:
            raise ValueError(f"min_tail_s {self.min_tail_s} exceeds length_s {self.length_s}")
        return self


@task(name="signal.windows", version="2", kind="transform")
class Windows:
    """Windows of `length_s` every `hop_s` from the start of a series or a video, as intervals on its clock.

    Times are integer nanoseconds from the first sample of a series or from the start of a video's container; the last
    window ends at the series' length, floored, or one frame step after a video's last frame. A span no longer than a
    window is one window over all of it. `tail` says what happens past the last whole window; a series refuses a bare
    group, which has no clock. The intervals' time step is the series' sample step, or a video's frame step (its median
    spacing, for a variable frame rate). With `align="frames"` of a video each edge is a frame time; a window that then
    holds no frame (over a gap) has zero length and keeps its label.
    """

    inputs = {"series": Sequenced}
    outputs = {"windows": Intervals}
    Params = WindowsParams


@series.host_backend(
    "signal.windows", WORKER_MODULE, requirements=("numpy",), version="2", supports={"align": ("time",)}
)
class Numpy:
    """The window plan in integer arithmetic."""


def windows_of(frames: int, rate: float, params: WindowsParams) -> tuple[list[int], list[int]]:
    """Return the start and end of each window over `frames` samples at `rate` Hz, in integer ns from the first sample.

    Raises:
        ContentFault: if `frames` is not positive.
    """
    if frames <= 0:
        raise ContentFault("a series without samples has no windows")
    return windowing.plan(
        series.ns_at(frames, rate),
        series.seconds_ns(params.length_s),
        None if params.hop_s is None else series.seconds_ns(params.hop_s),
        params.tail,
        series.seconds_ns(params.min_tail_s),
    )


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: WindowsParams) -> dict[str, Any]:
    source = series.regular_of(inputs["series"])
    starts, ends = windows_of(source.frames, source.sampling_rate, params)
    return {
        "windows": Intervals(
            start_ns=numpy.array(starts, dtype=numpy.int64),
            end_ns=numpy.array(ends, dtype=numpy.int64),
            label=numpy.arange(len(starts), dtype=numpy.int64),
            clock_id=series.clock_of(source),
            time_step_ns=series.step_ns(source.sampling_rate),
        )
    }


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"windows": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, WindowsParams, _work)
