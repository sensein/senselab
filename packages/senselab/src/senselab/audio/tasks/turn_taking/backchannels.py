"""`audio.backchannels`: the short interpausal units a listener produces inside another speaker's turn.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals

from senselab.audio.tasks.turn_taking.settings import SETTINGS, SETTINGS_FILE
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.audio.tasks.turn_taking.backchannels"


class BackchannelsParams(TaskParams):
    """Params of `audio.backchannels`: `max_s`, the longest unit that is one."""

    max_s: float = Field(
        default=SETTINGS["backchannel_max_s"],
        gt=0,
        allow_inf_nan=False,
        description="Seconds of the longest interpausal unit taken as a backchannel.",
        examples=[1.0],
    )


@task(
    name="audio.backchannels",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("ipus", "turns"), property="clock_id"),),
    data_sources=(SETTINGS_FILE,),
    input_forms={"ipus": "senselab.audio.tasks.turn_taking.forms:units"},
)
class Backchannels:
    """Pick the interpausal units of at most `max_s` whose midpoint is in a turn of another speaker, ordered by start.

    `ipus` (stretches of one speaker's speech between pauses) and `turns` are labelled by speaker.
    """

    inputs = {"ipus": Intervals, "turns": Intervals}
    outputs = {"backchannels": Intervals}
    Params = BackchannelsParams


@series.host_backend("audio.backchannels", WORKER_MODULE, requirements=("numpy",), data_sources=(SETTINGS_FILE,))
class Numpy:
    """The rule in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: BackchannelsParams) -> dict[str, Any]:
    ipus, turns = (series.series_of(inputs[port]) for port in ("ipus", "turns"))
    speakers, of_turn = ipus.label.astype(str), turns.label.astype(str)
    twice_middle = ipus.start_ns + ipus.end_ns
    kept = [
        i
        for i in numpy.flatnonzero(ipus.end_ns - ipus.start_ns <= series.seconds_ns(params.max_s)).tolist()
        if (
            (of_turn != speakers[i]) & (2 * turns.start_ns <= twice_middle[i]) & (twice_middle[i] <= 2 * turns.end_ns)
        ).any()
    ]
    rows = numpy.array(kept, dtype=numpy.int64)
    rows = rows[numpy.argsort(ipus.start_ns[rows], kind="stable")]
    found = Intervals(
        start_ns=ipus.start_ns[rows],
        end_ns=ipus.end_ns[rows],
        label=ipus.label[rows],
        clock_id=ipus.clock_id,
        time_step_ns=ipus.time_step_ns,
    )
    return {"backchannels": found}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"backchannels": <intervals@3.0 wire form>}}` per item, or its error."""
    return series.run_items(items, params, BackchannelsParams, _work)
