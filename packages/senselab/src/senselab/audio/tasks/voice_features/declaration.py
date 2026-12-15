"""The task `audio.voice_features`, shared by its backends `praat` and `opensmile`."""

from collections.abc import Callable, Mapping
from typing import Literal

from pydantic import Field, model_validator
from senselab_core.kernel.declare import BackendParams, Env, TaskParams, backend, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, RegularSeries

from senselab.audio.tasks.voice_features.common import MIN_INPUT_NS


class VoiceFeaturesParams(TaskParams):
    """Params of `audio.voice_features`: the `features` to measure, `summary` or `track` output, and the analysis."""

    features: tuple[str, ...] | None = Field(
        default=None,
        min_length=1,
        description="Features of the backend's list; None takes all of them. A track is one feature.",
        examples=[["mean_f0_hertz", "local_jitter"]],
        json_schema_extra={"contract_probe": None},
    )
    output: Literal["summary", "track"] = Field(
        default="summary",
        description="`summary`: one value per feature over the recording; `track`: one series per feature.",
        examples=["summary"],
    )
    f0_range_hz: tuple[float, float] | None = Field(
        default=None,
        description="The lowest and highest f0 searched, in Hz; None derives it from the recording.",
        examples=[[75.0, 500.0]],
    )
    win_length_s: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, description="Analysis window in seconds; None takes the backend's."
    )
    hop_length_s: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, description="Frame step in seconds; None takes the backend's."
    )

    @model_validator(mode="after")
    def _check(self) -> "VoiceFeaturesParams":
        if self.features is not None and len(set(self.features)) != len(self.features):
            raise ValueError(f"features repeat: {list(self.features)}")
        if self.f0_range_hz is not None and not 0 < self.f0_range_hz[0] < self.f0_range_hz[1] < float("inf"):
            raise ValueError(f"f0_range_hz must satisfy 0 < low < high, got {list(self.f0_range_hz)}")
        return self


@task(name="audio.voice_features", version="1", kind="transform")
class VoiceFeatures:
    """Voice features of mono speech: `features` is one `Intervals` row, the recording, with a named column of each.

    Under `output="track"`, `features` is `Absent` (`not-measured`) and `tracks` holds one series per feature, sampled
    at `hop_length_s`; under `summary`, `tracks` is `Absent`. A feature the recording leaves undefined is refused
    and named. Measure spans of a recording by cropping it first.
    """

    inputs = {"audio": Audio}
    outputs = {"features": Intervals, "tracks": list[RegularSeries]}
    Params = VoiceFeaturesParams


def voice_backend(  # noqa: PLR0913 - what differs between the two backends
    name: str,
    worker: str,
    sources: Mapping[str, str],
    params: type[BackendParams] = BackendParams,
    supports: Mapping[str, tuple[object, ...]] | None = None,
) -> Callable[[type], type]:
    """Return the decorator that declares backend `name` of `audio.voice_features`: isolated, CPU, batch invariant."""
    return backend(
        task="audio.voice_features",
        name=name,
        version="1",
        stack=name,
        env=Env.isolated(name),
        params=params,
        worker=worker,
        worker_sources=sources,
        min_input_ns=MIN_INPUT_NS,
        load_stub={"stub": True, "device": "cpu"},
        devices=("cpu",),
        batch_invariant=True,
        supports=supports or {},
    )
