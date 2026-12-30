"""The task `audio.voice_features`, shared by its backends `praat` and `opensmile`."""

from collections.abc import Callable, Mapping
from typing import Literal

from pydantic import Field, model_validator
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendParams, Env, TaskParams, backend, task
from senselab_core.kernel.offers import Fixed, Offers
from senselab_core.kernel.results import Events, Intervals
from senselab_core.kernel.signals import Audio, Recording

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
        description="`summary`: one value per feature over the recording; `track`: each feature at its frame times.",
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
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Frame step in seconds; None takes the backend's (the `praat` f0 track is fixed at 10 ms).",
    )

    @model_validator(mode="after")
    def _check(self) -> "VoiceFeaturesParams":
        if self.features is not None and len(set(self.features)) != len(self.features):
            raise ValueError(f"features repeat: {list(self.features)}")
        if self.f0_range_hz is not None and not 0 < self.f0_range_hz[0] < self.f0_range_hz[1] < float("inf"):
            raise ValueError(f"f0_range_hz must satisfy 0 < low < high, got {list(self.f0_range_hz)}")
        return self


@task(name="audio.voice_features", version="2", kind="transform")
class VoiceFeatures:
    """Voice features of mono speech: `features` is one `Intervals` row, the recording, with a named column of each.

    Under `output="track"`, `features` is `Absent` (`not-requested`) and `tracks` is one recording of irregular groups,
    one per analysis, at its frame times, a missing frame NaN; under `summary`, `tracks` is `Absent`. `nuclei` holds
    the syllable nuclei the speech-rate features count, and `period_marks` the glottal periods of a `track` call that
    asks for them; each is `Absent` (`not-requested`) when the call asks for neither, and `opensmile` gives neither.
    A feature the recording leaves undefined is NaN (a missing value). `praat` takes mono 16 kHz audio, so resample
    first, and is the default backend; `opensmile` is not for commercial use. Measure spans of a recording by cropping
    it first.
    """

    inputs = {"audio": Audio}
    outputs = {"features": Intervals, "tracks": Recording, "nuclei": Events, "period_marks": Events}
    Params = VoiceFeaturesParams


def voice_backend(  # noqa: PLR0913 - what differs between the two backends
    name: str,
    version: str,
    worker: str,
    sources: Mapping[str, str],
    offers: Mapping[str, tuple[str, ...]],
    params: type[BackendParams] = BackendParams,
    supports: Mapping[str, tuple[object, ...]] | None = None,
    fixed: tuple[Fixed, ...] = (),
    companions: tuple[Companion, ...] = (),
    audio_rate: int | None = None,
) -> Callable[[type], type]:
    """Return the decorator that declares backend `name` of `audio.voice_features`: isolated, CPU, batch invariant.

    `offers` lists the `features` the backend gives for each `output`; a call naming another fails at plan time, as
    does one giving a param a value `fixed` does not allow where a feature it names is chosen. `audio_rate` is the rate
    it takes, None for any.
    """
    return backend(
        task="audio.voice_features",
        name=name,
        version=version,
        stack=name,
        env=Env.isolated(name),
        params=params,
        worker=worker,
        worker_sources=sources,
        min_input_ns=MIN_INPUT_NS,
        audio_channels=1,
        audio_rate=audio_rate,
        load_stub={"stub": True, "device": "cpu"},
        devices=("cpu",),
        batch_invariant=True,
        supports=supports or {},
        offers=Offers(param="features", by="output", values=offers, fixed=fixed),
        companions=companions,
    )
