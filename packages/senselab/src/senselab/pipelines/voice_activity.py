"""`voice_activity`: where a recording holds human voice, as the union of its diarization's speaker turns.

`build()` takes one `Audio` (`audio`) of any channels and rate and gives one `Intervals` (`voice`): the mean of the
channels (`signal.channels`) at the rate the diarization takes (`signal.resample`), `audio.diarize`, then
`signal.spans` with `op="union"`, every row labelled `voice`. The run config's `pipelines.voice_activity` mapping may
name the diarization `model`; with none the task's catalogue default is used.
"""

from collections.abc import Mapping

from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.pipeline import Pipeline, PipelineError
from senselab_core.runtime.layers import LoadedProfile

import senselab as sl

NAME = "voice_activity"
LABEL = "voice"
"""The label of every interval of `voice`."""
SETTINGS = ("model",)
"""The keys of `pipelines.voice_activity` that `build` reads."""


def _model(config: LoadedProfile | None) -> str | None:
    """Return the `model` of `config`'s `pipelines.voice_activity` mapping, or None when it names none.

    Raises:
        PipelineError: `config` is not a run config, `pipelines` or `pipelines.voice_activity` is not a mapping, or
            the latter has a key other than `SETTINGS` or a `model` that is not text.
    """
    if config is None:
        return None
    if config.kind != "run":
        raise PipelineError(f"{NAME} reads a run config, not a {config.kind} profile")
    section = config.document.get("pipelines")
    if section is not None and not isinstance(section, Mapping):
        raise PipelineError(f"pipelines of the run config is a mapping, not {type(section).__name__}")
    settings = None if section is None else section.get(NAME)
    if settings is None:
        return None
    if not isinstance(settings, Mapping):
        raise PipelineError(f"pipelines.{NAME} of the run config is a mapping, not {type(settings).__name__}")
    unknown = sorted(set(settings) - set(SETTINGS))
    if unknown:
        raise PipelineError(f"pipelines.{NAME} of the run config has no key {unknown}; its keys are {list(SETTINGS)}")
    model = settings.get("model")
    if model is not None and not isinstance(model, str):
        raise PipelineError(f"pipelines.{NAME}.model of the run config is text, not {type(model).__name__}")
    return model


def _rate() -> int:
    """Return the sampling rate every backend of `audio.diarize` takes."""
    [rate] = {b.audio_rate for b in REGISTRY.backends("audio.diarize") if isinstance(b.audio_rate, int)}
    return rate


def build(config: LoadedProfile | None = None) -> Pipeline:
    """Return the pipeline: `audio.diarize` on a mono copy of `audio` at its rate, then the union as `voice`.

    Raises:
        PipelineError: as `_model` reads `config`.
    """
    pipeline = Pipeline(NAME)
    mono = pipeline.add(sl.signal.Channels(op="mean"), id="mono", series=pipeline.input("audio", "Audio"))
    resampled = pipeline.add(sl.signal.Resample(target_rate=_rate()), id="rate", series=mono.out.channels)
    turns = pipeline.add(sl.audio.Diarize(_model(config)), audio=resampled.out.series)
    union = pipeline.add(sl.signal.Spans(op="union", label=LABEL), spans=[turns.out.turns])
    pipeline.output(voice=union.out.spans)
    return pipeline
