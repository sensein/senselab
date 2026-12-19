"""`voice_activity`: where a recording holds human voice, as the union of its diarization's speaker turns.

`build()` takes one `Audio` (`audio`) and gives one `Intervals` (`voice`): `audio.diarize`, then `signal.spans` with
`op="union"`, every row labelled `voice`. The run config's `pipelines.voice_activity` mapping may name the
diarization `model`; with none the task's catalogue default is used.
"""

from collections.abc import Mapping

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


def build(config: LoadedProfile | None = None) -> Pipeline:
    """Return the pipeline: `audio.diarize` on `audio`, then the union of its turns as `voice`.

    Raises:
        PipelineError: as `_model` reads `config`.
    """
    pipeline = Pipeline(NAME)
    turns = pipeline.add(sl.audio.Diarize(_model(config)), audio=pipeline.input("audio", "Audio"))
    union = pipeline.add(sl.signal.Spans(op="union", label=LABEL), spans=[turns.out.turns])
    pipeline.output(voice=union.out.spans)
    return pipeline
