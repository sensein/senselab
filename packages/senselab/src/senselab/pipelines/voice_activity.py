"""`voice_activity`: where a recording holds human voice, as the union of its diarization's speaker turns.

`build()` takes one `Audio` (`audio`) of any channels and rate and gives one `Intervals` (`voice`): the mean of the
channels (`signal.channels`) at the rate the diarization takes (`signal.resample`), `audio.diarize`, then
`signal.spans` with `op="union"`, every row labelled `voice`. The run config's `pipelines.voice_activity` mapping may
name the diarization `model`; with none the task's catalogue default is used.
"""

from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.pipeline import Pipeline, PipelineError

import senselab as sl
from senselab.pipelines import Config, run_config_section

NAME = "voice_activity"
LABEL = "voice"
"""The label of every interval of `voice`."""
SETTINGS = ("model",)
"""The keys of `pipelines.voice_activity` that `build` reads."""


def _model(config: Config) -> str | None:
    """Return the `model` of the pipeline's settings, or None when they name none.

    Raises:
        PipelineError: as `run_config_section`, or the `model` is not text.
    """
    model = run_config_section(config, NAME, (), SETTINGS).get("model")
    if model is not None and not isinstance(model, str):
        raise PipelineError(f"pipelines.{NAME}.model of the run config is text, not {type(model).__name__}")
    return model


def _rate() -> int:
    """Return the sampling rate every backend of `audio.diarize` takes."""
    [rate] = {b.audio_rate for b in REGISTRY.backends("audio.diarize") if isinstance(b.audio_rate, int)}
    return rate


def build(config: Config = None) -> Pipeline:
    """Return the pipeline: `audio.diarize` on a mono copy of `audio` at its rate, then the union as `voice`.

    Raises:
        PipelineError: as `_model` reads `config`.
    """
    model = _model(config)
    pipeline = Pipeline(NAME, settings={"model": model}, defaults={"model": None})
    mono = pipeline.add(sl.signal.Channels(op="mean"), id="mono", series=pipeline.input("audio", "Audio"))
    resampled = pipeline.add(sl.signal.Resample(target_rate=_rate()), id="rate", series=mono.out.channels)
    turns = pipeline.add(sl.audio.Diarize(model), audio=resampled.out.series)
    union = pipeline.add(sl.signal.Spans(op="union", label=LABEL), spans=[turns.out.turns])
    pipeline.output(voice=union.out.spans)
    return pipeline
