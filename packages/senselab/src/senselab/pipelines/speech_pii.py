"""`speech_pii`: the personally identifying speech in a video's soundtrack, masked in the soundtrack.

`build(config)` takes one `Video` (`video`) and gives `audio` (the masked soundtrack, as demuxed), `masked` (the
`Intervals` that were masked), `spans` (`TextSpans` over the transcript's text), `transcript` (words placed on the
video's clock), `gaps` (where someone speaks and no word was written) and `overlaps` (where several speak at once):
`multimodal.demux`; a mono copy (`signal.channels`) resampled to the ASR model's rate (`signal.resample`);
`audio.speech_to_text` at segment level; `audio.align`, which places the words of its segments; `text.pii_spans` over
the aligned transcript; `audio.redact` of the demuxed audio by those spans; `audio.diarize` with overlaps kept, and
`audio.unwritten_speech` of its turns and the transcript; `audio.mask_spans` of the demuxed audio by what `audio.redact`
masked and by those of `gaps` and `overlaps` that `mask_unwritten` picks. With `none` nobody looks for such speech, and
both are absent (`not-requested`). The run config's `pipelines.speech_pii` mapping may give `mask_unwritten`
(`gaps`, `overlaps`, `both` or `none`), `unwritten_margin_s`, `pad_s`, `expand_to_neighbors`, `mask_doubtful_times`,
`fill`, `bleep_hz` (with `fill` `bleep`), `language`, `family`, `asr_model`, `diarize_model` and `align_model`.
`data/pipelines/speech_pii.yaml` has the defaults of the mask, the aligner, and the diarization model, and the catalogue
that of the ASR model. With no `language` the words are aligned in the one the ASR model detects, and a recording with
words whose language could not be told, or that is in more than one, fails until `language` is given. When the ASR model
hears nothing, `align` notes that it had no word to place, and all speech is in `gaps`; when the diarization model hears
nothing either, the sound comes back as it was. The execution profile picks each
node's backend, `text.pii_spans` included.
"""

from importlib import resources
from typing import Any

from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.pipeline import Pipeline, PipelineError
from senselab_core.runtime.catalogue import UnknownModel
from senselab_core.runtime.config import load_yaml

import senselab as sl
from senselab._api.call import ApiError
from senselab._api.packaged import CATALOGUE
from senselab.pipelines import Config, run_config_section

NAME = "speech_pii"
SETTINGS = (
    "pad_s",
    "expand_to_neighbors",
    "mask_doubtful_times",
    "mask_unwritten",
    "unwritten_margin_s",
    "fill",
    "bleep_hz",
    "language",
    "family",
    "asr_model",
    "align_model",
    "diarize_model",
)
"""The keys of `pipelines.speech_pii` that `build` reads."""
MASKED: dict[str, tuple[str, ...]] = {
    "none": (),
    "gaps": ("gaps",),
    "overlaps": ("overlaps",),
    "both": ("gaps", "overlaps"),
}
"""The outputs of `audio.unwritten_speech` that each value of `mask_unwritten` masks."""
WITHOUT_TURNS = (
    "Or name a diarizer without a sign-up in `diarize_model` of `pipelines.speech_pii`, as the packaged "
    "nvidia/diar_streaming_sortformer_4spk-v2. "
    'Or, to run without a diarizer, set `mask_unwritten` to "none": sl.use(config=sl.RunConfig(settings='
    '{"pipelines": {"speech_pii": {"mask_unwritten": "none"}}})), then build the pipeline again. Speech that the '
    "recognizer did not write, and speech of several people at once, is then not looked for and not masked: names in "
    "it stay audible."
)
"""What a run without the diarizer takes and leaves out."""
SETTINGS_FILE = "speech_pii.yaml"
SETTINGS_FORMAT = "pipeline-settings@1.0"


def packaged_settings() -> dict[str, Any]:
    """Return the packaged settings: the defaults of the mask, the aligner, and the diarizer.

    Raises:
        ValueError: if the file is not a `pipeline-settings@1.0`; the message names the tag it has.
    """
    raw = load_yaml(resources.files("senselab").joinpath("data", "pipelines", SETTINGS_FILE), SETTINGS_FILE)
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"{SETTINGS_FILE} is tagged {raw.get('format')!r}, not the {SETTINGS_FORMAT} this build reads")
    return {k: v for k, v in raw.items() if k != "format"}


def settings(config: Config) -> dict[str, Any]:
    """Return `pipelines.speech_pii` of the run config `config`, or nothing given, over the packaged settings.

    Raises:
        PipelineError: `config` is no run config, the section is no mapping, it has another key, a model is not text, or
            `mask_unwritten` is not one of `MASKED`.
    """
    found = run_config_section(config, NAME, (), SETTINGS)
    for key in ("asr_model", "align_model", "diarize_model"):
        if key in found and not isinstance(found[key], str):
            raise PipelineError(f"pipelines.{NAME}.{key} of the run config is text, not {type(found[key]).__name__}")
    given = {**packaged_settings(), **found}
    _masked(given["mask_unwritten"], " of the run config")
    return given


def _masked(mask_unwritten: object, of: str = "") -> tuple[str, ...]:
    """Return the outputs that `mask_unwritten` masks (`MASKED`); an error says where it is from by `of`."""
    if mask_unwritten not in tuple(MASKED):
        raise PipelineError(f"pipelines.{NAME}.mask_unwritten{of} is {mask_unwritten!r}, not one of {sorted(MASKED)}")
    return MASKED[str(mask_unwritten)]


def _diarizer(model: str | None) -> Any:  # noqa: ANN401 - a configured tool
    """Return `audio.diarize` with `model`, keeping the speech of several people at once.

    With no model, the catalogue default runs: it gives overlaps without a setting. Only pyannote needs
    `exclusive` set to keep them.
    """
    model_id = CATALOGUE.default("audio.diarize").id if model is None else model.split("@", 1)[0]
    pyannote = "pyannote" in CATALOGUE.entry(model_id).backends
    return sl.audio.Diarize(model, backend_params={"pyannote": {"exclusive": False}} if pyannote else {})


def _model(model: str | None, key: str, pipeline: str = NAME) -> tuple[str | None, str]:
    """Return the pinned reference of `model` and its catalogue id; with none, None and the ASR default's id.

    An error names the setting `key` of `pipeline`.
    """
    if model is None:
        return None, CATALOGUE.default("audio.speech_to_text").id
    model_id = model.split("@", 1)[0]
    try:
        entry = CATALOGUE.entry(model_id)
    except UnknownModel as err:
        raise PipelineError(f"pipelines.{pipeline}.{key}: {err}") from err
    return (model if "@" in model else f"{model_id}@{entry.revision}"), model_id


def _rate(asr_id: str, align_id: str) -> int:
    """Return the sampling rate the ASR model takes, which the aligner must take too."""
    targets = CATALOGUE.input_targets(asr_id)
    if "audio_rate" not in targets:
        raise PipelineError(f"the catalogue states no audio_rate for {asr_id}")
    limit = CATALOGUE.entry(align_id).max_input
    if limit is None or limit.sampling_rate != targets["audio_rate"]:
        raise PipelineError(f"{align_id} does not take the {targets['audio_rate']} Hz of {asr_id}")
    rate: int = targets["audio_rate"]
    return rate


def _refuse_replacing(model_id: str) -> None:
    """Refuse the aligner `model_id` when its backend writes other words than the recognizer's, which are searched."""
    backends = REGISTRY.backends("audio.align")
    if any(b.replaces_text for b in backends if model_id in b.models):
        usable = sorted(m for b in backends if not b.replaces_text for m in b.models)
        raise PipelineError(
            f"pipelines.{NAME}.align_model: {model_id} writes the words it hears in place of the recognizer's, so "
            f"names would not be found in them; choose {' or '.join(usable)}"
        )


def build(config: Config = None) -> Pipeline:
    """Return the pipeline over `video`, its settings read from `config`, or from the session's run config (`settings`).

    Raises:
        PipelineError: as `settings` reads `config`, a model is not in the catalogue, the aligner replaces the words or
            does not take the ASR model's rate, or a node's params refuse the settings.
    """
    given = settings(config)
    asr, asr_id = _model(given.get("asr_model"), "asr_model")
    align, align_id = _model(given["align_model"], "align_model")
    _refuse_replacing(align_id)
    diarize, _ = _model(given["diarize_model"], "diarize_model")
    rate = _rate(asr_id, align_id)
    try:
        redact = sl.audio.Redact(
            pad_s=given["pad_s"],
            fill=given["fill"],
            bleep_hz=given.get("bleep_hz"),
            expand_to_neighbors=given["expand_to_neighbors"],
            mask_doubtful_times=given["mask_doubtful_times"],
        )
        compare = sl.audio.UnwrittenSpeech(margin_s=given["unwritten_margin_s"])
        diarizer = _diarizer(diarize)
    except ApiError as err:
        raise PipelineError(f"pipelines.{NAME}: {err}") from err
    ports = _masked(given["mask_unwritten"])
    without = {"turns": WITHOUT_TURNS} if ports else {}
    pipeline = Pipeline(NAME, settings=given, defaults=packaged_settings(), without=without)
    sound = pipeline.add(sl.multimodal.Demux(), id="demux", video=pipeline.input("video", "Video"))
    mono = pipeline.add(sl.signal.Channels(op="mean"), id="mono", series=sound.out.audio)
    resampled = pipeline.add(sl.signal.Resample(target_rate=rate), id="rate", series=mono.out.channels)
    heard = pipeline.add(
        sl.audio.SpeechToText(asr, language=given.get("language"), timestamps="segment"),
        id="asr",
        audio=resampled.out.series,
    )
    placed = pipeline.add(
        sl.audio.Align(align, language=given.get("language")),
        id="align",
        audio=resampled.out.series,
        transcript=heard.out.transcript,
    )
    found = pipeline.add(sl.text.PiiSpans(family=given.get("family")), id="pii", text=placed.out.transcript)
    masked = pipeline.add(
        redact, id="redact", audio=sound.out.audio, spans=found.out.spans, transcript=placed.out.transcript
    )
    if ports:
        turns = pipeline.add(diarizer, id="turns", audio=resampled.out.series)
        listed = pipeline.add(compare, id="unwritten", turns=turns.out.turns, transcript=placed.out.transcript).out
        gaps, overlaps = listed.gaps, listed.overlaps
        spans = [masked.out.masked, *(getattr(listed, port) for port in ports)]
        fill = sl.audio.MaskSpans(pad_s=0.0, fill=given["fill"], bleep_hz=given.get("bleep_hz"))
        masked = pipeline.add(fill, id="mask", audio=sound.out.audio, spans=spans)
    else:
        gaps = overlaps = pipeline.add(sl.signal.NotRequested(), id="unwritten", recording=sound.out.audio).out.rows
    pipeline.output(
        audio=masked.out.audio,
        masked=masked.out.masked,
        spans=found.out.spans,
        transcript=placed.out.transcript,
        gaps=gaps,
        overlaps=overlaps,
    )
    return pipeline
