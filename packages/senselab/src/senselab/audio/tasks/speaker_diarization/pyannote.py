"""Worker of backend `pyannote` of `audio.diarize`: the pyannote.audio diarization pipeline, one turn table per item.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`intervals@3.0` wire form of speaker turns, or one typed fault, per item. Imports are stdlib, numpy and
`senselab_worker`; `torch` and the library load when the pipeline is built. A gated model reads `HF_TOKEN` from the
environment.
"""

import hashlib
import inspect
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.notes import validation
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.speaker_diarization.turns import Turns, frame_step_ns, intervals
from senselab.item_faults import init_model, mono_samples

WORKER_MODULE = "senselab.audio.tasks.speaker_diarization.pyannote"
MODEL_ID = "pyannote/speaker-diarization-community-1"
EXPECTED_RATE = 16_000
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})
_HINTS = ("num_speakers", "min_speakers", "max_speakers")
GROUPING = {"clustering_threshold": 0.6, "evidence_weight": 0.07, "speaker_penalty": 0.8, "min_active_ratio": 0.2}
"""The grouping settings and the values the pinned pipeline has for them."""
_CLUSTERING = {"clustering_threshold": "threshold", "evidence_weight": "Fa", "speaker_penalty": "Fb"}
"""The pipeline's own names of those that are parameters of its clustering."""
_BACKEND_PARAMS = ("exclusive", *GROUPING)
WINDOW_VOICES = "window_voices"
"""The count of voices over all windows, each voice counted once in each window it is heard in."""
NOT_GROUPED = "window_voices_not_grouped"
"""How many of those were too short alone to help form the speakers."""
SEGMENTATION_RECEPTIVE_FIELD_SAMPLES = 991
MIN_INPUT_NS = SEGMENTATION_RECEPTIVE_FIELD_SAMPLES * NS_PER_S // EXPECTED_RATE
SEGMENTATION_STEP_SAMPLES = 270
"""The segmentation model's frame step in samples, the stub's: its SincNet strides, 10 * 3 * 3 * 3."""


class StubModel:
    """The fake stack's model: one speaker per equal share of the audio, derived from its samples."""

    time_step_ns = frame_step_ns(SEGMENTATION_STEP_SAMPLES, EXPECTED_RATE)

    def diarize(
        self,
        samples: numpy.ndarray,
        hints: Mapping[str, int | None],
        exclusive: bool,  # noqa: ARG002 - its turns never overlap
        grouping: Mapping[str, float],  # noqa: ARG002 - it groups nothing
    ) -> tuple[Turns, dict[str, int]]:
        """Return `hints["num_speakers"]` (default 2) consecutive turns, none for empty audio, and no counts."""
        count = hints["num_speakers"] or 2
        seconds = samples.size / EXPECTED_RATE
        offset = hashlib.sha256(samples.astype(numpy.float32).tobytes()).digest()[0] % count
        step = seconds / count
        turns = [(f"SPEAKER_{(i + offset) % count:02d}", i * step, (i + 1) * step) for i in range(count) if step > 0]
        return turns, {}


class WindowVoices:
    """The pipeline's choice of the voices that form the speakers, with a share that can be set, and what it chose.

    The pipeline cuts a recording into windows and has a voice print for each voice in each. It calls this in place of
    its clustering's `filter_embeddings`, whose `min_active_ratio` it never gives.
    """

    def __init__(self, clustering: Any) -> None:  # noqa: ANN401 - a pyannote clustering
        """Stand in for `clustering.filter_embeddings`, at that method's own default share."""
        self._choose = clustering.filter_embeddings
        self.min_active_ratio = float(inspect.signature(self._choose).parameters["min_active_ratio"].default)
        self.counts: dict[str, int] = {}
        clustering.filter_embeddings = self

    def __call__(self, embeddings: numpy.ndarray, segmentations: Any = None) -> Any:  # noqa: ANN401 - the method's own
        """Return what the method does for `min_active_ratio`, and count the voices it had and those it left out."""
        chosen = self._choose(embeddings, segmentations=segmentations, min_active_ratio=self.min_active_ratio)
        heard = numpy.nansum(segmentations.data, axis=1) > 0
        self.counts = {WINDOW_VOICES: int(heard.sum())}
        heard[chosen[1], chosen[2]] = False
        self.counts[NOT_GROUPED] = int(heard.sum())
        return chosen


class Pipeline:
    """The pyannote.audio pipeline, loaded from the pinned commit of the model onto one device."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Build the pipeline; the token for a gated model is `HF_TOKEN`.

        Raises:
            ValueError: when the hub returns no pipeline for the model, or its grouping settings are not `GROUPING`.
            PrecisionMismatch: a network of the pipeline is not in `dtype`.
        """
        import torch  # noqa: PLC0415 - loads when the pipeline is built
        from pyannote.audio import Pipeline as Loaded  # noqa: PLC0415 - as above

        pipeline = Loaded.from_pretrained(
            str(model["id"]), revision=str(model["identity"]), token=os.environ.get("HF_TOKEN")
        )
        if pipeline is None:
            raise ValueError(f"no pipeline for model {model['id']}")
        self.pipeline = pipeline.to(torch.device(device))
        for network in (pipeline._segmentation.model, pipeline._embedding.model_):  # noqa: SLF001 - its two networks
            check_module(network, dtype, str(model["id"]))
        segmentation = pipeline._segmentation.model  # noqa: SLF001 - the pipeline's frames are its segmentation's
        step = segmentation.receptive_field_size(num_frames=2) - segmentation.receptive_field_size(num_frames=1)
        self.time_step_ns = frame_step_ns(step, int(segmentation.hparams.sample_rate))
        self.voices = WindowVoices(pipeline.clustering)
        own = {name: getattr(pipeline.clustering, its) for name, its in _CLUSTERING.items()}
        own["min_active_ratio"] = self.voices.min_active_ratio
        if own != GROUPING:
            raise ValueError(f"model {model['id']} has the grouping settings {own}, not the declared {GROUPING}")

    def diarize(
        self, samples: numpy.ndarray, hints: Mapping[str, int | None], exclusive: bool, grouping: Mapping[str, float]
    ) -> tuple[Turns, dict[str, int]]:
        """Return the turns of `samples` and the counts of voices, none without speech.

        The turns are the exclusive partition, or the overlapping view when `exclusive` is false.
        """
        import torch  # noqa: PLC0415 - loads when the pipeline is built

        self.pipeline.instantiate({"clustering": {its: grouping[name] for name, its in _CLUSTERING.items()}})
        self.voices.min_active_ratio, self.voices.counts = grouping["min_active_ratio"], {}
        given: dict[str, Any] = {key: value for key, value in hints.items() if value is not None}
        output = self.pipeline({"waveform": torch.from_numpy(samples[None, :]), "sample_rate": EXPECTED_RATE}, **given)
        annotation = output.exclusive_speaker_diarization if exclusive else output.speaker_diarization
        turns = [(str(label), float(s.start), float(s.end)) for s, _, label in annotation.itertracks(yield_label=True)]
        return turns, self.voices.counts


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or the pipeline."""

    model: Any  # noqa: ANN401 - a StubModel or a Pipeline


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "pyannote")
    if model is None:
        return State(StubModel())
    return State(Pipeline(model, str(init.get("device", "cpu")), str(init["dtype"])))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"turns": <intervals@3.0 wire form>}}` per item, or its typed fault.

    `params` holds the task's `num_speakers`, `min_speakers` and `max_speakers` and `backend_params` (`exclusive`
    and those of `GROUPING`). A result with speech has a note with the counts `WINDOW_VOICES` and `NOT_GROUPED`.

    Raises:
        ValueError: on an unknown backend param.
    """
    unknown = sorted(set(params.get("backend_params", {})) - set(_BACKEND_PARAMS))
    if unknown:
        raise ValueError(f"unknown backend params {unknown}; known: {list(_BACKEND_PARAMS)}")
    given = {"exclusive": True, **GROUPING, **params.get("backend_params", {})}
    grouping = {name: float(given[name]) for name in GROUPING}
    hints = {key: params.get(key) for key in _HINTS}
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = mono_samples(item, faults, EXPECTED_RATE, "pyannote", MIN_INPUT_NS)
            turns, counts = state.model.diarize(samples, hints, bool(given["exclusive"]), grouping)
            duration_ns = round(samples.size / EXPECTED_RATE * NS_PER_S)
            outputs = {"turns": intervals(turns, clock_id, duration_ns, state.model.time_step_ns)}
            notes = {"notes": [validation("pyannote", counts)]} if counts else {}
            results.append({"outputs": outputs, **notes})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
