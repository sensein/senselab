"""Worker of backend `sortformer` of `audio.diarize`: NVIDIA Sortformer in NeMo, one turn table per item.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`intervals@3.0` wire form of speaker turns, or one typed fault, per item. Imports are stdlib, numpy and
`senselab_worker`; `huggingface_hub`, `torch` and NeMo load when the model is built.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.notes import validation
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.speaker_diarization.turns import Turns, frame_step_ns, intervals
from senselab.item_faults import init_model, mono_samples

WORKER_MODULE = "senselab.audio.tasks.speaker_diarization.sortformer"
MODEL_ID = "nvidia/diar_sortformer_4spk-v1"
STREAMING_MODEL_ID = "nvidia/diar_streaming_sortformer_4spk-v2"
EXPECTED_RATE = 16_000
MEL_HOP_SAMPLES = 160
"""The model's mel hop in samples, 10 ms at `EXPECTED_RATE`: its `preprocessor.window_stride`."""
SUBSAMPLING = 8
"""Mel frames per model frame: its `encoder.subsampling_factor`."""
FRAME_STEP_NS = frame_step_ns(SUBSAMPLING * MEL_HOP_SAMPLES, EXPECTED_RATE)
MIN_MEL_FRAMES = 2
"""The fewest feature frames the model takes: its per-feature normaliser refuses one, which has no spread."""
MIN_INPUT_NS = MIN_MEL_FRAMES * MEL_HOP_SAMPLES * NS_PER_S // EXPECTED_RATE
"""The shortest audio, in ns, with `MIN_MEL_FRAMES` feature frames: the model counts `samples // MEL_HOP_SAMPLES`."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})
_HINTS = ("num_speakers", "min_speakers", "max_speakers")
THRESHOLDS = {"onset": 0.5, "offset": 0.5}
"""The settings of a turn's start and end, and NeMo's own values for them."""
STREAMING_SETTINGS = ("chunk_len", "chunk_right_context", "fifo_len", "spkcache_update_period", "spkcache_len")
"""The settings of a model that reads a recording chunk by chunk, in model frames."""
STREAMING = {
    "chunk_len": 340,
    "chunk_right_context": 40,
    "fifo_len": 40,
    "spkcache_update_period": 300,
    "spkcache_len": 188,
}
"""Their defaults: the model card's "very high latency" configuration, for recorded files."""
SETTINGS_NOT_USED = "streaming_settings_not_used"
"""The count of streaming settings changed from their defaults for a model that reads a recording whole."""
PERIOD_NOT_USED = "update_period_not_used"
"""The count, 1, of a `spkcache_update_period` outside `update_periods`, which acts as the nearer end."""
MAX_SPEAKERS = 4
"""The most speakers the model can tell apart."""
AT_SPEAKER_LIMIT = "at_speaker_limit"
"""The count, 1, of a recording in which the model found `MAX_SPEAKERS`, so there may be more."""
_STUB_SPEAKERS = 2


def model_step_ns(subsampling: int, window_stride_s: float) -> int:
    """Return the model frame, `subsampling` mel hops of `window_stride_s` seconds, in ns."""
    return round(Fraction(subsampling) * Fraction(str(window_stride_s)) * NS_PER_S)


def update_periods(chunk_len: int, fifo_len: int) -> tuple[int, int]:
    """Return the least and greatest `spkcache_update_period` that differ in effect."""
    greatest = (fifo_len // chunk_len + 1) * chunk_len
    return greatest - fifo_len, greatest


def _unused(streaming_mode: bool, streaming: Mapping[str, int]) -> dict[str, int]:
    """Return the counts of the given `streaming` settings that the model does not use."""
    if not streaming_mode:
        changed = sum(value != STREAMING[name] for name, value in streaming.items())
        return {SETTINGS_NOT_USED: changed} if changed else {}
    given = {**STREAMING, **streaming}
    least, greatest = update_periods(given["chunk_len"], given["fifo_len"])
    return {} if least <= given["spkcache_update_period"] <= greatest else {PERIOD_NOT_USED: 1}


def nemo_file(model_id: str) -> str:
    """Return the name of the `.nemo` file of the hub model `model_id`: its repository's name."""
    return f"{model_id.partition('/')[2]}.nemo"


def turns_from_lines(lines: Sequence[str]) -> Turns:
    """Return the turns of the model's lines, each `start end speaker` with the times in seconds.

    Raises:
        ValueError: a line that does not hold a start, an end and a speaker.
    """
    turns: Turns = []
    for line in lines:
        parts = line.split()
        try:
            start, end, speaker = parts
            turns.append((speaker, float(start), float(end)))
        except ValueError as err:
            raise ValueError(f"model line {line!r} is not `start end speaker`") from err
    return turns


class StubModel:
    """The fake stack's model: `_STUB_SPEAKERS` consecutive turns over the audio, from its samples."""

    time_step_ns = FRAME_STEP_NS
    streaming_mode = False

    def diarize(
        self,
        samples: numpy.ndarray,
        thresholds: Mapping[str, float],  # noqa: ARG002 - it has none
        streaming: Mapping[str, int],  # noqa: ARG002 - as above
    ) -> Turns:
        """Return one turn per speaker over equal shares of `samples`, none for empty audio."""
        seconds = samples.size / EXPECTED_RATE
        offset = hashlib.sha256(samples.astype(numpy.float32).tobytes()).digest()[0] % _STUB_SPEAKERS
        step = seconds / _STUB_SPEAKERS
        return [
            (f"speaker_{(i + offset) % _STUB_SPEAKERS}", i * step, (i + 1) * step)
            for i in range(_STUB_SPEAKERS)
            if step > 0
        ]


class Model:
    """Sortformer, restored from the `.nemo` file of the pinned commit of the model onto one device."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Fetch the file at the model's commit and restore it.

        Raises:
            ValueError: when the restored model's frame is not `FRAME_STEP_NS`.
        """
        import torch  # noqa: PLC0415 - loads when the model is built
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - as above
        from nemo.collections.asr.models import SortformerEncLabelModel  # noqa: PLC0415 - as above

        path = hf_hub_download(str(model["id"]), nemo_file(str(model["id"])), revision=str(model["identity"]))
        loaded = SortformerEncLabelModel.restore_from(restore_path=path, map_location=torch.device(device)).eval()
        check_module(loaded, dtype, str(model["id"]))
        step = model_step_ns(int(loaded._cfg.encoder.subsampling_factor), float(loaded._cfg.preprocessor.window_stride))  # noqa: SLF001
        if step != FRAME_STEP_NS:
            raise ValueError(f"the model's frame is {step} ns, not the declared {FRAME_STEP_NS} ns")
        least = -(-MIN_INPUT_NS * EXPECTED_RATE // NS_PER_S)
        frames = [int(loaded.preprocessor.featurizer.get_seq_len(torch.tensor([n]))) for n in (least - 1, least)]
        if frames != [MIN_MEL_FRAMES - 1, MIN_MEL_FRAMES]:
            raise ValueError(f"the model has {frames} feature frames at the declared minimum less one sample and at it")
        self.model = loaded
        self.time_step_ns = step

    @property
    def streaming_mode(self) -> bool:
        """Whether the restored model reads a recording chunk by chunk."""
        return bool(self.model.streaming_mode)

    def diarize(self, samples: numpy.ndarray, thresholds: Mapping[str, float], streaming: Mapping[str, int]) -> Turns:
        """Return the turns of `samples`: each speaker's activity, overlapping where speakers do.

        A streaming model reads them with `streaming`, its `STREAMING_SETTINGS`; another takes no notice of them.

        Raises:
            ValueError: a streaming model, and a setting is missing or one NeMo refuses.
        """
        if self.streaming_mode:
            missing = [name for name in STREAMING_SETTINGS if name not in streaming]
            if missing:
                raise ValueError(f"the streaming model needs `backend_params` {missing}")
            modules = self.model.sortformer_modules
            for name in STREAMING_SETTINGS:
                setattr(modules, name, streaming[name])
            modules._check_streaming_parameters()  # noqa: SLF001 - as the model's card does after setting them
        from nemo.collections.asr.parts.mixins.diarization import DiarizeConfig  # noqa: PLC0415 - loads with the model
        from nemo.collections.asr.parts.utils.vad_utils import load_postprocessing_from_yaml  # noqa: PLC0415 - as above

        steps = load_postprocessing_from_yaml(None)
        steps.onset, steps.offset = thresholds["onset"], thresholds["offset"]
        config = DiarizeConfig(
            sample_rate=EXPECTED_RATE, batch_size=1, num_workers=0, verbose=False, postprocessing_params=steps
        )
        [lines] = self.model.diarize(audio=[samples], override_config=config)
        return turns_from_lines(lines)


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or the restored one."""

    model: Any  # noqa: ANN401 - a StubModel or a Model


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "sortformer")
    if model is None:
        return State(StubModel())
    return State(Model(model, str(init.get("device", "cpu")), str(init["dtype"])))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"turns": <intervals@3.0 wire form>}}` per item, or its typed fault.

    `params` holds `backend_params`, those of `THRESHOLDS` and `STREAMING_SETTINGS`. A result's note counts
    `AT_SPEAKER_LIMIT` when it has `MAX_SPEAKERS`, and `SETTINGS_NOT_USED` or `PERIOD_NOT_USED`.

    Raises:
        ValueError: on an unknown backend param, or a speaker hint: the model takes none.
    """
    known = [*THRESHOLDS, *STREAMING_SETTINGS]
    given_params = params.get("backend_params", {})
    unknown = sorted(set(given_params) - set(known))
    if unknown:
        raise ValueError(f"unknown backend params {unknown}; known: {known}")
    thresholds = {name: float(given_params.get(name, default)) for name, default in THRESHOLDS.items()}
    streaming = {name: int(given_params[name]) for name in STREAMING_SETTINGS if name in given_params}
    given = [name for name in _HINTS if params.get(name) is not None]
    if given:
        raise ValueError(f"sortformer takes no speaker count, got {given[0]}")
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = mono_samples(item, faults, EXPECTED_RATE, "sortformer", MIN_INPUT_NS)
            turns = state.model.diarize(samples, thresholds, streaming)
            duration_ns = round(samples.size / EXPECTED_RATE * NS_PER_S)
            result: dict[str, Any] = {
                "outputs": {"turns": intervals(turns, clock_id, duration_ns, state.model.time_step_ns)}
            }
            counts = _unused(state.model.streaming_mode, streaming)
            if len({label for label, _, _ in turns}) >= MAX_SPEAKERS:
                counts[AT_SPEAKER_LIMIT] = 1
            if counts:
                result["notes"] = [validation("sortformer", counts)]
            results.append(result)
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
