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
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.speaker_diarization.turns import Turns, frame_step_ns, intervals
from senselab.item_faults import init_model, mono_samples

WORKER_MODULE = "senselab.audio.tasks.speaker_diarization.sortformer"
MODEL_ID = "nvidia/diar_sortformer_4spk-v1"
NEMO_FILE = "diar_sortformer_4spk-v1.nemo"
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
_STUB_SPEAKERS = 2


def model_step_ns(subsampling: int, window_stride_s: float) -> int:
    """Return the model frame, `subsampling` mel hops of `window_stride_s` seconds, in ns."""
    return round(Fraction(subsampling) * Fraction(str(window_stride_s)) * NS_PER_S)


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

    def diarize(self, samples: numpy.ndarray) -> Turns:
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

        path = hf_hub_download(str(model["id"]), NEMO_FILE, revision=str(model["identity"]))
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

    def diarize(self, samples: numpy.ndarray) -> Turns:
        """Return the turns of `samples`: each speaker's activity, overlapping where speakers do."""
        [lines] = self.model.diarize(
            audio=[samples], sample_rate=EXPECTED_RATE, batch_size=1, num_workers=0, verbose=False
        )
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

    Raises:
        ValueError: on a backend param, or a speaker hint: the model takes neither.
    """
    if params.get("backend_params"):
        raise ValueError(f"unknown backend params {sorted(params['backend_params'])}; sortformer has none")
    given = [name for name in _HINTS if params.get(name) is not None]
    if given:
        raise ValueError(f"sortformer takes no speaker count, got {given[0]}")
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = mono_samples(item, faults, EXPECTED_RATE, "sortformer", MIN_INPUT_NS)
            turns = state.model.diarize(samples)
            duration_ns = round(samples.size / EXPECTED_RATE * NS_PER_S)
            results.append({"outputs": {"turns": intervals(turns, clock_id, duration_ns, state.model.time_step_ns)}})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
