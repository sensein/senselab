"""Worker of backend `knn-vc` of `audio.convert_voice`: kNN voice conversion, one source and its references per item.

`load` takes the pinned vocoder in `init["model"]` and the pinned WavLM in `init["companions"]` (or `"stub": True`
for the stub model); `handle` answers one `audio@5.0` wire form per item, in the source's rate, length and clock, or
one typed fault. Every input is mono at `EXPECTED_RATE`. Each WavLM feature of the source is replaced by the mean of
its nearest features in the references, and the vocoder makes sound of them. A recording longer than one window is
run in windows, each with context on both sides, so the memory of a pass does not grow with it. `torch` loads when
the model is built.
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.audio_io import READER
from senselab_worker.fake import FakeFaults, injected
from senselab_worker.faults import ContentFault
from senselab_worker.precision import EXACT, check_module, computing
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.voice_conversion import networks
from senselab.audio.tasks.voice_conversion.settings import packaged
from senselab.item_faults import in_seconds, init_companion, mono_check, raise_injected, wire_audio
from senselab.url_files import staged
from senselab.url_weights import url_weights

WORKER_MODULE = "senselab.audio.tasks.voice_conversion.knn_vc"
ENCODER = "encoder"
"""The companion under both vocoders: WavLM-Large."""
EXPECTED_RATE = 16_000
FRAME_SAMPLES: Final = math.prod(networks.UPSAMPLE_RATES)
"""The samples from one feature frame to the next."""
FRAME_WIDTH: Final = 400  # invariant: the receptive field of WavLM's convolutions, the samples one frame reads
MIN_INPUT_NS = FRAME_WIDTH * NS_PER_S // EXPECTED_RATE
BACKEND_PARAMS = ("neighbours",)
_INIT_KEYS = frozenset({"stub", "model", "companions", "device", "dtype", "array_dir"})


def audio_like(wire: Mapping[str, Any], samples: numpy.ndarray) -> dict[str, Any]:
    """Return the `audio@5.0` wire form of `samples` `(n,)`, in the channel, rate and clock of `wire`."""
    group = wire["groups"]["audio"]
    data = numpy.asarray(samples, dtype=numpy.float32)[None, :]
    held = {"channels": group["channels"], "sampling_rate": group["sampling_rate"], "data": data}
    return {"format": "audio@5.0", "groups": {"audio": held}, "anchor": wire["anchor"]}


def as_wire(value: Any) -> Mapping[str, Any]:  # noqa: ANN401 - a wire form or a recording
    """Return the `audio@5.0` wire form of `value`, a wire form or a recording read with the runtime's reader."""
    return value if isinstance(value, Mapping) else wire_form(value, READER)


def frames_of(samples: int) -> int:
    """Return the feature frames WavLM gives of `samples` samples."""
    return max(0, (samples - FRAME_WIDTH) // FRAME_SAMPLES + 1)


def windows(frames: int, core: int, context: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield `(start, stop, first, last)` for each window of `frames` frames.

    `[start, stop)` are the window's own frames, at most `core`, which partition the recording; `[first, last)` adds
    at most `context` frames on each side.
    """
    for start in range(0, frames, core):
        stop = min(frames, start + core)
        yield start, stop, max(0, start - context), min(frames, stop + context)


def reference_samples(item: dict[str, Any], max_reference_s: int) -> list[numpy.ndarray]:
    """Return the mono float32 samples of each reference of the item.

    Raises:
        ContentFault: there is no reference, one is not mono at `EXPECTED_RATE` or is too short for one frame, or
            they are longer than `max_reference_s` in all.
    """
    references = item["inputs"].get("references")
    if not isinstance(references, list) or not references:
        raise ContentFault("knn-vc needs at least one reference recording of the target voice")
    found = []
    for number, reference in enumerate(references):
        samples = mono_check(*wire_audio(as_wire(reference)), EXPECTED_RATE, "knn-vc")[0]
        if frames_of(samples.size) < 1:
            raise ContentFault(
                f"knn-vc needs at least {in_seconds(MIN_INPUT_NS)} of each reference, "
                f"reference {number} has {in_seconds(samples.size * NS_PER_S / EXPECTED_RATE)}"
            )
        found.append(samples)
    total = sum(samples.size for samples in found)
    if total > max_reference_s * EXPECTED_RATE:
        raise ContentFault(
            f"knn-vc takes at most {max_reference_s} s of references in all, got "
            f"{in_seconds(total * NS_PER_S / EXPECTED_RATE)}; give fewer or shorter reference recordings"
        )
    return found


def check_matches(references: Sequence[numpy.ndarray], neighbours: int) -> None:
    """Refuse references that give fewer frames than the neighbour count in all.

    Raises:
        ContentFault: they give too few frames.
    """
    held = sum(frames_of(samples.size) for samples in references)
    if held < neighbours:
        raise ContentFault(
            f"knn-vc needs at least {neighbours} frames of references for {neighbours} neighbours, got {held} "
            f"(one frame each {in_seconds(FRAME_SAMPLES * NS_PER_S / EXPECTED_RATE)}); give longer references"
        )


class StubModel:
    """The fake stack's model: the source averaged with the first reference where they overlap."""

    def convert(self, source: numpy.ndarray, references: Sequence[numpy.ndarray], neighbours: int) -> numpy.ndarray:  # noqa: ARG002 - the stub takes the count as the real model does
        """Return `source` averaged with `references[0]` over their overlap, as float32."""
        out = source.astype(numpy.float32).copy()
        overlap = min(source.size, references[0].size)
        out[:overlap] = (source[:overlap] + references[0][:overlap]) * numpy.float32(0.5)
        return out


class KnnVc:
    """The pinned WavLM and vocoder on one device, converting one source at a time."""

    def __init__(self, encoder: Any, vocoder: Any, device: str, core: int, context: int) -> None:  # noqa: ANN401, PLR0913 - two torch modules, where they run, and the window
        """Hold the networks on `device`; `core` and `context` are the frames of a window."""
        self.encoder, self.vocoder = encoder.to(device), vocoder.to(device)
        self.device, self.core, self.context = device, core, context

    @classmethod
    def pinned(cls, model: Mapping[str, Any], encoder: Mapping[str, str], device: str, dtype: str) -> "KnnVc":
        """Return the networks of the vocoder `model` and the WavLM `encoder`, each a URL pinned by its sha256.

        Raises:
            ValueError: a URL serves another content.
            PrecisionMismatch: a checkpoint's weights are not in `dtype`.
        """
        built = (
            networks.encoder(staged(str(encoder["id"]), str(encoder["identity"]))),
            networks.vocoder(staged(str(model["id"]), str(model["identity"]))),
        )
        for network, held in zip(built, (encoder, model), strict=True):
            check_module(network, dtype, str(held["id"]))
        settings = packaged()
        per_second = EXPECTED_RATE // FRAME_SAMPLES
        return cls(*built, device, settings["window_s"] * per_second, settings["context_s"] * per_second)

    def _features(self, samples: numpy.ndarray, first: int, last: int) -> Any:  # noqa: ANN401 - a torch tensor
        """Return the features `(last - first, FEATURES)` of the frames `[first, last)` of `samples`."""
        import torch  # noqa: PLC0415 - loads when the model is built

        piece = samples[first * FRAME_SAMPLES : (last - 1) * FRAME_SAMPLES + FRAME_WIDTH]
        return self.encoder(torch.from_numpy(piece.copy())[None].to(self.device)).last_hidden_state[0]

    def convert(self, source: numpy.ndarray, references: Sequence[numpy.ndarray], neighbours: int) -> numpy.ndarray:
        """Return `source` in the voice of `references`, as many float32 samples as `source` has."""
        import torch  # noqa: PLC0415 - loads when the model is built

        with computing(EXACT), torch.inference_mode():
            pool = torch.cat(
                [
                    self._features(samples, first, last)[start - first : stop - first]
                    for samples in references
                    for start, stop, first, last in windows(frames_of(samples.size), self.core, self.context)
                ]
            )
            directions = torch.nn.functional.normalize(pool, dim=-1)
            frames = math.ceil(source.size / FRAME_SAMPLES)
            padded = numpy.zeros((frames - 1) * FRAME_SAMPLES + FRAME_WIDTH, dtype=numpy.float32)
            padded[: source.size] = source
            pieces = []
            for start, stop, first, last in windows(frames, self.core, self.context):
                queries = torch.nn.functional.normalize(self._features(padded, first, last), dim=-1)
                nearest = (queries @ directions.T).topk(neighbours, dim=-1).indices
                sound = self.vocoder(pool[nearest].mean(dim=1))
                pieces.append(sound[(start - first) * FRAME_SAMPLES : (stop - first) * FRAME_SAMPLES].cpu())
        return torch.cat(pieces).numpy()[: source.size].astype(numpy.float32)


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or the pinned networks."""

    model: Any  # noqa: ANN401 - a StubModel or a KnnVc


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` and the companion `ENCODER`, each a file at a URL pinned by its sha256, `device` and `dtype`,
    or `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a file that is not pinned, or both `stub` and `model`.
        PrecisionMismatch: as `check_module`.
    """
    if unknown := sorted(init.keys() - _INIT_KEYS):
        raise ValueError(f"knn-vc init takes only {sorted(_INIT_KEYS)}, got {unknown}")
    if init.get("stub") and init.get("model") is None:
        return State(StubModel())
    model = url_weights(init, "knn-vc")
    encoder = init_companion(init, ENCODER, "knn-vc")
    return State(KnnVc.pinned(model, encoder, str(init.get("device", "cpu")), str(init["dtype"])))


def _converted(state: State, item: dict[str, Any], faults: FakeFaults, neighbours: int) -> dict[str, Any]:
    raise_injected(item["id"], faults)
    wire = as_wire(item["inputs"]["source"])
    source = mono_check(*wire_audio(wire), EXPECTED_RATE, "knn-vc", MIN_INPUT_NS)[0]
    references = reference_samples(item, packaged()["max_reference_s"])
    check_matches(references, neighbours)
    return {"converted": audio_like(wire, state.model.convert(source, references, neighbours))}


def state_bytes(state: State) -> int:
    """Return the bytes of the parameters of both networks, 0 for the stub."""
    networks_held = [getattr(state.model, name, None) for name in ("encoder", "vocoder")]
    return sum(p.numel() * p.element_size() for held in networks_held if held is not None for p in held.parameters())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"converted": <audio@5.0 wire form>}}` per item, or its typed fault.

    `params` holds `backend_params` (`neighbours`); the host sends every one with its default filled.

    Raises:
        ValueError: on a backend param that is unknown or invalid.
    """
    given = {"neighbours": packaged()["neighbours"]} | params.get("backend_params", {})
    if unknown := sorted(set(given) - set(BACKEND_PARAMS)):
        raise ValueError(f"unknown backend params {unknown}; known: {list(BACKEND_PARAMS)}")
    neighbours = given["neighbours"]
    if isinstance(neighbours, bool) or not isinstance(neighbours, int) or neighbours < 1:
        raise ValueError(f"neighbours is an integer of at least 1, got {neighbours!r}")
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            results.append({"outputs": _converted(state, item, faults, neighbours)})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
