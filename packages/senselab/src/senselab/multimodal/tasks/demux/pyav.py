"""Worker of backend `pyav` of `multimodal.demux`: one `audio@3.0` wire form per `video@3.0` item, or its typed fault.

`load` takes `{"stub": True}` for the stub engine or `{}` for PyAV. A clip's audio is decoded from its packets
(`frames.audio_window`) and is the whole stream's audio in its span, on the clip's clock. Imports are stdlib, numpy,
`senselab_worker`, `senselab.item_faults` and `senselab.multimodal.frames`; `av` loads when a container is first read.
"""

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, BinaryIO

import numpy
from senselab_worker import container
from senselab_worker.chunked import through_checked
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.item_faults import per_item
from senselab.multimodal.frames import TIME_GRID_NS, check_init, clip_packets, on_grid

WORKER_MODULE = "senselab.multimodal.tasks.demux.pyav"
STUB_AMPLITUDE = 0.1
"""The standard deviation of the stub's noise, in full scale."""
STUB_RATE = 8000.0
"""The sampling rate of the stub's audio, in Hz."""
STUB_SPAN = 8000
"""The stub's audio is one to this many samples, by the file's size or a clip's length, so a batch's items differ."""


@dataclass(frozen=True)
class State:
    """A loaded backend: its engine, the stub or PyAV."""

    engine: Any  # noqa: ANN401 - a stub engine or PyAV's


@dataclass(frozen=True)
class Placed:
    """The samples of an audio stream, its rate, and its start after the container's start (negative: before it)."""

    samples: numpy.ndarray
    sampling_rate: float
    offset_ns: int


def leading_samples(offset_ns: int, sampling_rate: float) -> int:
    """Return `offset_ns` as whole samples at `sampling_rate`, rounded half to even."""
    return round(Fraction(offset_ns) * Fraction(sampling_rate) / NS_PER_S)


def on_video_clock(placed: Placed) -> numpy.ndarray:
    """Return the samples from the container's start: `leading_samples` of silence first, or as many dropped."""
    pad = leading_samples(placed.offset_ns, placed.sampling_rate)
    if pad < 0:
        return placed.samples[:, -pad:]
    channels = placed.samples.shape[0]
    return numpy.concatenate([numpy.zeros((channels, pad), dtype=numpy.float32), placed.samples], axis=1)


def choose_audio(streams: Sequence[Mapping[str, Any]], stream: int | None) -> Mapping[str, Any]:
    """Return the audio stream `stream` names, or the first when None.

    Raises:
        ContentFault: if there is no audio stream, or `stream` is not the index of one.
    """
    audio = [s for s in streams if s["kind"] == "audio"]
    if not audio:
        raise ContentFault("the video has no audio stream")
    if stream is None:
        return audio[0]
    found = [s for s in audio if s["index"] == stream]
    if not found:
        raise ContentFault(
            f"stream {stream} is not an audio stream; the audio streams are {[s['index'] for s in audio]}"
        )
    return found[0]


def _span(video: Mapping[str, Any]) -> tuple[int, int] | None:
    span = video.get("span")
    return None if span is None else (int(span["start_ns"]), int(span["end_ns"]))


class StubEngine:
    """The fake stack's engine: mono noise set by the video's identity, as long as its file's size or a clip's says."""

    def audio(self, video: Mapping[str, Any], stream: int | None) -> Placed:  # noqa: ARG002 - the stub has one stream
        """Return the audio the stub gives `video`, from its identity and its stamp or span alone."""
        span = _span(video)
        length = int(video["stamp"]["size"]) if span is None else (on_grid(span[1]) - on_grid(span[0])) // TIME_GRID_NS
        seed = int.from_bytes(hashlib.sha256(str(video["identity"]).encode()).digest()[:8], "big")
        shape = (1, 1 + length % STUB_SPAN)
        noise = numpy.random.default_rng(seed).standard_normal(shape)
        samples = numpy.clip(noise * STUB_AMPLITUDE, -1.0, 1.0).astype(numpy.float32)
        return Placed(samples, STUB_RATE, 0)


class PyAvEngine:
    """PyAV over the container's own probe: the streams and the first decoded timestamp come from the file."""

    def __init__(
        self,
        probe: Callable[[BinaryIO], list[dict[str, Any]]] = container.probe,
        decode: Callable[[BinaryIO, int, int | None, container.Packets | None], container.Decoded] = (
            container.decode_audio
        ),
        lattice: Callable[[BinaryIO, int], container.Lattice] = container.frame_lattice,
    ) -> None:
        """Read streams with `probe`, samples with `decode` and a stream's frame lattice with `lattice`, PyAV's."""
        self._probe, self._decode, self._lattice = probe, decode, lattice

    def audio(self, video: Mapping[str, Any], stream: int | None) -> Placed:
        """Return the audio stream of the checked file `video` names, or the packets of a clip's span of it.

        Raises:
            ContentFault: if the file differs from its stamp, has no such audio stream, or does not decode.
        """
        streams = through_checked(video, self._probe)
        chosen = choose_audio(streams, stream)
        origin = min(int(s["start_ns"]) for s in streams)
        span = _span(video)
        if span is None:
            start = int(chosen["start_ns"])
            decoded = through_checked(video, lambda file: self._decode(file, chosen["index"], start, None))
            first = start if decoded.first_ns is None else decoded.first_ns
            return Placed(decoded.samples, decoded.sampling_rate, first - origin)

        def picked(opened: Any, audio: Any) -> Any:  # noqa: ANN401 - av objects
            return (packet for _, packet in clip_packets(opened, audio, span, origin))

        lattice = through_checked(video, lambda file: self._lattice(file, chosen["index"]))
        decoded = through_checked(video, lambda file: self._decode(file, chosen["index"], None, picked))
        return Placed(in_span(decoded, lattice, origin, span), decoded.sampling_rate, 0)


def in_span(
    decoded: container.Decoded, lattice: container.Lattice, origin_ns: int, span: tuple[int, int]
) -> numpy.ndarray:
    """Return the samples of a clip's decode that the whole stream's audio, on the video's clock, holds in `span`.

    The span is taken on the grid, as the clip's clock and identity take it, so clips of one root give one audio.
    The stream's samples are numbered from the container's start as `on_video_clock` numbers them from its first
    frame. The decode's first sample is placed by its frame's time: as it is, where the time base resolves a sample, and
    else on the frame boundary nearest it (`lattice`: the first frame, then every frame size), which a coarse time base
    like Matroska's millisecond cannot give; a fresh decoder has dropped the codec's delay from it. The pre-roll before
    the span is dropped.

    Raises:
        ContentFault: if the decode carries no time or starts after the span's start.
    """
    rate = Fraction(decoded.sampling_rate)
    if decoded.first_ns is None or decoded.first_ns - origin_ns > on_grid(span[0]):
        raise ContentFault(f"the clip's audio does not decode from before the span's start, {span[0]} ns")
    at = Fraction(decoded.first_ns - lattice.first_ns) * rate / NS_PER_S
    if lattice.tick_ns * rate <= NS_PER_S or at * 2 < lattice.first_samples:
        index = round(at)
    else:
        index = lattice.first_samples + round((at - lattice.first_samples) / lattice.samples) * lattice.samples
    base = leading_samples(lattice.first_ns - origin_ns, decoded.sampling_rate) + index + lattice.delay
    first, stop = (math.ceil(Fraction(on_grid(t)) * rate / NS_PER_S) - base for t in span)
    return decoded.samples[:, first:stop]


def load(init: Mapping[str, Any]) -> State:
    """Return the worker's state from `init`: the stub engine under `"stub": True`, else PyAV.

    Raises:
        ValueError: on an unknown key or a `model`.
    """
    return State(StubEngine() if check_init(init) else PyAvEngine())


def audio_wire(samples: numpy.ndarray, sampling_rate: float, anchor: Mapping[str, Any]) -> dict[str, Any]:
    """Return the `audio@3.0` wire form of `samples` `(channels, n)` at `sampling_rate` on `anchor`'s clock."""
    channels = [
        {"name": f"ch{i}", "type": "audio", "units": "FS", "placement": None, "reference": None}
        for i in range(samples.shape[0])
    ]
    held = {"channels": channels, "sampling_rate": float(sampling_rate), "data": samples.astype(numpy.float32)}
    return {"format": "audio@3.0", "groups": {"audio": held}, "anchor": dict(anchor)}


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"audio": <audio@3.0 wire form>}}` per item, or its typed fault.

    `params` holds the task's `stream`; the backend takes no other param.

    Raises:
        ValueError: on a backend param.
    """
    if params.get("backend_params"):
        raise ValueError(f"pyav takes no backend params, got {sorted(params['backend_params'])}")

    def audio(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        placed = state.engine.audio(video, params.get("stream"))
        return {"audio": audio_wire(on_video_clock(placed), placed.sampling_rate, video["anchor"])}

    return per_item(items, injected(params), audio)
