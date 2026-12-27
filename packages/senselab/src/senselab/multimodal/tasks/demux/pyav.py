"""Worker of backend `pyav` of `multimodal.demux`: one `audio@3.0` wire form per `video@3.0` item, or its typed fault.

`load` takes `{"stub": True}` for the stub engine or `{}` for PyAV. A clip (a video with a span) is refused: its audio
is the crop of its source's. Imports are stdlib, numpy, `senselab_worker`, `senselab.item_faults` and
`senselab.multimodal.frames`; `av` loads when a container is first read.
"""

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, BinaryIO

import numpy
from senselab_worker import container
from senselab_worker.chunked import through_checked
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.units import NS_PER_S

from senselab.item_faults import absent, per_item
from senselab.multimodal.frames import check_init

WORKER_MODULE = "senselab.multimodal.tasks.demux.pyav"
STUB_AMPLITUDE = 0.1
"""The standard deviation of the stub's noise, in full scale."""
STUB_RATE = 8000.0
"""The sampling rate of the stub's audio, in Hz."""
STUB_SPAN = 8000
"""The stub's audio is one to this many samples, by the file's size, so items of a batch differ in length."""
CLIP = (
    "a clip has no audio of its own: demux its source video with `multimodal.demux`, then crop that audio with "
    "`signal.crop` by the clip's spans"
)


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


class NoAudioStream(ContentFault):
    """The video has no audio stream: its audio is `Absent` (`no-audio`), a result, not a failure of the call."""


NO_AUDIO = absent("no-audio")
"""The wire form of the audio of a video with no audio stream."""


def choose_audio(streams: Sequence[Mapping[str, Any]], stream: int | None) -> Mapping[str, Any]:
    """Return the audio stream `stream` names, or when None the first that has a decoder.

    Raises:
        NoAudioStream: if there is no audio stream and `stream` names none.
        MissingDecoder: if this build of FFmpeg decodes none, or not the one `stream` names.
        ContentFault: if `stream` is not the index of an audio stream.
    """
    audio = [s for s in streams if s["kind"] == "audio"]
    if not audio and stream is None:
        raise NoAudioStream("the video has no audio stream")
    if stream is None:
        return container.decodable(next((s for s in audio if s["codec"] is not None), audio[0]))
    found = [s for s in audio if s["index"] == stream]
    if not found:
        raise ContentFault(
            f"stream {stream} is not an audio stream; the audio streams are {[s['index'] for s in audio]}"
        )
    return container.decodable(found[0])


class StubEngine:
    """The fake stack's engine: mono noise set by the video's identity, as long as its file's size says."""

    def audio(self, video: Mapping[str, Any], stream: int | None) -> Placed:  # noqa: ARG002 - the stub has one stream
        """Return the audio the stub gives `video`, from its identity and its stamp alone."""
        seed = int.from_bytes(hashlib.sha256(str(video["identity"]).encode()).digest()[:8], "big")
        shape = (1, 1 + int(video["stamp"]["size"]) % STUB_SPAN)
        noise = numpy.random.default_rng(seed).standard_normal(shape)
        samples = numpy.clip(noise * STUB_AMPLITUDE, -1.0, 1.0).astype(numpy.float32)
        return Placed(samples, STUB_RATE, 0)


class PyAvEngine:
    """PyAV over the container itself: the streams and the first decoded timestamp come from the file."""

    def __init__(
        self,
        probe: Callable[[BinaryIO], list[dict[str, Any]]] = container.streams,
        decode: Callable[[BinaryIO, int], container.Decoded] = container.decode_audio,
        unknown: Callable[[BinaryIO], list[int]] = container.unknown_streams,
    ) -> None:
        """Read streams with `probe`, samples with `decode` and those of no known kind with `unknown`, PyAV's."""
        self._probe, self._decode, self._unknown = probe, decode, unknown

    def audio(self, video: Mapping[str, Any], stream: int | None) -> Placed:
        """Return the audio stream of the checked file `video` names.

        Raises:
            ContentFault: if the file differs from its stamp, has no such audio stream, or does not decode.
            MissingDecoder: if its sound has no decoder, or its only sound may be a stream of no known kind.
        """
        streams = through_checked(video, self._probe)
        try:
            chosen = choose_audio(streams, stream)
        except NoAudioStream:
            if unknown := through_checked(video, self._unknown):
                raise container.MissingDecoder(
                    f"FFmpeg does not know the kind of streams {unknown}, and the video has no other sound"
                ) from None
            raise
        start = int(chosen["start_ns"])
        decoded = through_checked(video, lambda file: self._decode(file, chosen["index"]))
        first = start if decoded.first_ns is None else decoded.first_ns
        return Placed(decoded.samples, decoded.sampling_rate, first - min(int(s["start_ns"]) for s in streams))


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
        if video.get("span") is not None:
            raise UnsupportedInput(CLIP)
        try:
            placed = state.engine.audio(video, params.get("stream"))
        except NoAudioStream:
            return {"audio": NO_AUDIO}
        return {"audio": audio_wire(on_video_clock(placed), placed.sampling_rate, video["anchor"])}

    return per_item(items, injected(params), audio, ("audio",))
