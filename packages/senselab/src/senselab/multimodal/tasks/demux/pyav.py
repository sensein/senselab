"""Worker of backend `pyav` of `multimodal.demux`: one `audio@3.0` wire form per `video@1.0` item, or its typed fault.

`load` takes `{"stub": True}` for the stub engine or `{}` for PyAV. Imports are stdlib, numpy, `senselab_worker` and
`senselab.item_faults`; `av` loads when a container is first read.
"""

import hashlib
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, BinaryIO, TypeVar

import numpy
from senselab_worker import container
from senselab_worker.chunked import ChunkChecked
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.hashing import content_root
from senselab_worker.units import NS_PER_S

from senselab.item_faults import per_item

WORKER_MODULE = "senselab.multimodal.tasks.demux.pyav"
INIT_KEYS = frozenset({"stub", "device", "array_dir", "model"})
STUB_AMPLITUDE = 0.1
"""The standard deviation of the stub's noise, in full scale."""
STUB_SECONDS = 1
"""The seconds of audio the stub gives a video whose streams state no duration."""
T = TypeVar("T")


@dataclass(frozen=True)
class State:
    """A loaded backend: its engine, the stub or PyAV."""

    engine: Any  # noqa: ANN401 - a stub engine or PyAV's


@dataclass(frozen=True)
class Placed:
    """The samples of an audio stream, its rate, and its start after the container's start."""

    samples: numpy.ndarray
    sampling_rate: float
    offset_ns: int


def leading_samples(offset_ns: int, sampling_rate: float) -> int:
    """Return `offset_ns` as whole samples at `sampling_rate`, rounded half to even."""
    return round(Fraction(offset_ns) * Fraction(sampling_rate) / NS_PER_S)


def on_video_clock(placed: Placed) -> numpy.ndarray:
    """Return the samples with `leading_samples` of silence first, so sample 0 is the container's start."""
    pad = leading_samples(placed.offset_ns, placed.sampling_rate)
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


def _offset_ns(streams: Sequence[Mapping[str, Any]], chosen: Mapping[str, Any]) -> int:
    return int(chosen["start_ns"]) - min(int(s["start_ns"]) for s in streams)


class StubEngine:
    """The fake stack's engine: noise set by the file's content root and the stream, as long as the video."""

    def audio(self, video: Mapping[str, Any], stream: int | None) -> Placed:
        """Return the audio the stub gives `video`, from the streams its wire form states."""
        streams = video["streams"]
        chosen = choose_audio(streams, stream)
        rate = float(chosen["sampling_rate"])
        lengths = [s["duration_ns"] for s in streams if s["kind"] == "video" and s["duration_ns"] is not None]
        seconds = Fraction(max(lengths), NS_PER_S) if lengths else STUB_SECONDS
        key = f"{video['stamp']['content']}:{chosen['index']}".encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        shape = (int(chosen["channels"]), round(seconds * Fraction(rate)))
        noise = numpy.random.default_rng(seed).standard_normal(shape)
        samples = numpy.clip(noise * STUB_AMPLITUDE, -1.0, 1.0).astype(numpy.float32)
        return Placed(samples, rate, _offset_ns(streams, chosen))


@contextmanager
def _verified_file(video: Mapping[str, Any]) -> Iterator[ChunkChecked]:
    """Yield the video's file as a read that serves only chunks matching its stamp.

    Raises:
        ContentFault: if the file cannot be read, or differs from the stamp in size, mtime, inode or chunk list.
    """
    path, stamp = video["source"], video["stamp"]
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError as exc:
        raise ContentFault(f"{path} cannot be read: {exc.strerror or exc}") from exc
    try:
        st = os.fstat(fd)
        recorded = (stamp["size"], stamp["mtime_ns"], stamp["inode"])
        rooted = content_root(stamp["chunk_size"], stamp["chunks"]) == stamp["content"]
        if (st.st_size, st.st_mtime_ns, st.st_ino) != recorded or not rooted:
            raise ContentFault(f"{path} changed since it was opened")
        yield ChunkChecked(fd, stamp["size"], stamp["chunk_size"], stamp["chunks"], path)
    finally:
        os.close(fd)


def _through_checked(video: Mapping[str, Any], read: Callable[[BinaryIO], T]) -> T:
    """Return `read(file)` over the video's checked file; a chunk that differs is the fault, not the decoder's error."""
    with _verified_file(video) as checked:
        try:
            found = read(checked)  # type: ignore[arg-type]
        except Exception:
            if checked.stale is None:
                raise
            raise checked.stale from None
        if checked.stale is not None:
            raise checked.stale
    return found


class PyAvEngine:
    """PyAV over the container's own probe: stream choice and offsets are read from the file, not from the wire form."""

    def __init__(
        self,
        probe: Callable[[BinaryIO], list[dict[str, Any]]] = container.probe,
        decode: Callable[[BinaryIO, int], container.Decoded] = container.decode_audio,
    ) -> None:
        """Read streams with `probe` and samples with `decode`, PyAV's by default."""
        self._probe, self._decode = probe, decode

    def audio(self, video: Mapping[str, Any], stream: int | None) -> Placed:
        """Return the audio stream of the checked file `video` names.

        Raises:
            ContentFault: if the file differs from its stamp, has no such audio stream, or does not decode.
        """
        streams = _through_checked(video, self._probe)
        chosen = choose_audio(streams, stream)
        decoded = _through_checked(video, lambda file: self._decode(file, chosen["index"]))
        return Placed(decoded.samples, decoded.sampling_rate, _offset_ns(streams, chosen))


def load(init: Mapping[str, Any]) -> State:
    """Return the worker's state from `init`: the stub engine under `"stub": True`, else PyAV.

    Raises:
        ValueError: on an unknown key or a `model`.
    """
    unknown = sorted(init.keys() - INIT_KEYS)
    if unknown:
        raise ValueError(f"pyav init takes only {sorted(INIT_KEYS)}, got {unknown}")
    if init.get("model") is not None:
        raise ValueError(f"pyav loads no model, got {init['model']!r}")
    return State(StubEngine() if init.get("stub") else PyAvEngine())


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
