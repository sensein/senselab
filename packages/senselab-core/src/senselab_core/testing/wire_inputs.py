"""The wire value of each input port type that the contract cases send: `WIRE_INPUTS`, by item id and port."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy
from senselab_worker.digest import identity_digest, npy_digest
from senselab_worker.units import NS_PER_S

from senselab_core.kernel.results import (
    Embedding,
    EmbeddingRows,
    Events,
    Intervals,
    TextSpans,
    Transcript,
    TranscriptNode,
    Trials,
)
from senselab_core.kernel.signals import ChannelInfo, IrregularGroup, PlainText, Recording, RegularRecording
from senselab_core.kernel.time import Span, TimeAnchor
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.testing.synth_video import AVI_FPS, contract_frames, contract_video

AUDIO_RATE = 16_000
"""The sampling rate of the contract audio."""

AUDIO_FRAMES = 1_600
"""The length of the contract audio, 100 ms: above the declared minimum of every audio backend."""


NOISE_LAG_SAMPLES = 100
"""The most samples one contract series of `_noise` lags another: under `signal.synchronize`'s probe range."""


def _tone(item: str, port: str, frames: int) -> numpy.ndarray:
    """Return `frames` samples of a tone, its phase set by the item and port."""
    phase = int(identity_digest("contract-probe@1", [item, port])[:8], 16) % 1000
    return numpy.sin(2.0 * numpy.pi * (numpy.arange(frames) + phase) / 40.0).astype(numpy.float32)


def _noise(item: str, port: str, frames: int) -> numpy.ndarray:
    """Return `frames` samples of white noise, started up to `NOISE_LAG_SAMPLES` samples late.

    Series of it differ only by that lag, and noise matches itself at one lag only, so a pair is synchronisable.
    """
    lag = digits(item, port) % NOISE_LAG_SAMPLES
    samples = numpy.random.default_rng(0).standard_normal(frames + NOISE_LAG_SAMPLES)
    return samples.astype(numpy.float32)[lag : lag + frames]


def _group(samples: numpy.ndarray) -> dict[str, Any]:
    """Return the wire form of a one-channel regular group of `samples` at `AUDIO_RATE`."""
    return {
        "format": "regular-group@3.0",
        "channels": [{"name": "ch0", "type": "audio", "units": "FS", "placement": None, "reference": None}],
        "sampling_rate": float(AUDIO_RATE),
        "data": numpy.asarray(samples, dtype=numpy.float32)[None, :],
        "source": None,
        "source_stamp": None,
        "decoded": None,
    }


def _regular_series(item: str, port: str, frames: int = AUDIO_RATE) -> dict[str, Any]:
    """Return the wire form of a one-channel regular group of `frames` samples of `_noise`, in g: a second at 16 kHz."""
    group = _group(_noise(item, port, frames))
    return {**group, "channels": [{**group["channels"][0], "name": "x", "type": "accel", "units": "g"}]}


def wire_audio(item: str, port: str, frames: int = AUDIO_FRAMES) -> dict[str, Any]:
    """Return the wire form of mono audio of `frames` samples of `_tone`, anchored on its identity."""
    return wire_audio_of(_tone(item, port, frames))


def wire_audio_of(samples: numpy.ndarray) -> dict[str, Any]:
    """Return the wire form of mono audio of `samples` at `AUDIO_RATE`, anchored on its identity."""
    group = {k: v for k, v in _group(samples).items() if k != "format"}
    data = group["data"]
    fields = {"npy": npy_digest("npy@1", data), "sampling_rate": float(AUDIO_RATE), "channels": group["channels"]}
    identity = "content:" + identity_digest("audio@4", fields)
    return {
        "format": "audio@5.0",
        "groups": {"audio": group},
        "anchor": {"clock_id": identity, "absolute_start_ns": None},
        "identity": identity,
    }


def _text(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of a short text naming a person and a phone number, its digits set by the item and port."""
    digits = int(identity_digest("contract-probe@1", [item, port])[:4], 16) % 10_000  # invariant: four phone digits
    return PlainText(content=f"Maria Lopez called {port} from 617-555-{digits:04d} about item {item}.").model_dump()


def _video(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of a synthetic video whose length and pattern are set by the item and port."""
    return contract_video(item, port, digits(item, port))


_DIGIT_VALUES = 16**4  # `digits` is four hex digits: 0 .. _DIGIT_VALUES - 1


def digits(item: str, port: str) -> int:
    """Return a number of an item and port, under `_DIGIT_VALUES`."""
    return int(identity_digest("contract-probe@1", [item, port])[:4], 16)


def video_frames(item: str, port: str) -> int:
    """Return the frame count of the contract video of `item` on `port`."""
    return contract_frames(digits(item, port))


def recording_audio(inputs: dict[str, Any], types: Mapping[str, str], item: str) -> dict[str, Any]:
    """Return `inputs` with each audio beside a video a tone as long as the longest video, on the first one's clock."""
    videos = [p for p, t in types.items() if t == "Video"]
    if not videos:
        return inputs
    frames = -(-max(video_frames(item, p) for p in videos) * AUDIO_RATE // AVI_FPS)
    clock = {"clock_id": inputs[videos[0]]["anchor"]["clock_id"]}

    def beside(port: str) -> dict[str, Any]:
        sound = wire_audio(item, port, frames)
        return {**sound, "anchor": {**sound["anchor"], **clock}}

    return {p: beside(p) if types[p] == "Audio" else v for p, v in inputs.items()}


CONTRACT_SPAN_NS = 1_000_000_000  # invariant: the generated intervals and events lie within one second
CONTRACT_TIMES_NS = (100_000_000, 900_000_000)  # invariant: where an item sets a boundary, inside the span
CONTRACT_STEP_NS = 1  # invariant: a nanosecond grid holds any time a contract value carries
TRANSCRIPT_PORT = "transcript"
"""The port whose contract transcript has the text the contract `TextSpans` are over; others add a digit of the port."""


def _probe_text(item: str) -> str:
    return f"{item}: call Ada Lovelace on 555 0100"


def wire_transcript(item: str, port: str, frames: int = AUDIO_FRAMES) -> dict[str, Any]:
    """Return the wire form of a one-segment transcript of timed words that fill `frames` of audio.

    On port `TRANSCRIPT_PORT` its text is the one `_text_spans` are over; on another its last word is set by the port.
    """
    text = _probe_text(item) if port == TRANSCRIPT_PORT else f"{_probe_text(item)} {digits(item, port) % 7}"
    words = text.split()
    total = frames * NS_PER_S // AUDIO_RATE
    each = total // len(words)
    clock = "contract-clock"
    nodes = tuple(
        TranscriptNode(text=w, span=Span(start_ns=i * each, end_ns=(i + 1) * each, clock_id=clock))
        for i, w in enumerate(words)
    )
    whole = Span(start_ns=0, end_ns=each * len(words), clock_id=clock)
    segment = TranscriptNode(text=text, span=whole, children=nodes)
    return wire_form(
        Transcript(
            segments=(segment,), extent=Span(start_ns=0, end_ns=total, clock_id=clock), time_step_ns=CONTRACT_STEP_NS
        )
    )


def _spread_time(item: str, port: str) -> int:
    """Return a time inside `CONTRACT_TIMES_NS`, spread over all of it by the item and port."""
    low, high = CONTRACT_TIMES_NS
    return low + digits(item, port) * ((high - low) // _DIGIT_VALUES)


def _intervals(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of two speaker turns with one value column, their boundary set by the item and port."""
    cut = _spread_time(item, port)
    return wire_form(
        Intervals(
            start_ns=[0, cut],
            end_ns=[cut, CONTRACT_SPAN_NS],
            label=numpy.array(["spk0", "spk1"]),
            clock_id="contract-clock",
            time_step_ns=CONTRACT_STEP_NS,
            value_names=("probe",),
            value_units=("1",),
            values=numpy.array([[0.0], [1.0]]) + digits(item, port) % 7,
        )
    )


def _events(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of two labelled instants, the first set by the item and port."""
    first = _spread_time(item, port)
    return wire_form(
        Events(
            time_ns=numpy.array([first, CONTRACT_SPAN_NS], dtype=numpy.int64),
            label=numpy.array(["spk0", "spk1"]),
            value=None,
            clock_id="contract-clock",
            time_step_ns=CONTRACT_STEP_NS,
        )
    )


def _recording(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of a recording of one irregular accelerometer channel: 200 samples 5 to 15 ms apart."""
    rng = numpy.random.default_rng(digits(item, port))
    times = numpy.cumsum(rng.integers(5_000_000, 15_000_000, 200)).astype(numpy.int64)
    channel = ChannelInfo(name="x", type="accel", units="g")
    group = IrregularGroup(channels=(channel,), timestamps_ns=times, data=_tone(item, port, 200)[None, :])
    return wire_form(
        Recording(groups={"motion": group}, anchor=TimeAnchor(clock_id="contract-clock", absolute_start_ns=None))
    )


def _trials(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of four trials, two of each kind, over three-dimensional embeddings."""
    rng = numpy.random.default_rng(digits(item, port))
    first = rng.standard_normal((4, 3)) + 1.0
    return wire_form(
        Trials(
            first=first,
            second=first + 0.1 * rng.standard_normal((4, 3)) * numpy.array([[1], [5], [1], [5]]),
            same=numpy.array([True, False, True, False]),
            space="contract-space",
        )
    )


def _text_spans(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of two spans over the item's text, each scored as `call` and `phone`.

    The second span has a third label, set by the port.
    """
    text = PlainText(content=_probe_text(item))
    label = "name" if digits(item, port) % 2 else "person"
    return wire_form(
        TextSpans.over(
            text,
            start=[0, 0, 3, 3, 3],
            end=[1, 1, 9, 9, 9],
            label=numpy.array(["call", "phone", "call", "phone", label]),
            score=[0.25, 0.75, 0.5, 0.25, 0.25],
        )
    )


def _embedding(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of an eight-dimensional embedding in `contract-space`, set by the item and port."""
    rng = numpy.random.default_rng(digits(item, port))
    return wire_form(Embedding(vector=rng.standard_normal(8).astype(numpy.float32) + 1.0, space="contract-space"))


def _embedded(item: str, port: str) -> list[object]:
    """Return the wire forms of two embeddings as rows, with a third row missing, and of one more, a direction each."""
    one, *others = (_embedding(item, f"{port}{i}") for i in range(3))
    vectors = numpy.array([*(e["vector"] for e in others), numpy.full(8, numpy.nan)], dtype=numpy.float32)
    return [wire_form(EmbeddingRows(vectors=vectors, missing=(None, None, "too-short"), space=one["space"])), one]


def _timed(item: str, port: str) -> list[object]:
    """Return the wire forms of two results of times, one per turn of `_intervals`."""
    return [_intervals(item, f"{port}0"), _intervals(item, f"{port}1")]


WIRE_INPUTS: Mapping[str, Callable[[str, str], object]] = {
    "json": lambda item, port: f"{item}:{port}",
    "RegularSeries": _regular_series,
    "RegularRecording": lambda item, port: wire_form(
        RegularRecording.from_group(from_wire_form(_regular_series(item, port)))  # type: ignore[arg-type]
    ),
    "Sequenced": _regular_series,
    "Recording": _recording,
    "Audio": wire_audio,
    "list[Audio]": lambda item, port: [wire_audio(item, f"{port}{i}") for i in range(2)],
    "Video": _video,
    "Text": _text,
    "list[Text]": lambda item, port: [_text(item, port)],
    "Transcript": wire_transcript,
    "Intervals": _intervals,
    "LabelScores": _intervals,
    "Events": _events,
    "Embedding": _embedding,
    "list[Embedding]": lambda item, port: [_embedding(item, f"{port}{i}") for i in range(3)],
    "list[RegularSeries]": lambda item, port: [_regular_series(item, f"{port}{i}") for i in range(2)],
    "EmbeddingRows": lambda item, port: wire_form(  # one for each row of `_intervals`
        EmbeddingRows(vectors=numpy.array([[digits(item, port), 1.0], [2.0, 1.0]]), missing=(None, None), space="s")
    ),
    "list[Embedded]": _embedded,
    "list[Timed]": _timed,
    "list[Intervals]": _timed,
    "list[Transcript]": lambda item, port: [wire_transcript(item, f"{port}{i}") for i in range(3)],
    "Trials": _trials,
    "TextSpans": _text_spans,
}
"""Per input port type, the wire value `content_fault_isolated` sends for an item id and port."""
