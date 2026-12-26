"""Synthetic videos with events at known times: a red square on a gray scene with a moving bar, and a tone.

`EventVideo` describes one, `write` makes the file. The square is on the screen, and the tone sounds, during the events
alone. The file depends only on the description and the encoder. Imports are stdlib and numpy, so an isolated env loads
the module; `av` loads when a file is written.
"""

import struct
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Final

import numpy

__all__ = ["DEFINITION", "LABEL", "TONE_DEFINITION", "TONE_LABEL", "Event", "EventVideo", "spread", "write"]

Event = tuple[float, float]
"""An event's start and end in seconds from the video's start."""
LABEL, DEFINITION = "red square", "a red square is on the screen"
TONE_LABEL, TONE_DEFINITION = "tone", "a pure beep is heard in the soundtrack"
MS: Final = 1000  # invariant: milliseconds a second; the files' time base
GRAY, WHITE, RED = 90, 230, (220, 20, 20)
TONE_HZ, TONE_AMPLITUDE = 880.0, 0.3
AUDIO_RATE = 48_000
BAR_STEPS = 160
"""The bar crosses the frame in this many frames, less its own width."""
PCM_FULL_SCALE = 2**15 - 1
UNIT: Final = 1 << 16  # invariant: 1.0 in the 16.16 fixed point of a track header's display matrix
UPRIGHT: Final = struct.pack(">9i", UNIT, 0, 0, 0, UNIT, 0, 0, 0, 1 << 30)
TURNS: Final = {0: (1, 0, 0, 1), 90: (0, 1, -1, 0), 180: (-1, 0, 0, -1), 270: (0, -1, 1, 0)}
"""The turning values of the display matrix for each clockwise turn a player makes."""
ROTATABLE = (".mp4", ".mov")


@dataclass(frozen=True, kw_only=True)
class EventVideo:
    """A video of `seconds` at `rate` frames a second, `size` (width, height) as it is shown, with `events`."""

    size: tuple[int, int]
    seconds: float
    events: tuple[Event, ...] = ()
    rate: int = 30
    sound: bool = False
    """Whether the file has a soundtrack: mono, silent but for the tone during the events."""
    rotation: int = 0
    """The clockwise turn the file states; the stored frames are turned back by it, so the video is shown upright."""
    pixel_format: str = "yuv420p"
    jitter: float = 0.0
    """How far each frame's time may be from its even one, in frame periods, below 0.5; the first frame is at 0."""
    crf: int = 23
    """The encoder's quality; two videos that differ in it alone differ in their pixels slightly."""
    preset: str = "veryfast"
    """The encoder's trade of time for size."""
    bar_phase: int = 0
    """The bar's place in the first frame, in frames of its motion."""

    def __post_init__(self) -> None:
        """Check the fields.

        Raises:
            ValueError: on an odd size, an event outside the video or empty, or a rotation or jitter out of range.
        """
        if any(side % 2 or side <= 0 for side in self.size):
            raise ValueError(f"the size must be two even numbers, got {self.size}")
        if any(not 0 <= a < b <= self.seconds for a, b in self.events):
            raise ValueError(f"every event must lie in the {self.seconds} s of the video, got {self.events}")
        if self.rotation not in TURNS:
            raise ValueError(f"rotation is one of {sorted(TURNS)}, got {self.rotation}")
        if not 0 <= self.jitter < 0.5:  # noqa: PLR2004 - half a period, past which frames could change order
            raise ValueError(f"jitter is at least 0 and below 0.5, got {self.jitter}")

    @property
    def times_ms(self) -> list[int]:
        """The time of each frame, in milliseconds."""
        count = round(self.seconds * self.rate)
        moved = numpy.random.default_rng(0).uniform(-self.jitter, self.jitter, count)
        moved[:1] = 0
        return [round((i + float(m)) * MS / self.rate) for i, m in enumerate(moved)]

    def on(self, time_ms: int) -> bool:
        """Return whether an event is on at `time_ms`."""
        return any(round(a * MS) <= time_ms < round(b * MS) for a, b in self.events)

    def image(self, index: int, time_ms: int) -> numpy.ndarray:
        """Return frame `index`, shown at `time_ms`, as upright RGB."""
        width, height = self.size
        image = numpy.full((height, width, 3), GRAY, dtype=numpy.uint8)
        across, tall, side = max(width * 3 // 64, 2), max(height // 12, 1), min(width, height) * 5 // 12
        left = ((index + self.bar_phase) * width // BAR_STEPS) % (width - across)
        image[-2 * tall : -tall, left : left + across] = WHITE
        if self.on(time_ms):
            top, start = (height - side) // 2, (width - side) // 2
            image[top : top + side, start : start + side] = RED
        return image

    def tone(self, rate: int = AUDIO_RATE) -> numpy.ndarray:
        """Return the soundtrack's samples at `rate`, float32 in [-1, 1]."""
        t = numpy.arange(round(self.seconds * rate)) / rate
        on = numpy.zeros(t.size, dtype=bool)
        for a, b in self.events:
            on |= (t >= a) & (t < b)
        return (TONE_AMPLITUDE * numpy.sin(2 * numpy.pi * TONE_HZ * t) * on).astype(numpy.float32)


def spread(seconds: float, count: int, length_s: float) -> list[Event]:
    """Return `count` events of `length_s`, their starts evenly over `seconds`, to 0.1 s; near ones may overlap."""
    free = seconds - length_s
    starts = [round((i + 0.5) * free / count, 1) for i in range(count)]
    return [(s, round(s + length_s, 1)) for s in starts]


def _state_rotation(path: Path, rotation: int) -> None:
    """Put the display matrix of `rotation` in the header of the file's first track."""
    data = bytearray(path.read_bytes())
    at = data.index(UPRIGHT, data.index(b"tkhd"))
    a, b, c, d = (v * UNIT for v in TURNS[rotation])
    data[at : at + len(UPRIGHT)] = struct.pack(">9i", a, b, 0, c, d, 0, 0, 0, 1 << 30)
    path.write_bytes(data)


def write(video: EventVideo, path: Path) -> Path:
    """Write `video` as H.264 to `path`, in the container its suffix names, and return `path`.

    Raises:
        ValueError: if `video` is rotated and `path` is not an MP4 or MOV file, whose header states the rotation.
    """
    if video.rotation and path.suffix not in ROTATABLE:
        raise ValueError(f"a rotated video is written to one of {ROTATABLE}, got {path.name}")
    import av  # noqa: PLC0415 - the env that writes files has it

    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=video.rate, options={"crf": str(video.crf), "preset": video.preset})
        turned = video.rotation % 180 != 0
        stream.width, stream.height = video.size[::-1] if turned else video.size
        stream.pix_fmt = video.pixel_format
        stream.time_base = stream.codec_context.time_base = Fraction(1, MS)
        sound = None
        if video.sound:
            sound = out.add_stream("aac" if path.suffix in ROTATABLE else "pcm_s16le", rate=AUDIO_RATE, layout="mono")
        for i, time_ms in enumerate(video.times_ms):
            image = numpy.ascontiguousarray(numpy.rot90(video.image(i, time_ms), video.rotation // 90))
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = time_ms, Fraction(1, MS)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
        if sound is not None:
            samples = numpy.round(video.tone() * PCM_FULL_SCALE).astype(numpy.int16)
            for start in range(0, samples.size, 1024):
                chunk = av.AudioFrame.from_ndarray(samples[None, start : start + 1024], format="s16", layout="mono")
                chunk.sample_rate, chunk.pts, chunk.time_base = AUDIO_RATE, start, Fraction(1, AUDIO_RATE)
                out.mux(sound.encode(chunk))
            out.mux(sound.encode())
    if video.rotation:
        _state_rotation(path, video.rotation)
    return path
