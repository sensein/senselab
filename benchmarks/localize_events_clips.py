"""Write the synthetic clips of `video.localize_events`' usecase run and their reference events.

    python benchmarks/localize_events_clips.py OUT_DIR [--cc CLIP]

Twenty-four 90 s clips (#636's design): six kinds, each at 25 and 30 fps, two seeds each, five events per clip. The
kinds are a red square on a silent video, the square and a tone together, a tone over a static picture, and the same
three with a burned-in `t=` clock. Video is H.264 (yuv420p) and audio 48 kHz stereo PCM (the tone in both channels),
in Matroska, so the pipeline's own downmix and resampling to the model's 16 kHz mono are what the model hears. With
`--cc`, the public clip at CLIP gets the red square planted at five known times (`cc-square.mkv`), its own soundtrack
kept at its own rate and layout. Each plain `square` clip is also written with no audio track
(`square-noaudio`), a control for a video read alone. `OUT_DIR/manifest.json` lists each clip's file, rate, kind and
events (label, start_s, end_s). Needs `av` and `numpy`; run it in an env that has them.
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy

SECONDS = 90
SIZE = (320, 240)
AUDIO_RATE = 48_000
AUDIO_LAYOUT = "stereo"
TONE_HZ = 1000.0
TONE_AMPLITUDE = 0.3
EVENTS = 5
EVENT_S = (2.0, 6.0)
"""The shortest and longest event, in seconds."""
GAP_S = 3.0
"""The least time between two events of one clip."""
RATES = (25, 30)
SEEDS = (0, 1)
KINDS = {
    "square": (True, False),
    "square-tone": (True, True),
    "tone": (False, True),
}
"""Each kind's (square shown, tone sounded) during its events."""
SQUARE = (slice(80, 160), slice(120, 200))
BACKGROUND = 40
DIGITS = {
    "0": "1110111", "1": "0010010", "2": "1011101", "3": "1011011", "4": "0111010",
    "5": "1101011", "6": "1101111", "7": "1010010", "8": "1111111", "9": "1111011",
}  # fmt: skip
"""Seven-segment masks (top, top-left, top-right, middle, bottom-left, bottom-right, bottom)."""
DIGIT_PX, BAR_PX, CLOCK_AT = 8, 2, 8
"""A clock digit's width and stroke, and the clock's offset from the corner, in pixels."""


def events(seed: int, kind: str, rate: int) -> list[tuple[float, float]]:
    """Return five non-overlapping events on the frame grid of `rate`, each 2 to 6 s, at least 3 s apart."""
    rng = numpy.random.default_rng([seed, rate, list(KINDS).index(kind)])
    while True:
        lengths = rng.uniform(*EVENT_S, EVENTS)
        free = SECONDS - lengths.sum() - GAP_S * (EVENTS + 1)
        cuts = numpy.sort(rng.uniform(0, free, EVENTS))
        starts = GAP_S + cuts + numpy.concatenate(([0], numpy.cumsum(lengths + GAP_S)[:-1]))
        found = [(round(s * rate) / rate, round((s + n) * rate) / rate) for s, n in zip(starts, lengths, strict=True)]
        if all(b > a for a, b in found) and found[-1][1] < SECONDS:
            return found


def _digit(frame: numpy.ndarray, glyph: str, x: int, y: int) -> None:
    """Draw one seven-segment digit `DIGIT_PX` wide with its top-left corner at `(x, y)`."""
    on, w, b = DIGITS[glyph], DIGIT_PX, BAR_PX
    rows = (slice(y, y + b), slice(y + w, y + w + b), slice(y + 2 * w, y + 2 * w + b))
    upper, lower = slice(y, y + w), slice(y + w, y + 2 * w)
    left, right, across = slice(x, x + b), slice(x + w - b, x + w), slice(x, x + w)
    segments = [
        (rows[0], across), (upper, left), (upper, right), (rows[1], across), (lower, left), (lower, right),
        (rows[2], across),
    ]  # fmt: skip
    for (r, c), bit in zip(segments, on, strict=True):
        if bit == "1":
            frame[r, c] = 255


def _clock(frame: numpy.ndarray, t: float) -> None:
    """Burn `t` in seconds with one decimal into the frame's top-left corner as seven-segment digits."""
    text = f"{t:05.1f}"
    for i, glyph in enumerate(text):
        x = CLOCK_AT + i * (DIGIT_PX + BAR_PX * 2)
        if glyph == ".":
            frame[CLOCK_AT + 2 * DIGIT_PX : CLOCK_AT + 2 * DIGIT_PX + BAR_PX, x : x + BAR_PX] = 255
        else:
            _digit(frame, glyph, x, CLOCK_AT)


def _write(  # noqa: PLR0913 - a clip's file, frames and soundtrack
    path: Path,
    rate: int,
    frames: list[numpy.ndarray],
    audio: numpy.ndarray | None,
    audio_rate: int = AUDIO_RATE,
    layout: str = AUDIO_LAYOUT,
) -> None:
    """Write `frames` at `rate` and `audio` (channels by samples, in [-1, 1]) as 16-bit PCM, if any, to `path`."""
    import av  # noqa: PLC0415 - the env that writes clips has it

    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264", rate=Fraction(rate))
        video.height, video.width = frames[0].shape[:2]
        video.pix_fmt = "yuv420p"
        video.options = {"crf": "18", "preset": "veryfast", "g": str(rate)}
        sound = None if audio is None else out.add_stream("pcm_s16le", rate=audio_rate, layout=layout)
        for image in frames:
            for packet in video.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                out.mux(packet)
        for packet in video.encode():
            out.mux(packet)
        if audio is None or sound is None:
            return
        block = audio_rate // 10
        samples = (numpy.clip(audio, -1, 1) * 32767).astype(numpy.int16)
        for start in range(0, samples.shape[1], block):
            packed = numpy.ascontiguousarray(samples[:, start : start + block].T).reshape(1, -1)
            chunk = av.AudioFrame.from_ndarray(packed, format="s16", layout=layout)
            chunk.sample_rate, chunk.pts = audio_rate, start
            for packet in sound.encode(chunk):
                out.mux(packet)
        for packet in sound.encode():
            out.mux(packet)


def clip(kind: str, rate: int, clock: bool, found: list[tuple[float, float]]) -> tuple[list, numpy.ndarray]:
    """Return the RGB frames and the stereo samples of one clip."""
    square, tone = KINDS[kind]
    frames = []
    for i in range(SECONDS * rate):
        t = i / rate
        image = numpy.full((SIZE[1], SIZE[0], 3), BACKGROUND, numpy.uint8)
        if square and any(a <= t < b for a, b in found):
            image[SQUARE] = (220, 20, 20)
        if clock:
            _clock(image, t)
        frames.append(image)
    s = numpy.arange(SECONDS * AUDIO_RATE) / AUDIO_RATE
    audio = numpy.zeros(s.size, numpy.float32)
    if tone:
        for a, b in found:
            on = (s >= a) & (s < b)
            audio[on] = TONE_AMPLITUDE * numpy.sin(2 * numpy.pi * TONE_HZ * s[on])
    return frames, numpy.stack([audio, audio])


def planted(source: Path, out: Path, found: list[tuple[float, float]]) -> int:
    """Write `source`'s frames with the red square during `found`, and its own soundtrack, to `out`; return the rate.

    The soundtrack is the source's first audio stream at its own rate and channel layout; a source with none has none.
    """
    import av  # noqa: PLC0415 - as above

    with av.open(str(source)) as given:
        stream = given.streams.video[0]
        rate = round(float(stream.guessed_rate or stream.average_rate))
        frames = []
        for frame in given.decode(stream):
            image = frame.to_ndarray(format="rgb24")
            t = float(frame.time)
            if any(a <= t < b for a, b in found):
                image[SQUARE] = (220, 20, 20)
            frames.append(image)
    with av.open(str(source)) as given:
        if not given.streams.audio:
            _write(out, rate, frames, None)
            return rate
        track = given.streams.audio[0]
        layout, audio_rate = track.layout.name, int(track.rate)
        parts = [f.to_ndarray().astype(numpy.float32) for f in given.decode(track)]
        scale = 32768.0 if track.format.name.startswith("s16") else 1.0
    planar = [
        p if p.shape[0] == len(track.layout.channels) else p.reshape(-1, len(track.layout.channels)).T for p in parts
    ]
    _write(out, rate, frames, numpy.concatenate(planar, axis=1) / scale, audio_rate, layout)
    return rate


def main() -> None:
    """Write the clips and the manifest."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--cc", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for clock in (False, True):
        for kind in KINDS:
            for rate in RATES:
                for seed in SEEDS:
                    name = f"{kind}{'-clock' if clock else ''}-{rate}-{seed}.mkv"
                    found = events(seed, kind, rate)
                    frames, audio = clip(kind, rate, clock, found)
                    _write(args.out / name, rate, frames, audio)
                    entry = {"file": name, "rate": rate, "kind": kind, "clock": clock, "events": found}
                    manifest.append(entry)
                    if kind == "square" and not clock:
                        silent = f"square-noaudio-{rate}-{seed}.mkv"
                        _write(args.out / silent, rate, frames, None)
                        manifest.append({**entry, "file": silent, "kind": "square-noaudio"})
    if args.cc is not None:
        found = [(1.0, 2.5), (3.5, 4.5), (5.5, 6.5), (7.0, 8.0), (8.5, 9.5)]
        rate = planted(args.cc, args.out / "cc-square.mkv", found)
        manifest.append({"file": "cc-square.mkv", "rate": rate, "kind": "cc-square", "clock": False, "events": found})
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
