"""Measure when `video.localize_events` says that events happen, over public videos with known events and made-up clips.

    python benchmarks/localize_events_times.py fetch
    python benchmarks/localize_events_times.py measure OUT.json WORK_DIR [--smoke]

`fetch` puts the public videos and their annotations in the data cache, by the manifests in `MANIFESTS`; it alone needs
the network. `measure` writes the clips in the backend's own env, answers them there with one engine at the packaged
settings, and writes every reply to OUT.json, again after each cell; `localize_events_scores.py` scores that file. The
exit code is 1 when a clip was not answered. `--smoke` asks one clip of each group.

`make` and `answer` are the steps in the backend's env, called by `measure`. That env holds the worker's modules
alone, so the clip generator is loaded by its path in this checkout.
"""

import argparse
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any, BinaryIO, Literal, NamedTuple, cast

import numpy

NS = 1_000_000_000
SMALL, FPS, WINDOW_S, HOP_S = (640, 360), "2", 30.0, 20.0
"""The size the others are compared with, and the packaged rate, window and hop."""
LARGE, ROUNDED = (960, 540), (960, 544)
"""Two sizes of as many patches; the model's processor resamples the first alone."""
UPRIGHT, UPRIGHT_PADDED = (360, 640), (1136, 640)
"""An upright picture, and the landscape frame that holds it at its own size."""
SIZES = (SMALL, LARGE, ROUNDED)
EVENT_S = 3.0
STARTS = {
    7.0: (0.3, 0.5, 1.0, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0, 3.5, 3.8),
    14.0: (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.5),
    30.0: (1.1, 3.4, 5.6, 7.9, 10.1, 12.4, 14.6, 16.9, 19.1, 21.4, 23.6, 25.9),
}
"""Where the event of a one-event clip starts, by the clip's length."""
LENGTHS_S, GAP_S = (1.0, 5.0), 1.2
"""How long an event of `uneven` lasts, and the least time between two."""
UNDER_WAY_S = (0.5, 1.2, 2.2, 3.0)
"""How much is left of an event that is under way when its clip starts."""
FEW, MANY, EMPTY = 8, 12, 2
"""The layouts of a cell; the `EMPTY` ones have no event."""
LONG_S, LONG_VIDEOS, LONG_EVENTS = 110.0, 4, 10
DOOR = "door in use"
DOOR_ACTIVITIES = (
    "person_opens_facility_door",
    "person_enters_scene_through_structure",
    "person_exits_scene_through_structure",
)
DOOR_RATE = 30
"""The frames a second of the door videos, whose annotations are frame numbers."""
DOORS = {"meva-school-g419-door": 8994, "meva-school-g419-door-2": 8947}
"""The frames of each door video, by manifest."""
PERCEPTION = "perception-test-actions"
MANIFESTS = (PERCEPTION, *DOORS)
KINDS = {
    "Showing something to the camera": ("showing", "a person shows an object to the camera"),
    "Clapping hands": ("clapping", "a person claps their hands"),
    "Opening something": ("opening", "a person opens something"),
    "Putting something on top of something": ("putting on top", "a person puts an object on top of another"),
    "Lifting something and placing it back down": ("lifting", "a person lifts an object and puts it back down"),
    "Tearing something into pieces": ("tearing", "a person tears something into pieces"),
    "Covering something with something": ("covering", "a person covers something, for example with a lid"),
    "Pouring something from something into something": ("pouring", "a person pours something into a container"),
    "Turning something on": ("turning on", "a person turns a device on"),
    "Taking something out of something": ("taking out", "a person takes an object out of something"),
}
"""The label and definition asked for each kind of event of the landscape videos, by its name in the annotations."""
UPRIGHT_KINDS = {
    "Putting something into something": ("putting into", "a person puts an object into something"),
    "Tying something": ("tying", "a person ties something, for example a shoelace"),
    "Folding something": ("folding", "a person folds something"),
}
"""The kinds that the upright videos alone are asked for, besides `KINDS`."""
VIDEOS_A_KIND = 6
EVENTS_A_VIDEO = (2, 8)
SHORTEST_EVENT_S = 0.5
LANDSCAPE_GAP_S, UPRIGHT_GAP_S = 1.0, 0.3
"""The least time between two events of a chosen video; the pipeline joins those up to 1 s apart."""
LANDSCAPE_S, UPRIGHT_S = (12.0, 30.0), (0.0, 36.0)
"""How long a chosen video lasts."""
DROPPED = {"video_1205": "the thing lifted is hidden behind a box"}
"""Chosen videos that are left out, as their events cannot be told from the picture."""

TIMEOUT_S = 60
"""How long a request for a public file may wait for bytes."""
READ_AHEAD = 1 << 22
"""The bytes that one request into an archive asks for."""
PARTIAL_CONTENT = 206

Span = tuple[float, float]


@cache
def generator() -> ModuleType:
    """Return `senselab.testing.event_video`, loaded from its file: the backend's env does not hold it."""
    name = "localize_events_times_event_video"
    path = Path(__file__).resolve().parents[1] / "packages/senselab/src/senselab/testing/event_video.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    sys.modules[name] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def labels() -> dict[str, str]:
    """Return every label asked, with its definition."""
    door = {DOOR: "a person comes in or goes out through the door"}
    return {generator().LABEL: generator().DEFINITION, **door, **dict((KINDS | UPRIGHT_KINDS).values())}


class Clip(NamedTuple):
    """One file: its events, and what is written to make it."""

    file: str
    unit: str
    """The video or the layout; clips of one unit in two cells differ in the cells' setting alone."""
    size: tuple[int, int]
    """The frame the picture is fitted into."""
    seconds: float
    events: tuple[Span, ...]
    label: str
    make: str = "new"
    """`new` or `old`, the made-up scene; `upright`, the new one at `UPRIGHT`; or `video`, the file `source`."""
    pad: bool = False
    """Whether the picture is in the middle of a black frame of `size`, or else is the frame."""
    phase: int = 0
    """The moving bar's place in the first frame of a made-up clip."""
    source: str = ""
    """The manifest and path of a public video."""
    split: str = ""
    """The part of its dataset that a public video is from."""


@dataclass(frozen=True)
class Cell:
    """One setting and the clips asked at it."""

    name: str
    group: str
    clips: tuple[Clip, ...]
    fps: str = FPS
    sound: bool = False
    """Whether the soundtrack of the public videos is sent."""
    joined: bool = False
    """Whether a file is cut into the packaged windows, as the pipeline does."""


def _named(size: tuple[int, int]) -> str:
    return f"{size[0]}x{size[1]}"


def uneven(seconds: float, count: int, layout: int, start_s: float = 0.0) -> tuple[Span, ...]:
    """Return `count` events between `start_s` and `seconds`, of uneven lengths and gaps; `layout` seeds them."""
    draw = numpy.random.default_rng([round(seconds * 10), count, layout])
    room = seconds - start_s
    lengths = draw.uniform(LENGTHS_S[0], min(LENGTHS_S[1], room / (2 * count)), count)
    free = numpy.sort(draw.uniform(0, room - float(lengths.sum()) - GAP_S * (count - 1), count))
    starts = [start_s + float(free[i]) + float(lengths[:i].sum()) + GAP_S * i for i in range(count)]
    return tuple((round(s, 1), round(s + float(n), 1)) for s, n in zip(starts, lengths, strict=True))


def _made_up(  # noqa: PLR0913 - what the clips of a cell share
    stem: str,
    size: tuple[int, int],
    seconds: float,
    layouts: Sequence[tuple[Span, ...]],
    *,
    make: str = "new",
    pad: bool = False,
    still: bool = False,
) -> tuple[Clip, ...]:
    """Return a clip per layout; the bar starts elsewhere in each, unless `still`."""
    name = f"{stem}-{make}{'-padded' if pad else ''}-{_named(size)}"
    label = generator().LABEL
    return tuple(
        Clip(f"{name}-{i}.mkv", f"{stem}-{i}", size, seconds, events, label, make, pad, 0 if still else 13 * i)
        for i, events in enumerate(layouts)
    )


def made_up_cells() -> list[Cell]:
    """Return the cells of made-up clips."""
    found = []
    for seconds, starts in STARTS.items():
        one = [((s, round(s + EVENT_S, 1)),) for s in starts]
        for make in ("old", "new"):
            for size in SIZES:
                clips = _made_up(f"one-{seconds:g}s", size, seconds, one, make=make, still=True)
                name = f"one event, {make} clip"
                found.append(Cell(f"{name}, {seconds:g} s, {_named(size)}", name, clips))
    for seconds, count in ((7.0, 2), (14.0, 2), (30.0, 2), (30.0, 4), (7.0, 0), (14.0, 0), (30.0, 0)):
        layouts = [uneven(seconds, count, i) for i in range(FEW)] if count else [()] * EMPTY
        group = "several events" if count else "no event"
        for size in SIZES:
            clips = _made_up(f"{count}-{seconds:g}s", size, seconds, layouts)
            found.append(Cell(f"{count or 'no'} events, {seconds:g} s, {_named(size)}", group, clips))
    later = [uneven(WINDOW_S, 2, 100 + i, max(UNDER_WAY_S) + GAP_S) for i in range(MANY)]
    cut = [((0.0, UNDER_WAY_S[i % len(UNDER_WAY_S)]), *events) for i, events in enumerate(later)]
    for size in (SMALL, LARGE):
        for name, stem, layouts in (("event under way", "cut", cut), ("no event under way", "later", later)):
            clips = tuple(c._replace(unit=f"later-{i}") for i, c in enumerate(_made_up(stem, size, WINDOW_S, layouts)))
            found.append(Cell(f"{name}, {_named(size)}", name, clips))
    turned = [uneven(WINDOW_S, 2, 200 + i) for i in range(MANY)]
    for name, size, make, pad in (
        ("made-up landscape", SMALL, "new", False),
        ("made-up upright", UPRIGHT, "upright", False),
        ("made-up upright, padded", SMALL, "upright", True),
        ("made-up upright, padded", UPRIGHT_PADDED, "upright", True),
    ):
        clips = _made_up("turned", size, WINDOW_S, turned, make=make, pad=pad)
        found.append(Cell(f"{name}, {_named(size)}", name, clips))
    long = _made_up("long", SMALL, LONG_S, [uneven(LONG_S, LONG_EVENTS, 300 + i) for i in range(LONG_VIDEOS)])
    found += [Cell(f"made-up long, {fps} fps", "made-up long", long, fps=fps, joined=True) for fps in (FPS, "4")]
    return found


def chosen(annotations: Mapping[str, Mapping[str, Any]]) -> tuple[list[Clip], list[Clip]]:
    """Return the landscape and the upright videos asked, from the Perception Test's annotations of actions.

    Of an upright video the kind with the most events is asked; of the landscape ones, the first `VIDEOS_A_KIND` of
    each of `KINDS` by video number. A video is taken when that kind has `EVENTS_A_VIDEO` events of at least
    `SHORTEST_EVENT_S`, far enough apart, and nobody pretends or tries to do anything in it.
    """
    names = KINDS | UPRIGHT_KINDS

    def clip(video: str, seconds: float, kind: str, events: tuple[Span, ...]) -> Clip:
        split, source = annotations[video]["metadata"]["split"], f"{PERCEPTION}/{video}.mp4"
        return Clip(video, video, SMALL, seconds, events, names[kind][0], "video", source=source, split=split)

    upright: list[Clip] = []
    by_kind: dict[str, list[Clip]] = {kind: [] for kind in KINDS}
    for video in sorted(annotations, key=lambda v: int(v.rsplit("_", 1)[1])):
        about = annotations[video]["metadata"]
        seconds = about["num_frames"] / about["frame_rate"]
        kinds: dict[str, list[Span]] = {}
        for action in annotations[video].get("action_localisation", []):
            start, end = (t / 1_000_000 for t in action["timestamps"])
            kinds.setdefault(action["label"], []).append((start, end))
        turned = about["resolution"][0] > about["resolution"][1]
        gap, (least, most) = (UPRIGHT_GAP_S, UPRIGHT_S) if turned else (LANDSCAPE_GAP_S, LANDSCAPE_S)
        if not least <= seconds <= most or any(kind.startswith(("Pretending", "Trying")) for kind in kinds):
            continue
        fit = {kind: tuple(sorted(events)) for kind, events in kinds.items() if _apart(events, gap)}
        if turned and fit:
            kind = max(fit, key=lambda k: (len(fit[k]), k))
            upright.append(clip(video, seconds, kind, fit[kind]))
        elif not turned:
            for kind in KINDS.keys() & fit.keys():
                by_kind[kind].append(clip(video, seconds, kind, fit[kind]))
    landscape: dict[str, Clip] = {}
    for clips in by_kind.values():
        free = [c for c in clips if c.unit not in landscape]
        landscape.update({c.unit: c for c in free[:VIDEOS_A_KIND]})
    return [c for c in landscape.values() if c.unit not in DROPPED], [c for c in upright if c.unit not in DROPPED]


def _apart(events: Sequence[Span], gap_s: float) -> bool:
    """Return whether there are `EVENTS_A_VIDEO` events, none shorter than `SHORTEST_EVENT_S`, `gap_s` apart."""
    placed = sorted(events)
    return (
        EVENTS_A_VIDEO[0] <= len(placed) <= EVENTS_A_VIDEO[1]
        and all(b[0] - a[1] >= gap_s for a, b in zip(placed, placed[1:], strict=False))
        and all(b - a >= SHORTEST_EVENT_S for a, b in placed)
    )


def _at(clips: Sequence[Clip], size: tuple[int, int], pad: bool = False) -> tuple[Clip, ...]:
    """Return the public videos `clips` fitted into `size`."""
    end = f"{'-padded' if pad else ''}-{_named(size)}.mkv"
    return tuple(c._replace(file=f"{c.unit}{end}", size=size, pad=pad) for c in clips)


def public_cells(landscape: Sequence[Clip], upright: Sequence[Clip], doors: Sequence[Clip]) -> list[Cell]:
    """Return the cells of public videos."""

    def cell(name: str, clips: tuple[Clip, ...], fps: str = FPS, sound: bool = True) -> Cell:
        return Cell(name, name.split(",", 1)[0] + (", padded" if clips[0].pad else ""), clips, fps, sound, joined=True)

    silent = cell("landscape, 640x360, silent", _at(landscape, SMALL), sound=False)
    return [
        cell("landscape, 640x360", _at(landscape, SMALL)),
        replace(silent, group="landscape, silent"),
        cell("landscape, 640x360, 4 fps", _at(landscape, SMALL), "4"),
        cell("landscape, 960x540", _at(landscape, LARGE)),
        cell("upright, 360x640", _at(upright, UPRIGHT)),
        cell("upright, 360x640, 4 fps", _at(upright, UPRIGHT), "4"),
        cell("upright, padded to 640x360", _at(upright, SMALL, pad=True)),
        cell("upright, padded to 1136x640", _at(upright, UPRIGHT_PADDED, pad=True)),
        cell("door, 640x360", _at(doors, SMALL), sound=False),
        cell("door, 640x360, 4 fps", _at(doors, SMALL), "4", sound=False),
        cell("door, 960x540", _at(doors, LARGE), sound=False),
    ]


def smoke(asked: Sequence[Cell]) -> list[Cell]:
    """Return the first clip of each group of `asked`, one longer than two windows cut to one."""
    first: dict[str, Cell] = {}
    for cell in asked:
        clip = cell.clips[0]
        if clip.seconds > 2 * WINDOW_S:
            events = tuple(e for e in clip.events if e[1] <= WINDOW_S)
            clip = clip._replace(file=f"smoke-{clip.file}", seconds=WINDOW_S, events=events)
        first.setdefault(cell.group, replace(cell, clips=(clip,)))
    return list(first.values())


def door_events(annotations: str) -> tuple[Span, ...]:
    """Return when the door is used, in seconds: the `DOOR_ACTIVITIES` of a KPF file, those within 1 s joined."""
    row = re.compile(r"'act2': \{'(\w+)'.*'timespan': \[\{'tsr0': \[(\d+), (\d+)\]\}\]\}\}\s*$", re.MULTILINE)
    spans = sorted((int(a), int(b)) for name, a, b in row.findall(annotations) if name in DOOR_ACTIVITIES)
    joined: list[list[int]] = []
    for start, end in spans:
        if joined and start - joined[-1][1] <= DOOR_RATE:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end])
    return tuple((a / DOOR_RATE, b / DOOR_RATE) for a, b in joined)


# --- in the backend's env


def old_scene(size: tuple[int, int], events: Sequence[Span], index: int, time_ms: int) -> numpy.ndarray:
    """Return a frame of the first runs' scene: the square is above the middle, the bar nearer the lower edge."""
    width, height = size
    image = numpy.full((height, width, 3), generator().GRAY, dtype=numpy.uint8)
    left = round((index * 8 % 1220) * width / 1280)
    image[round(height * 31 / 36) : round(height * 34 / 36), left : left + round(width * 60 / 1280)] = generator().WHITE
    side, top, middle = round(height * 5 / 12), round(height / 4), width // 2
    if any(a * 1000 <= time_ms < b * 1000 for a, b in events):
        image[top : top + side, middle - side // 2 : middle + side // 2] = generator().RED
    return image


def fitted(frame: Any, size: tuple[int, int], pad: bool) -> numpy.ndarray:  # noqa: ANN401 - a decoded frame of av
    """Return the frame's picture as large as `size` holds, with `pad` in the middle of a black frame of `size`."""
    scale = min(size[0] / frame.width, size[1] / frame.height)
    wide, high = (2 * round(side * scale / 2) for side in (frame.width, frame.height))
    picture = numpy.asarray(frame.reformat(width=wide, height=high, format="rgb24").to_ndarray())
    if not pad:
        return picture
    whole = numpy.zeros((size[1], size[0], 3), dtype=numpy.uint8)
    left, top = (size[0] - wide) // 2, (size[1] - high) // 2
    whole[top : top + high, left : left + wide] = picture
    return whole


def convert(source: Path, clip: Clip, out: Path) -> None:
    """Write `source` to `out` with its picture fitted into the clip's size.

    Frames keep their time from the first one. A door video's are counted instead, as its annotations count them, and it
    is cut at the clip's length.
    """
    import av

    with av.open(str(source)) as given, av.open(str(out), "w") as made:
        stream = made.add_stream("libx264", rate=DOOR_RATE, options={"crf": "18", "preset": "veryfast"})
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        begun, before = None, -1
        for i, frame in enumerate(given.decode(video=0)):
            begun = frame.time if begun is None else begun
            at = round(1000 * (i / DOOR_RATE if clip.label == DOOR else frame.time - begun))
            if clip.label == DOOR and at >= clip.seconds * 1000:
                break
            if at <= before:
                continue
            picture = fitted(frame, clip.size, clip.pad)
            if before < 0:
                stream.height, stream.width = picture.shape[:2]
            small = av.VideoFrame.from_ndarray(picture, format="rgb24")
            small.pts, small.time_base, before = at, Fraction(1, 1000), at
            made.mux(stream.encode(small))
        made.mux(stream.encode())


def soundtrack(source: Path, rate: int) -> numpy.ndarray:
    """Return the soundtrack of `source`, mono at `rate`, from its video's first frame to 1 s past its end."""
    import av

    with av.open(str(source)) as given:
        video, audio = given.streams.video[0], given.streams.audio[0]
        start, length = (float((v or 0) * video.time_base) for v in (video.start_time, video.duration))
        first = round((float((audio.start_time or 0) * audio.time_base) - start) * rate)
        turn = av.AudioResampler(format="flt", layout="mono", rate=rate)
        frames = [made for frame in given.decode(audio) for made in turn.resample(frame)] + turn.resample(None)
    samples = numpy.concatenate([f.to_ndarray().reshape(-1) for f in frames]).astype(numpy.float32)
    samples = numpy.concatenate([numpy.zeros(max(first, 0), numpy.float32), samples[max(-first, 0) :]])
    return numpy.pad(samples, (0, max(0, round((length + 1) * rate) - samples.size)))


def make(job: Mapping[str, Any]) -> None:
    """Write one clip, or with `rate` the soundtrack of a public video."""
    path, source = Path(job["path"]), Path(job["source"])
    if "rate" in job:
        numpy.save(path, soundtrack(source, job["rate"]))
        return
    clip = _clip(job["clip"])
    if clip.make == "video":
        convert(source, clip, path)
        return
    scene = generator()
    size = UPRIGHT if clip.make == "upright" else clip.size
    video = scene.EventVideo(size=size, seconds=clip.seconds, events=clip.events, bar_phase=clip.phase)
    if clip.make == "old":

        class Old(scene.EventVideo):  # type: ignore[misc, name-defined]
            """The first runs' clip."""

            def image(self, index: int, time_ms: int) -> numpy.ndarray:
                return old_scene(self.size, self.events, index, time_ms)

        video = Old(size=size, seconds=clip.seconds, events=clip.events, preset="medium")
    if not clip.pad:
        scene.write(video, path)
        return
    plain = path.with_suffix(".plain.mkv")
    convert(scene.write(video, plain), clip, path)
    plain.unlink()


def _clip(fields: Sequence[Any]) -> Clip:
    """Return the clip whose fields came through JSON."""
    clip = Clip(*fields)
    return clip._replace(size=(clip.size[0], clip.size[1]), events=tuple((a, b) for a, b in clip.events))


def wrong_frames(frames: numpy.ndarray, fps: Fraction, events: Sequence[Span]) -> int:
    """Return how many frames sent show the square when no event is on, or not when one is.

    A frame less than 0.1 s from an event's edge is not looked at.
    """
    wrong = 0
    for k, image in enumerate(frames):
        at = float(k / fps)
        if any(abs(at - edge) < 0.1 for event in events for edge in event):  # noqa: PLR2004 - stated above
            continue
        middle = image[image.shape[0] // 2, image.shape[1] // 2].astype(int)
        wrong += bool(middle[0] - middle[1] > 100) != any(a <= at < b for a, b in events)  # noqa: PLR2004 - red
    return wrong


class Recorder:
    """Notes every window an engine is asked, with its tokens, its time and its reply; the engine answers as before."""

    def __init__(self, engine: Any) -> None:  # noqa: ANN401 - the worker's engine
        """Wrap `engine`'s `answer` and its model's `generate`."""
        self.asked: list[dict[str, Any]] = []
        self.generated: Any = None
        self._answer, self._generate = engine.answer, engine.llm.generate
        engine.answer, engine.llm.generate = self.answer, self.generate

    def generate(self, *given: Any, **named: Any) -> Any:  # noqa: ANN401 - vLLM's
        """Return the model's outputs, keeping the first."""
        found = self._generate(*given, **named)
        self.generated = found[0]
        return found

    def answer(self, window: Any) -> str:  # noqa: ANN401 - the worker's
        """Return the engine's reply to `window` and note it."""
        self.generated = None
        noted: dict[str, Any] = {"frames": len(window.frames), "size_sent": list(window.frames.shape[2:0:-1])}
        noted["pictures"] = window.frames
        self.asked.append(noted)
        begun = time.monotonic()
        try:
            noted["reply"] = self._answer(window)
        except Exception as error:
            noted["raised"] = f"{type(error).__name__}: {error}"[:300]
            raise
        finally:
            noted["seconds"] = round(time.monotonic() - begun, 3)
            if self.generated is not None:
                ids = Counter(self.generated.prompt_token_ids)
                noted["prompt_tokens"] = ids.total()
                noted["video_tokens"] = ids.most_common(1)[0][1]
                noted["reply_tokens"] = len(self.generated.outputs[0].token_ids)
        return str(noted["reply"])


def _cut(state: Any, form: Mapping[str, Any], joined: bool) -> list[tuple[Span, dict[str, Any]]]:  # noqa: ANN401
    """Return the spans asked of the video `form` and their wire forms: itself, or the pipeline's windows of it."""
    from senselab.signal.tasks.windowing import plan, seconds_ns, snap_to_frames
    from senselab_worker.files import clip_wire

    line = state.frames.timeline(form)
    if not joined:
        return [((0.0, line.end_ns / NS), dict(form))]
    planned = plan(line.end_ns, seconds_ns(WINDOW_S), seconds_ns(HOP_S), "pin", 0)
    starts, ends = (snap_to_frames(edges, line.times_ns, line.end_ns) for edges in planned)
    spans = list(zip(starts, ends, strict=True))
    roots = state.frames.roots(form, spans)
    return [
        ((a / NS, b / NS), {**clip_wire(form, (a, b), root, None), "stamp": form["stamp"]})
        for (a, b), (_, root) in zip(spans, roots, strict=True)
    ]


def _sound(path: str, rate: int) -> dict[str, Any]:
    return {
        "format": "audio@3.0",
        "groups": {"audio": {"sampling_rate": float(rate), "data": numpy.load(path)[None, :]}},
        "anchor": {"clock_id": "audio-clock", "absolute_start_ns": None},
    }


SILENT = {"format": "absent@1.0", "cause_class": "content", "cause": "no-audio", "source": None}


def _ask(worker: Any, state: Any, item: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    """Return the rows of one window, in seconds from its start, or why it has none."""
    [result] = worker.handle(state, [dict(item)], dict(params))
    if "outputs" not in result:
        return {"rows": None, "error": repr(result.get("error"))[:500]}
    segments = result["outputs"]["segments"]
    if "start_ns" not in segments:
        return {"rows": None, "error": str(segments)}
    edges = zip(segments["start_ns"], segments["end_ns"], strict=True)
    return {"rows": [[int(a) / NS, int(b) / NS] for a, b in edges]}


def answer(request: Mapping[str, Any]) -> None:
    """Answer the clips of `request` with one engine, writing its file after each cell."""
    from senselab.video.tasks.localize_events import vllm as worker

    out = Path(request["out"])
    asked = [Cell(**{**c, "clips": tuple(map(_clip, c["clips"]))}) for c in request["cells"]]
    state = worker.load(request["init"])
    begun = time.monotonic()
    recorder = Recorder(state.started(request["params"]["backend_params"]["settings"]))
    found: dict[str, Any] = {**request["about"], "engine_start_s": round(time.monotonic() - begun, 1)}
    found |= {"complete": False, "cells": []}
    first = asked[0].clips[0]
    warm = {"id": "warm", "inputs": {"video": request["forms"][first.file], "audio": SILENT}}
    _ask(worker, state, warm, {**request["params"], "fps": asked[0].fps, "labels": request["labels"][first.label]})
    for cell in asked:
        answers = []
        for clip in cell.clips:
            noted: dict[str, Any] = {**clip._asdict(), "windows": []}
            answers.append(noted)
            params = {**request["params"], "fps": cell.fps, "labels": request["labels"][clip.label]}
            begun = time.monotonic()
            try:
                audio = _sound(request["sounds"][clip.unit], request["audio_rate"]) if cell.sound else SILENT
                for span, form in _cut(state, request["forms"][clip.file], cell.joined):
                    recorder.asked.clear()
                    item = {"id": f"{clip.file}@{span[0]:g}", "inputs": {"video": form, "audio": audio}}
                    window = {"span": span, **_ask(worker, state, item, params)}
                    within = [(a - span[0], b - span[0]) for a, b in clip.events]
                    for asked_window in recorder.asked:
                        pictures = asked_window.pop("pictures")
                        if len(recorder.asked) == 1 and clip.make != "video":
                            asked_window["wrong_frames"] = wrong_frames(pictures, Fraction(cell.fps), within)
                    noted["windows"].append({**window, "asked": list(recorder.asked)})
            except Exception:  # noqa: BLE001 - one clip's failure does not end the run
                noted["error"] = traceback.format_exc()[-1500:]
            noted["seconds_taken"] = round(time.monotonic() - begun, 3)
        setting = {k: v for k, v in asdict(cell).items() if k != "clips"}
        found["cells"].append({**setting, "answers": answers})
        _write(out, found)
        print(f"progress: {len(found['cells'])} of {len(asked)} cells", flush=True)
    _write(out, {**found, "complete": True})


def _write(path: Path, found: Mapping[str, Any]) -> None:
    part = path.with_suffix(".part")
    part.write_text(json.dumps(found, indent=1, default=str))
    part.replace(path)


# --- on the host


class Ranged(io.RawIOBase):
    """The file at a URL, read by byte ranges, so one member of a large archive can be had alone."""

    def __init__(self, url: str) -> None:
        """Ask for the file's size."""
        self.url, self.at = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=TIMEOUT_S) as asked:  # noqa: S310
            self.size = int(asked.headers["Content-Length"])

    def readable(self) -> bool:
        """Return True."""
        return True

    def seekable(self) -> bool:
        """Return True."""
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move to `offset` from the start, the place or the end, and return the place."""
        self.at = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.at, io.SEEK_END: self.size}[whence]
        return self.at

    def tell(self) -> int:
        """Return the place."""
        return self.at

    def readinto(self, buffer: Any) -> int:  # noqa: ANN401 - a writable buffer
        """Fill `buffer` from the place, and return how many bytes there were."""
        last = min(self.at + len(buffer), self.size) - 1
        if last < self.at:
            return 0
        asked = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{last}"})
        with urllib.request.urlopen(asked, timeout=TIMEOUT_S) as given:  # noqa: S310
            if given.status != PARTIAL_CONTENT:
                raise OSError(f"{self.url} does not serve byte ranges")
            data = given.read()
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


@cache
def _archive(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(Ranged(url), READ_AHEAD))


def open_url(url: str) -> BinaryIO:
    """Open `url`; with a fragment, that member of the ZIP archive it names."""
    archive, _, member = url.partition("#")
    if not archive.startswith("https://"):
        raise ValueError(f"only https URLs are fetched, got {url}")
    found = _archive(archive).open(member) if member else urllib.request.urlopen(archive, timeout=TIMEOUT_S)  # noqa: S310
    return cast(BinaryIO, found)


def public_files(network: Literal["online", "offline"], open_: Callable[[str], BinaryIO] = open_url) -> dict[str, Path]:
    """Return the public files in the data cache by manifest and path, downloading what is missing when `online`."""
    from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch

    found: dict[str, Path] = {}
    for name in MANIFESTS:
        manifest = DataManifest.load(Path(__file__).resolve().parent / "manifests" / f"{name}.yaml")
        # A blob that was cut short or changed since it was fetched is found here, before the engine starts.
        held = fetch(manifest, cache_root=default_cache_root(), opener=open_, verify="full", network=network)
        found |= {f"{name}/{path}": place for path, place in held.items()}
    return found


def cells(files: Mapping[str, Path]) -> list[Cell]:
    """Return every cell, the public ones first.

    Raises:
        SystemExit: the manifest's videos are not those that `chosen` returns.
    """
    annotations: dict[str, Any] = {}
    for name, path in files.items():
        if name.startswith(PERCEPTION) and path.suffix == ".zip":
            with zipfile.ZipFile(path) as held:
                for member in (m for m in held.namelist() if m.endswith(".json")):
                    annotations |= json.loads(held.read(member))
    landscape, upright = chosen(annotations)
    here = {n for n in files if n.startswith(PERCEPTION) and n.endswith(".mp4")}
    if here != {c.source for c in (*landscape, *upright)}:
        raise SystemExit(
            f"the manifest's videos and the chosen ones differ in {here ^ {c.source for c in (*landscape, *upright)}}"
        )
    doors = []
    for name, frames in DOORS.items():
        [video] = (n for n in files if n.startswith(f"{name}/") and n.endswith(".avi"))
        [notes] = (p for n, p in files.items() if n.startswith(f"{name}/") and n.endswith(".yml"))
        events = door_events(notes.read_text())
        doors.append(Clip(name, name, SMALL, frames / DOOR_RATE, events, DOOR, "video", source=video))
    return public_cells(landscape, upright, doors) + made_up_cells()


def in_env() -> tuple[list[str], dict[str, str]]:
    """Return the command that runs this file in the backend's env, built if need be, and its environment variables."""
    from senselab._api.packaged import CATALOGUE  # noqa: F401 - fills the registry
    from senselab_core.kernel.declare import REGISTRY
    from senselab_core.runtime.call import packaged
    from senselab_core.runtime.launch import launch, worker_variables
    from senselab_core.runtime.profiles import ExecutionProfile

    [backend] = REGISTRY.backends("video.localize_events")
    profile = ExecutionProfile.load(Path(os.environ["SENSELAB_TEST_PROFILE"]))
    python = packaged().open_env(backend, profile, "cuda").python
    env = launch(python, worker_variables(backend, {})).variables
    return [str(python), "-I", str(Path(__file__).resolve())], dict(env)


def measure(  # noqa: PLR0913 - the files, what is asked and how the env is run
    out: Path,
    work: Path,
    files: Mapping[str, Path],
    command: Sequence[str],
    env: Mapping[str, str],
    *,
    few: bool = False,
) -> bool:
    """Write the clips, answer them and return whether each was; `command` runs this file's steps in the backend's env.

    `few` asks the clips of `smoke` alone.
    """
    from senselab._api.packaged import CATALOGUE  # noqa: F401 - fills the registry
    from senselab.video.tasks.localize_events.api import LocalizeEventsParams, packaged_settings
    from senselab.video.tasks.localize_events.vllm_backend import VllmParams
    from senselab_core.kernel.declare import REGISTRY
    from senselab_core.kernel.wire import wire_form
    from senselab_core.runtime import video_io
    from senselab_core.runtime.call import packaged

    settings = packaged_settings()
    kept = (settings.fps, settings.window.length_s, settings.window.hop_s)
    if kept != (FPS, WINDOW_S, HOP_S):
        raise SystemExit(f"the packaged rate, window and hop are {kept}, not this script's {(FPS, WINDOW_S, HOP_S)}")
    asked = smoke(cells(files)) if few else cells(files)
    clips = {clip.file: clip for cell in asked for clip in cell.clips}
    heard = {clip.unit: clip.source for cell in asked for clip in cell.clips if cell.sound}
    made = work / "clips"
    made.mkdir(parents=True, exist_ok=True)

    def source(name: str) -> str:
        return str(files[name]) if name else ""

    sounds = {unit: str(made / f"{unit}.npy") for unit in heard}
    jobs: list[dict[str, Any]] = [
        {"clip": c, "path": str(made / c.file), "source": source(c.source)} for c in clips.values()
    ]
    jobs += [{"rate": settings.audio_rate, "path": sounds[u], "source": source(s)} for u, s in heard.items()]
    begun = time.monotonic()
    (work / "jobs.json").write_text(json.dumps(jobs))
    subprocess.run([*command, "make", str(work / "jobs.json")], env=dict(env), check=True, timeout=3600)
    print(f"{len(jobs)} files in {time.monotonic() - begun:.0f} s", flush=True)
    forms = {}
    for name in clips:
        video = video_io.open_video(made / name)
        forms[name] = wire_form(video.model_copy(update={"stamp": video_io.stamp(video.source)}))
    asks = {
        "instruction": "List every interval in which one of the labels below occurs.",
        "labels": labels(),
    }
    params = LocalizeEventsParams.model_validate(asks).model_dump(mode="json")
    given = {label["name"]: [label] for label in params["labels"]}
    [backend] = REGISTRY.backends("video.localize_events")
    entry = packaged().catalogue.backend_entry(backend)
    assert entry is not None
    engine = VllmParams().settings.model_dump(mode="json")
    request = {
        "out": str(out),
        "about": {
            "commit": os.environ.get("SHA"),
            "gpu": os.environ.get("GPU_NAME"),
            "model": f"{entry.id}@{entry.revision}",
            "engine_settings": engine,
            "task": f"{backend.task}, prompt {settings.prompt.version}",
            "gap_s": settings.gap_s,
        },
        "init": {"device": "cuda", "model": {"source": "hf", "id": entry.id, "identity": entry.revision}},
        "params": {**params, "backend_params": {"settings": engine}},
        "labels": given,
        "audio_rate": settings.audio_rate,
        "forms": forms,
        "sounds": sounds,
        "cells": [asdict(c) for c in asked],
    }
    (work / "request.json").write_text(json.dumps(request))
    ended = subprocess.run([*command, "answer", str(work / "request.json")], env=dict(env), check=False)
    return ended.returncode == 0 and out.is_file() and answered(json.loads(out.read_text()))


def answered(found: Mapping[str, Any]) -> bool:
    """Return whether the run came to its end with a reply to every window."""
    clips = [a for cell in found["cells"] for a in cell["answers"]]
    for clip in clips:
        why = [clip["error"]] if "error" in clip else [w["error"] for w in clip["windows"] if w["rows"] is None]
        if why:
            print(f"{clip['file']} was not answered: {why[0]}", flush=True)
    return bool(found["complete"]) and all(
        "error" not in a and a["windows"] and all(w["rows"] is not None for w in a["windows"]) for a in clips
    )


def main() -> int:
    """Run one step and return its exit code."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("fetch")
    whole = steps.add_parser("measure")
    whole.add_argument("out", type=Path)
    whole.add_argument("work", type=Path)
    whole.add_argument("--smoke", action="store_true")
    for name in ("make", "answer"):
        steps.add_parser(name).add_argument("file", type=Path)
    args = parser.parse_args()
    if args.step == "make":
        with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            list(pool.map(make, json.loads(args.file.read_text())))
        return 0
    if args.step == "answer":
        answer(json.loads(args.file.read_text()))
        return 0
    if args.step == "fetch":
        files = public_files("online")
        print(f"{len(files)} files in the data cache; {len(cells(files))} cells")
        return 0
    files = public_files("offline")
    command, env = in_env()
    args.work.mkdir(parents=True, exist_ok=True)
    return 0 if measure(args.out.resolve(), args.work.resolve(), files, command, env, few=args.smoke) else 1


if __name__ == "__main__":
    sys.exit(main())
