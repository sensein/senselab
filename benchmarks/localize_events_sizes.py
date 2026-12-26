"""Measure where `video.localize_events` places events, by frame size, rate, window length and position in the window.

    python benchmarks/localize_events_sizes.py measure OUT.json WORK_DIR [--public VIDEO ANNOTATIONS] [--smoke]
    python benchmarks/localize_events_sizes.py report OUT.json

`measure` writes the clips in the backend's own env, answers them there with one engine at the packaged settings, and
writes OUT.json: a summary and every reply per cell. The file is written again after each cell, without the summaries
until the end (`complete`); `report` adds them to a file that a stopped run left. A poor score fails nothing; the exit
code is 1 when a cell was not answered whole. Each cell changes one thing from the packaged rate and window at 640x360.

`--public` names a video and its KPF activity annotations (`manifests/meva-school-g419-door.yaml`).

`--smoke` asks three clips and one window of the public video instead, to show that every step runs.

`make` and `answer` are the steps in the backend's env, called by `measure`. That env holds the worker's modules
alone, so the clip generator is loaded by its path in this checkout.
"""

import argparse
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import numpy

NS = 1_000_000_000
EVENT_S = 3.0
LAYOUTS = 12
"""The event layouts of a cell; each has two events half a window apart, so a cell's starts cover its window evenly."""
EMPTY = 2
"""The layouts of a cell with no event."""
VARIANTS = ({"crf": 18, "bar_phase": 0}, {"crf": 28, "bar_phase": 37})
"""Each layout is written once with each: the same events, small differences in the picture."""
SIZE, FPS, WINDOW_S, HOP_S = (640, 360), "2", 30.0, 20.0
"""The packaged rate, window and hop, at the size the others are compared with."""
LANDSCAPE = (SIZE, (736, 416), (854, 480), (960, 540))
PORTRAIT = ((360, 640), (416, 736), (480, 854))
STRIP = (960, 256)
"""About the area of 640x360 with the long side of 960x540: tells the area from the side's length."""
RATES_AND_WINDOWS = (("2", 20.0), ("4", 20.0), ("6", 20.0), ("4", 30.0), ("6", 30.0), ("2", 58.0))
LONG_S, LONG_VIDEOS, LONG_EVENTS = 110.0, 3, 10
TOLERANCE_S, TIOU = 1.0, 0.5
DOOR = ("door", "a person comes in or goes out through the door")
DOOR_ACTIVITIES = (
    "person_opens_facility_door",
    "person_enters_scene_through_structure",
    "person_exits_scene_through_structure",
)
PUBLIC_RATE = 30
BINS = 4
"""The parts of the window that the signed errors are grouped by."""

Span = tuple[float, float]


def generator() -> ModuleType:
    """Return `senselab.testing.event_video`, loaded from its file: the backend's env does not hold it."""
    name = "localize_events_sizes_event_video"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "packages/senselab/src/senselab/testing/event_video.py"
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        sys.modules[name] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules[name]


class Clip(NamedTuple):
    """One file: its events, and what is written to make it."""

    file: str
    size: tuple[int, int]
    seconds: float
    events: tuple[Span, ...]
    layout: int
    variant: int


@dataclass(frozen=True)
class Cell:
    """One setting and the clips asked at it."""

    name: str
    size: tuple[int, int]
    seconds: float
    fps: str
    sound: bool
    clips: tuple[Clip, ...]
    joined: bool = False
    """Whether each file is cut into the packaged windows and their replies joined, as the pipeline does."""


def _named(size: tuple[int, int]) -> str:
    return f"{size[0]}x{size[1]}"


def windows(size: tuple[int, int], seconds: float) -> tuple[Clip, ...]:
    """Return a cell's single-window clips: `LAYOUTS` of two events and `EMPTY` of none, each in every variant."""
    placed = generator().spread(seconds, 2 * LAYOUTS, EVENT_S)
    layouts = [(placed[i], placed[i + LAYOUTS]) for i in range(LAYOUTS)] + [()] * EMPTY
    stem = f"{_named(size)}-{seconds:g}s"
    return tuple(
        Clip(f"{stem}-{i}-{v}.mkv", size, seconds, events, i, v)
        for i, events in enumerate(layouts)
        for v in range(len(VARIANTS))
    )


def long_videos(size: tuple[int, int]) -> tuple[Clip, ...]:
    """Return the videos longer than a window, their events' starts shifted from one to the next."""
    found = []
    for i in range(LONG_VIDEOS):
        starts = [round(2 + 10.4 * k + 3.4 * i, 1) for k in range(LONG_EVENTS)]
        events = tuple((s, round(s + EVENT_S, 1)) for s in starts)
        found.append(Clip(f"{_named(size)}-long-{i}.mkv", size, LONG_S, events, i, 0))
    return tuple(found)


def cells(public: Sequence[Span] = (), public_s: float = 0.0) -> list[Cell]:
    """Return every cell, those the size's limit is read from first; the public video's when `public` has events."""
    made = [Cell(f"{_named(s)}, silent", s, WINDOW_S, FPS, False, windows(s, WINDOW_S)) for s in LANDSCAPE]
    made += [
        Cell(f"{_named(s)}, joined windows", s, LONG_S, FPS, False, long_videos(s), joined=True) for s in LANDSCAPE
    ]
    made += [Cell(f"{_named(s)}, silent", s, WINDOW_S, FPS, False, windows(s, WINDOW_S)) for s in (*PORTRAIT, STRIP)]
    made += [
        Cell(f"{_named(SIZE)}, silent, {fps} fps, {seconds:g} s", SIZE, seconds, fps, False, windows(SIZE, seconds))
        for fps, seconds in RATES_AND_WINDOWS
    ]
    made += [Cell(f"{_named(s)}, with the tone", s, WINDOW_S, FPS, True, windows(s, WINDOW_S)) for s in LANDSCAPE]
    if public:
        made += [
            Cell(
                f"{_named(s)}, public video, joined windows",
                s,
                public_s,
                FPS,
                False,
                (Clip(f"{_named(s)}-public.mkv", s, public_s, tuple(public), 0, 0),),
                joined=True,
            )
            for s in LANDSCAPE
        ]
    return made


def smoke(asked: Sequence[Cell]) -> list[Cell]:
    """Return a few of `asked`: two silent, one with the tone, and one window of the public video if there is one."""
    first = asked[0]
    tone = next(c for c in asked if c.sound)
    few = [replace(first, clips=first.clips[:2]), replace(tone, clips=tone.clips[:1])]
    for cell in (c for c in asked if "public" in c.name):
        [whole] = cell.clips
        events = tuple(e for e in whole.events if e[1] <= WINDOW_S)
        clip = whole._replace(file=f"smoke-{whole.file}", seconds=WINDOW_S, events=events)
        return [*few, replace(cell, seconds=WINDOW_S, clips=(clip,))]
    return few


def door_events(annotations: str) -> list[Span]:
    """Return when the door is used, in seconds: the `DOOR_ACTIVITIES` of a KPF file, those within 1 s joined."""
    row = re.compile(r"'act2': \{'(\w+)'.*'timespan': \[\{'tsr0': \[(\d+), (\d+)\]\}\]\}\}\s*$", re.MULTILINE)
    spans = sorted((int(a), int(b)) for name, a, b in row.findall(annotations) if name in DOOR_ACTIVITIES)
    joined: list[list[int]] = []
    for start, end in spans:
        if joined and start - joined[-1][1] <= PUBLIC_RATE:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end])
    return [(a / PUBLIC_RATE, b / PUBLIC_RATE) for a, b in joined]


# --- in the backend's env


def make(job: Mapping[str, Any]) -> None:
    """Write one clip, or the public video at one size."""
    path, size, public = Path(job["path"]), tuple(job["size"]), job["public"]
    if public is None:
        events = tuple((a, b) for a, b in job["events"])
        video = generator().EventVideo(size=size, seconds=job["seconds"], events=events, **VARIANTS[job["variant"]])
        generator().write(video, path)
        return
    import av

    with av.open(public) as source, av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=PUBLIC_RATE, options={"crf": "18", "preset": "veryfast"})
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for i, frame in enumerate(source.decode(video=0)):
            if i >= round(job["seconds"] * PUBLIC_RATE):
                break
            small = frame.reformat(width=size[0], height=size[1], format="yuv420p")
            small.pts, small.time_base = round(i * 1000 / PUBLIC_RATE), Fraction(1, 1000)
            out.mux(stream.encode(small))
        out.mux(stream.encode())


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


def _sound(clip: Clip, rate: int) -> dict[str, Any]:
    tone = generator().EventVideo(size=clip.size, seconds=clip.seconds, events=clip.events).tone(rate)
    return {
        "format": "audio@3.0",
        "groups": {"audio": {"sampling_rate": float(rate), "data": tone[None, :]}},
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

    out, asked = (
        Path(request["out"]),
        [Cell(**{**c, "clips": tuple(Clip(*x) for x in c["clips"])}) for c in request["cells"]],
    )
    state = worker.load(request["init"])
    begun = time.monotonic()
    recorder = Recorder(state.started(request["params"]["backend_params"]["settings"]))
    found: dict[str, Any] = {**request["about"], "engine_start_s": round(time.monotonic() - begun, 1)}
    found |= {"complete": False, "cells": []}
    first = asked[0].clips[0]
    warm = {"id": "warm", "inputs": {"video": request["forms"][first.file], "audio": SILENT}}
    _ask(worker, state, warm, {**request["params"], "fps": asked[0].fps})
    for cell in asked:
        labels = request["labels"]["public" if "public" in cell.name else "square"]
        params = {**request["params"], "fps": cell.fps, "labels": labels}
        answers = []
        for clip in cell.clips:
            noted: dict[str, Any] = {**clip._asdict(), "windows": []}
            answers.append(noted)
            begun = time.monotonic()
            try:
                audio = _sound(clip, request["audio_rate"]) if cell.sound else SILENT
                for span, form in _cut(state, request["forms"][clip.file], cell.joined):
                    recorder.asked.clear()
                    item = {"id": f"{clip.file}@{span[0]:g}", "inputs": {"video": form, "audio": audio}}
                    window = {"span": span, **_ask(worker, state, item, params)}
                    within = [(a - span[0], b - span[0]) for a, b in clip.events]
                    for asked_window in recorder.asked:
                        pictures = asked_window.pop("pictures")
                        if len(recorder.asked) == 1 and "public" not in cell.name:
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


# --- scoring


def tiou(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the intersection over the union of two spans."""
    both = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    return both / ((a[1] - a[0]) + (b[1] - b[0]) - both) if both else 0.0


def judged(events: Sequence[Span], rows: Sequence[Sequence[float]], length_s: float) -> dict[str, Any]:
    """Return the counts of one reply against its events.

    `made_up` are the rows no event overlaps. Each event is compared with the row that overlaps it most (the first of
    equals): `edges` of them have both edges within `TOLERANCE_S`, `tiou` an overlap of at least `TIOU`, and `errors`
    holds the position of the event's start in the window (0 to 1) and the row's start and end less the event's.
    """
    edges = matched = 0
    errors = []
    for event in events:
        row = max(rows, key=lambda r: tiou(event, r), default=None)
        if row is None or not tiou(event, row):
            continue
        off = [round(row[0] - event[0], 3), round(row[1] - event[1], 3)]
        edges += max(map(abs, off)) <= TOLERANCE_S
        matched += tiou(event, row) >= TIOU
        errors.append([round(event[0] / length_s, 3), *off])
    made_up = sum(not any(tiou(e, r) for e in events) for r in rows)
    return {"events": len(events), "edges": edges, "tiou": matched, "made_up": made_up, "errors": errors}


def by_position(errors: Sequence[Sequence[float]]) -> list[dict[str, Any]]:
    """Return the signed errors in each of `BINS` equal parts of the window: how many, and their medians."""
    found = []
    for k in range(BINS):
        here = [e for e in errors if k <= e[0] * BINS < k + 1]
        part: dict[str, Any] = {"from": k / BINS, "to": (k + 1) / BINS, "events": len(here)}
        if here:
            part |= {
                f"median_{edge}_error_s": round(statistics.median(e[i] for e in here), 2)
                for i, edge in ((1, "start"), (2, "end"))
            }
            part["least_start_error_s"], part["most_start_error_s"] = min(e[1] for e in here), max(e[1] for e in here)
        found.append(part)
    return found


def repeated_start(answers: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Return the start time given for the most layouts and how many; the layouts' events all start at other times."""
    starts: dict[float, set[int]] = {}
    for a in answers:
        for row in a["windows"][0]["rows"] or [] if a["windows"] else []:
            starts.setdefault(round(row[0], 1), set()).add(a["layout"])
    if not starts:
        return None
    at = max(starts, key=lambda s: (len(starts[s]), -s))
    return {"start_s": at, "layouts": len(starts[at]), "of": len({a["layout"] for a in answers})}


def variants_apart(answers: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Return how many layouts got replies that differ between the variants: in the row count or an edge over 1 s."""
    by: dict[int, list[Any]] = {}
    for a in answers:
        by.setdefault(a["layout"], []).append(a["windows"][0]["rows"] if a["windows"] else None)
    pairs = [p for p in by.values() if len(p) == len(VARIANTS) and None not in p]
    apart = sum(
        len(a) != len(b)
        or any(abs(x - y) > TOLERANCE_S for r, s in zip(a, b, strict=True) for x, y in zip(r, s, strict=True))
        for a, b in pairs
    )
    return {"differ": apart, "of": len(pairs)}


def _joined(answered: Mapping[str, Any], gap_s: float) -> list[list[float]]:
    """Return a video's rows after `signal.merge_windows`, a window without a reply counted as empty."""
    from senselab.signal.tasks.merge_windows import merge
    from senselab_core.kernel.results import Intervals

    def intervals(clock: str, rows: Sequence[Sequence[float]]) -> Intervals:
        start, end = (numpy.array([round(r[i] * NS) for r in rows], dtype=numpy.int64) for i in (0, 1))
        label = numpy.array(["event"] * len(rows), dtype=str)
        return Intervals(start_ns=start, end_ns=end, label=label, clock_id=clock, time_step_ns=NS // 10)

    given = answered["windows"]
    spans = intervals("video", [w["span"] for w in given])
    merged = merge([intervals(f"w{i}", w["rows"] or []) for i, w in enumerate(given)], spans, round(gap_s * NS), 0)
    assert isinstance(merged, Intervals)
    return [[int(a) / NS, int(b) / NS] for a, b in zip(merged.start_ns, merged.end_ns, strict=True)]


def _total(counts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {k: sum(c[k] for c in counts) for k in ("events", "edges", "tiou", "made_up")}
    errors = sorted(e for c in counts for e in c["errors"])
    return {**found, "error_by_position": by_position(errors), "errors": errors}


def _clipped(events: Sequence[Span], span: Span) -> list[Span]:
    parts = [(max(a, span[0]) - span[0], min(b, span[1]) - span[0]) for a, b in events]
    return [(a, b) for a, b in parts if b > a]


def summary(cell: Mapping[str, Any], gap_s: float) -> dict[str, Any]:
    """Return a cell's counts, tokens and times; a joined cell's also after its windows are joined."""
    answers = cell["answers"]
    windows_ = [(a, w) for a in answers for w in a["windows"]]
    asked = [q for _, w in windows_ for q in w["asked"]]
    replies = [
        (_clipped(a["events"], w["span"]), w["rows"], w["span"][1] - w["span"][0])
        for a, w in windows_
        if w["rows"] is not None
    ]
    minutes = sum(w["span"][1] - w["span"][0] for _, w in windows_) / 60
    footage = sum(a["seconds"] for a in answers) / 60
    empty = [rows for events, rows, _ in replies if not events]

    def most(key: str) -> int | None:
        return max((q[key] for q in asked if key in q), default=None)

    found: dict[str, Any] = {
        "windows": len(windows_),
        "unanswered": sum(w["rows"] is None for _, w in windows_) + sum("error" in a for a in answers),
        "split_windows": sum(q.get("raised", "").startswith("Refused:") for q in asked),
        "wrong_frames_sent": sum(q.get("wrong_frames", 0) for q in asked),
        "each_window": _total([judged(*r) for r in replies]),
        "windows_without_events": {"windows": len(empty), "with_made_up_events": sum(bool(rows) for rows in empty)},
        "most_rows_in_a_reply": max((len(rows) for _, rows, _ in replies), default=None),
        "tokens": {k: most(k) for k in ("video_tokens", "prompt_tokens", "reply_tokens")},
        "engine_s_per_minute_of_window": round(sum(q["seconds"] for q in asked) / minutes, 3) if minutes else None,
        "seconds_per_minute_of_video": round(sum(a["seconds_taken"] for a in answers) / footage, 3)
        if footage
        else None,
    }
    if cell["joined"]:
        whole = [a for a in answers if a["windows"]]
        rows = [_joined(a, gap_s) for a in whole]
        found["joined"] = {
            **_total([judged(a["events"], r, a["seconds"]) for a, r in zip(whole, rows, strict=True)]),
            "rows": rows,
        }
    else:
        found |= {"repeated_start": repeated_start(answers), "variants": variants_apart(answers)}
    return found


def report(path: Path) -> bool:
    """Add each cell's summary to the file at `path`, print a table, and return whether every clip was answered."""
    found = json.loads(path.read_text())
    whole = bool(found["complete"])
    print(
        "cell | made up | both edges within 1 s | tIoU 0.5 | median start error by quarter, s | repeated start "
        "| variants differ | video tokens | s per min"
    )
    for cell in found["cells"]:
        made = cell["summary"] = summary(cell, found["gap_s"])
        whole = whole and not made["unanswered"]
        for name in ("each_window", "joined") if cell["joined"] else ("each_window",):
            counts = made[name]
            again, apart = made.get("repeated_start"), made.get("variants")
            row = [
                cell["name"] if name == "each_window" else f"{cell['name']}: after joining",
                counts["made_up"],
                f"{counts['edges']} of {counts['events']}",
                f"{counts['tiou']} of {counts['events']}",
                [p.get("median_start_error_s") for p in counts["error_by_position"]],
                f"{again['start_s']} s, {again['layouts']} of {again['of']}" if again else "",
                f"{apart['differ']} of {apart['of']}" if apart else "",
                made["tokens"]["video_tokens"],
                made["seconds_per_minute_of_video"],
            ]
            print(" | ".join(map(str, row)))
    _write(path, found)
    return whole


# --- on the host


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
    public: tuple[Path, Path] | None,
    command: Sequence[str],
    env: Mapping[str, str],
    *,
    few: bool = False,
) -> bool:
    """Write the clips, answer them and report; `command` runs this file's steps in the backend's env with `env`.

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
    events = [] if public is None else door_events(public[1].read_text())
    asked = cells(events, 8994 / PUBLIC_RATE)
    asked = smoke(asked) if few else asked
    files = {clip.file: clip for cell in asked for clip in cell.clips}
    clips = work / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    jobs = [
        {
            **c._asdict(),
            "path": str(clips / c.file),
            "public": str(public[0]) if public and "public" in c.file else None,
        }
        for c in files.values()
    ]
    begun = time.monotonic()
    (work / "jobs.json").write_text(json.dumps(jobs))
    subprocess.run([*command, "make", str(work / "jobs.json")], env=dict(env), check=True, timeout=3600)
    print(f"{len(jobs)} clips in {time.monotonic() - begun:.0f} s", flush=True)
    forms = {}
    for name in files:
        video = video_io.open_video(clips / name)
        forms[name] = wire_form(video.model_copy(update={"stamp": video_io.stamp(video.source)}))
    instruction = "List every interval in which one of the labels below occurs."

    def params(label: str, definition: str) -> dict[str, Any]:
        given = {"instruction": instruction, "labels": {label: definition}}
        return LocalizeEventsParams.model_validate(given).model_dump(mode="json")

    square, door = params(generator().LABEL, generator().DEFINITION), params(*DOOR)
    [backend] = REGISTRY.backends("video.localize_events")
    entry = packaged().catalogue.backend_entry(backend)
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
            "public_events": events,
        },
        "init": {"device": "cuda", "model": {"source": "hf", "id": entry.id, "identity": entry.revision}},
        "params": {**square, "backend_params": {"settings": engine}},
        "labels": {"square": square["labels"], "public": door["labels"]},
        "audio_rate": settings.audio_rate,
        "forms": forms,
        "cells": [asdict(c) for c in asked],
    }
    (work / "request.json").write_text(json.dumps(request))
    ended = subprocess.run([*command, "answer", str(work / "request.json")], env=dict(env), check=False)
    return out.is_file() and report(out) and ended.returncode == 0


def main() -> int:
    """Run one step and return its exit code."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    whole = steps.add_parser("measure")
    whole.add_argument("out", type=Path)
    whole.add_argument("work", type=Path)
    whole.add_argument("--public", type=Path, nargs=2, metavar=("VIDEO", "ANNOTATIONS"))
    whole.add_argument("--smoke", action="store_true")
    for name in ("report", "make", "answer"):
        steps.add_parser(name).add_argument("file", type=Path)
    args = parser.parse_args()
    if args.step == "make":
        with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            list(pool.map(make, json.loads(args.file.read_text())))
        return 0
    if args.step == "answer":
        answer(json.loads(args.file.read_text()))
        return 0
    if args.step == "report":
        return 0 if report(args.file) else 1
    command, env = in_env()
    public = None if args.public is None else (args.public[0].resolve(), args.public[1].resolve())
    args.work.mkdir(parents=True, exist_ok=True)
    return 0 if measure(args.out.resolve(), args.work.resolve(), public, command, env, few=args.smoke) else 1


if __name__ == "__main__":
    sys.exit(main())
