"""The requests `video.localize_events` sends for items at a constant frame rate, digested case by case.

`python localize_requests_fixture.py` prints the digests of the installed `senselab` as JSON, without the refused items.
"""

import hashlib
import itertools
import json
from collections.abc import Iterator, Mapping
from dataclasses import replace
from fractions import Fraction
from typing import Any

import numpy
from senselab.multimodal import frames
from senselab.multimodal.vllm_engine import Refused
from senselab.video.tasks.localize_events import vllm as worker
from senselab_worker.units import frame_at

NS = 1_000_000_000
COUNT = 121
ENGINE_FRAMES = 40
"""The most frames the engine here takes in one window, so long items are halved."""
MIN_WINDOW_S = 0.1
RATES = ("24000/1001", "15", "24", "25", "30000/1001", "30", "60000/1001")
TICKS = {"ns": Fraction(1, NS), "ms": Fraction(1, 1000), "600": Fraction(1, 600), "90k": Fraction(1, 90000)}
CUTS = {"whole": 0, "frame-5": 5, "frame-1003": 1003}
"""The first frame of each item: a whole video, or a clip that starts 5 ms before that frame of its source."""
DIVISORS = (1, 2, 3, 7)


class Indices:
    """A frame reader of one timeline whose pixels are the frames' indices."""

    def __init__(self, line: frames.Timeline) -> None:
        """Read `line`."""
        self.line = line

    def timeline(self, video: Mapping[str, Any]) -> frames.Timeline:  # noqa: ARG002
        """Return the timeline."""
        return self.line

    def pixels(self, video: Mapping[str, Any], indices: numpy.ndarray) -> numpy.ndarray:  # noqa: ARG002
        """Return the indices asked, each as a frame of one pixel."""
        return numpy.asarray(indices, dtype=numpy.int64).reshape(-1, 1, 1)


class Recorder(worker.StubEngine):
    """An engine that keeps every window it is sent and refuses one of more than `limit` frames."""

    def __init__(self, limit: int = ENGINE_FRAMES, reply: str = "[]") -> None:
        """Take `limit` frames and answer `reply`."""
        self.limit, self.reply = limit, reply
        self.windows: list[worker.Window] = []

    def answer(self, window: worker.Window) -> str:
        """Keep `window`, its frames as their indices; return the reply."""
        self.windows.append(replace(window, frames=window.frames.ravel()))
        if len(window.frames) > self.limit:
            raise Refused(f"{len(window.frames)} frames")
        return self.reply


def sent(
    line: frames.Timeline, fps: str | None, engine: Recorder, min_window_s: float = MIN_WINDOW_S, audio: bool = True
) -> dict[str, Any]:
    """Return the worker's result for an item with timeline `line`, asked at `fps`.

    With `audio`, its counted audio is over the item's span; without, an absent one is given.
    """
    end = line.on_source()[1][1]
    audio_value: dict[str, Any] = (
        {
            "format": "audio@5.0",
            "groups": {
                "audio": {
                    "sampling_rate": float(engine.audio_rate),
                    "data": numpy.arange(frame_at(end, engine.audio_rate), dtype=numpy.float32)[None, :],
                }
            },
            "anchor": {"clock_id": "a", "absolute_start_ns": None},
        }
        if audio
        else {"format": "absent@1.0", "cause_class": "content", "cause": "no-audio"}
    )
    params: dict[str, Any] = {
        "instruction": "List them.",
        "labels": [{"name": "square", "definition": "a square"}, {"name": "tone", "definition": "a beep"}],
        "point_labels": ["tone"],
        "prompt": {
            "head": "{win} s",
            "head_without_audio": "{win} s, silent",
            "rules": "{example}",
            "points": "{point}",
        },
        "fps": fps,
        "min_window_s": min_window_s,
        "max_new_tokens": 8,
        "strict": True,
        "audio_tolerance_s": 0.1,
        "reply_resolution_s": 0.1,
        "backend_params": {"settings": {}},
    }
    state = worker.State(None, None, Indices(line))  # type: ignore[arg-type]
    state.engine, state.settings = engine, {}
    item = {"id": "a", "inputs": {"video": {"anchor": {"clock_id": "v"}}, "audio": audio_value}}
    [result] = worker.handle(state, [item], params)
    return result


def digest(windows: list[worker.Window]) -> str:
    """Return the digest of everything the engine was asked."""
    found = hashlib.sha256()
    for w in windows:
        audio = None if w.audio is None else hashlib.sha256(w.audio.tobytes()).hexdigest()
        asked = [w.prompt, w.schema, w.frames.tolist(), str(w.fps), audio, w.max_new_tokens, sorted(w.points)]
        found.update(json.dumps(asked).encode())
    return found.hexdigest()[:16]


def cases() -> Iterator[tuple[str, frames.Timeline, list[str | None]]]:
    """Yield each item's name, timeline and the rates it is asked at: none, and its own over each of `DIVISORS`."""
    for rate_text, tick, cut, declared in itertools.product(RATES, TICKS, CUTS, (True, False)):
        rate, first = Fraction(rate_text), CUTS[cut]
        step = TICKS[tick] * NS
        times = [round(round(i * NS / rate / step) * step) for i in range(first, first + COUNT)]
        stated = rate if declared else None
        line = frames.timeline_of(times, stated)
        if first:
            line = frames.clip_timeline(times, (times[0] - 5_000_000, times[-1] + round(NS / rate)), rate=stated)
        name = f"{rate_text}|{tick}|{cut}|{'declared' if declared else 'undeclared'}"
        yield name, line, [None, *(str(rate / d) for d in DIVISORS)]


def digests() -> dict[str, str]:
    """Return the digest of each item's requests over its rates, an item refused at any rate left out."""
    found = {}
    for name, line, rates in cases():
        engine = Recorder()
        if all("outputs" in sent(line, fps, engine) for fps in rates):
            found[name] = digest(engine.windows)
    return found


if __name__ == "__main__":
    print(json.dumps(digests(), indent=0))
