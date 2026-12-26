"""`benchmarks/localize_events_times.py`: which clips it asks and how it gets and makes them."""

import ast
import importlib.util
import io
import json
import sys
import zipfile
from email.message import Message
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE  # noqa: F401 - fills the registry
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.fetch import DataManifest

pytestmark = pytest.mark.logic

BENCHMARKS = Path(__file__).resolve().parents[4] / "benchmarks"
ENCODER_CACHE = 25_088
"""The most video tokens the packaged engine takes of one video."""


def _module(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, BENCHMARKS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


times = _module("localize_events_times")


def _public(unit: str, label: str = "opening", seconds: float = 25.0) -> Any:  # noqa: ANN401 - the script's
    events = ((1.0, 3.0), (6.0, 8.0))
    return times.Clip(unit, unit, times.SMALL, seconds, events, label, "video", source=f"m/{unit}.mp4", split="valid")


def _cells() -> list[Any]:
    made: list[Any] = times.made_up_cells()
    return [
        *times.public_cells([_public("a")], [_public("b")], [_public("c", times.DOOR, 300.0)]),
        *made,
    ]


def test_every_window_fits_one_request() -> None:
    """The engine splits none: the video tokens of each are within its encoder's cache."""
    for cell in _cells():
        for clip in cell.clips:
            seconds = min(clip.seconds, times.WINDOW_S) if cell.joined else clip.seconds
            pairs = numpy.ceil(seconds * float(Fraction(cell.fps)) / 2)
            assert pairs * round(clip.size[0] / 32) * round(clip.size[1] / 32) <= ENCODER_CACHE, cell.name


def test_a_file_name_stands_for_one_clip() -> None:
    """Cells share a file only for the same picture, and their names differ."""
    asked = _cells()
    assert len({c.name for c in asked}) == len(asked)
    files: dict[str, Any] = {}
    for clip in (clip for cell in asked for clip in cell.clips):
        assert files.setdefault(clip.file, clip) == clip


def test_made_up_events_differ_in_length_and_lie_apart_in_the_clip() -> None:
    """One length for all events of a clip is a rare chance, not the rule."""
    clips = {c.file: c for cell in times.made_up_cells() for c in cell.clips}.values()
    assert all(0 <= a < b <= c.seconds for c in clips for a, b in c.events)
    several = [c for c in clips if len(c.events) > 1]
    gaps = [b[0] - a[1] for c in several for a, b in zip(c.events, c.events[1:], strict=False)]
    assert min(gaps) >= times.GAP_S - 0.11
    lengths = [[round(b - a, 1) for a, b in c.events] for c in several]
    assert sum(len(set(n)) == 1 for n in lengths) < len(several) / 5


def test_the_clips_with_and_without_an_event_under_way_are_the_same_layouts() -> None:
    """Only the first event differs, and it is on when the clip starts."""
    cells = {c.name: c.clips for c in times.made_up_cells()}
    for cut, later in zip(cells["event under way, 640x360"], cells["no event under way, 640x360"], strict=True):
        assert cut.unit == later.unit and cut.phase == later.phase
        assert cut.events[0][0] == 0 and cut.events[1:] == later.events


HOST = {"Ranged", "_archive", "open_url", "public_files", "cells", "in_env", "measure"}
"""The script's host-only parts, which may import all of senselab."""


def test_the_steps_in_the_backends_env_import_only_what_it_holds() -> None:
    """Outside `HOST`, the script and the generator import the backend's worker modules, the worker runtime and av."""
    [backend] = REGISTRY.backends("video.localize_events")
    held = {*backend.worker_sources, "senselab_worker", "numpy", "av"}
    generator = Path(times.generator().__file__ or "")
    for path in (BENCHMARKS / "localize_events_times.py", generator):
        tree = ast.parse(path.read_text())
        kept = [n for n in tree.body if getattr(n, "name", None) not in HOST]
        for node in (n for top in kept for n in ast.walk(top)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                full = [f"{node.module}.{a.name}" for a in node.names]
                names = [n for n in full if n in held] or [node.module or ""]
            for name in names:
                assert name in held or name.split(".")[0] in sys.stdlib_module_names | (held - {"senselab"}), name


def test_the_smoke_run_asks_one_clip_of_every_group() -> None:
    """A long video is cut to one window, under a name of its own, with the events that lie in it."""
    few = times.smoke(_cells())
    assert {c.group for c in few} == {c.group for c in _cells()} and all(len(c.clips) == 1 for c in few)
    [door] = [c for c in few if c.group == "door"]
    assert door.clips[0].file.startswith("smoke-") and door.clips[0].seconds == times.WINDOW_S


def _annotated(kinds: dict[str, list[tuple[float, float]]], *, upright: bool = False) -> dict[str, Any]:
    actions = [
        {"label": kind, "timestamps": [int(a * 1e6), int(b * 1e6)]} for kind, events in kinds.items() for a, b in events
    ]
    size = [1920, 1080] if upright else [1080, 1920]
    about = {"split": "train", "num_frames": 600, "frame_rate": 30.0, "resolution": size}
    return {"metadata": about, "action_localisation": actions}


def test_the_videos_are_chosen_by_the_rule() -> None:
    """By number, a few of each kind; near, short, single or pretended events rule a video out."""
    opening, two = "Opening something", [(1.0, 2.0), (4.0, 5.0)]
    given = {f"video_{i}": _annotated({opening: two}) for i in (30, 4, 5, 6, 7, 8, 9)}
    given |= {
        "video_1": _annotated({opening: [(1.0, 2.0), (2.5, 3.0)]}),
        "video_2": _annotated({opening: two, "Pretending to pour": [(8.0, 9.0)]}),
        "video_3": _annotated({opening: [(1.0, 1.2), (4.0, 5.0)]}),
        "video_10": _annotated({opening: [(1.0, 2.0)]}),
        "video_11": _annotated({"Folding something": [(1.0, 2.0), (2.5, 3.0)]}, upright=True),
        "video_1205": _annotated({"Clapping hands": two}),
    }
    landscape, upright = times.chosen(given)
    assert [c.unit for c in landscape] == [f"video_{i}" for i in (4, 5, 6, 7, 8, 9)]
    assert [(c.unit, c.label, c.split) for c in upright] == [("video_11", "folding", "train")]
    assert landscape[0].seconds == 20.0 and landscape[0].events == ((1.0, 2.0), (4.0, 5.0))


@pytest.mark.parametrize("name", times.MANIFESTS)
def test_a_manifest_pins_its_files_under_a_license_that_allows_the_use(name: str) -> None:
    """Each loads, over https, under CC BY 4.0."""
    manifest = DataManifest.load(BENCHMARKS / "manifests" / f"{name}.yaml")
    assert manifest.name == name and manifest.license.expression == "CC-BY-4.0"
    assert all(f.url.startswith("https://") for f in manifest.files)


def test_the_manifest_leaves_out_what_was_dropped() -> None:
    """The videos dropped are not fetched; the others are read out of their split's archive."""
    manifest = DataManifest.load(BENCHMARKS / "manifests" / f"{times.PERCEPTION}.yaml")
    videos = {Path(f.path).stem: f.url for f in manifest.files if f.path.endswith(".mp4")}
    assert len(videos) == 68 and not videos.keys() & times.DROPPED.keys()
    assert all(url.endswith(f"_videos.zip#videos/{video}.mp4") for video, url in videos.items())


def test_one_member_of_an_archive_is_read_by_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    """The member's bytes come back, without a request for the whole archive."""
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as archive:
        archive.writestr("videos/other.mp4", b"o" * 9000)
        archive.writestr("videos/one.mp4", b"one" * 1000)
    data, asked = held.getvalue(), []

    def urlopen(request: Any, timeout: float) -> Any:  # noqa: ANN401 - urllib's
        assert timeout == times.TIMEOUT_S
        headers = Message()
        headers["Content-Length"] = str(len(data))
        if request.get_method() == "HEAD":
            found: Any = io.BytesIO()
        else:
            first, last = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
            asked.append(last - first + 1)
            found = io.BytesIO(data[first : last + 1])
        found.headers, found.status = headers, 206
        return found

    class Bytes(io.BytesIO):
        """A response, which takes attributes."""

    monkeypatch.setattr(times.io, "BytesIO", Bytes)
    monkeypatch.setattr(times.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(times, "READ_AHEAD", 512)
    times._archive.cache_clear()
    with times.open_url("https://example.org/a.zip#videos/one.mp4") as member:
        assert member.read() == b"one" * 1000
    assert sum(asked) < len(data)
    times._archive.cache_clear()
    with pytest.raises(ValueError, match="https"):
        times.open_url("http://example.org/a")


def test_an_upright_picture_is_fitted_and_padded_in_the_middle() -> None:
    """In a landscape frame it is as high as the frame, with black sides; without padding it is alone."""

    def reformat(width: int, height: int, format: str) -> Any:  # noqa: A002, ANN401 - av's
        assert format == "rgb24"
        return SimpleNamespace(to_ndarray=lambda: numpy.full((height, width, 3), 90, dtype=numpy.uint8))

    frame = SimpleNamespace(width=1080, height=1920, reformat=reformat)
    assert times.fitted(frame, (360, 640), pad=False).shape == (640, 360, 3)
    whole = times.fitted(frame, (640, 360), pad=True)
    assert whole.shape == (360, 640, 3)
    lit = numpy.flatnonzero(whole[180, :, 0])
    assert (lit[0], lit.size) == (219, 202) and whole[:, 320].min() == 90


def test_the_old_clips_square_is_higher_and_its_bar_lower() -> None:
    """The scene of the first runs differs from the generator's in the square's place alone while both are seen."""
    old = times.old_scene((640, 360), [(0.0, 1.0)], 0, 0)
    new = times.generator().EventVideo(size=(640, 360), seconds=1.0, events=((0.0, 1.0),)).image(0, 0)
    top = [int(numpy.flatnonzero((i[:, 320] == times.generator().RED).all(axis=1))[0]) for i in (old, new)]
    assert top == [90, 105]


def test_a_sent_frame_that_shows_the_wrong_thing_is_counted() -> None:
    """The square in a frame outside the event is wrong; frames at an event's edge are not looked at."""
    frames = numpy.full((8, 32, 32, 3), 90, dtype=numpy.uint8)
    frames[2:5, 10:20, 10:20] = (220, 20, 20)
    assert times.wrong_frames(frames, Fraction(2), [(1.0, 2.5)]) == 0
    assert times.wrong_frames(frames, Fraction(2), [(1.0, 1.4)]) == 2


def test_the_doors_activities_within_a_second_are_one_event() -> None:
    """Frame numbers become seconds; another activity is left out."""
    line = "- {{'act': {{'act2': {{'{}': 1.0}}, 'actors': [{{'id1': 1, 'timespan': [{{'tsr0': [0, 9]}}]}}], 'id2': 0, "
    line += "'src_status': 'good', 'timespan': [{{'tsr0': [{}, {}]}}]}}}}\n"
    rows = [
        ("person_enters_scene_through_structure", 110, 180),
        ("person_opens_facility_door", 60, 90),
        ("person_talks_to_person", 200, 300),
        ("person_exits_scene_through_structure", 240, 300),
    ]
    assert times.door_events("".join(line.format(*r) for r in rows)) == ((2.0, 6.0), (8.0, 10.0))


def test_a_run_passes_only_when_every_window_was_answered() -> None:
    """A window without a reply, a failed clip or a stopped run is not a pass; an empty reply is."""
    clip: dict[str, Any] = {"file": "a", "windows": [{"rows": [], "error": None}]}
    assert times.answered({"complete": True, "cells": [{"answers": [clip]}]})
    assert not times.answered({"complete": False, "cells": [{"answers": [clip]}]})
    for bad in ({**clip, "windows": [{"rows": None, "error": "no"}]}, {**clip, "error": "e"}, {**clip, "windows": []}):
        assert not times.answered({"complete": True, "cells": [{"answers": [clip, bad]}]})


def test_a_clip_comes_back_from_json_as_it_was() -> None:
    """The step in the backend's env gets the same clip."""
    clip = _public("a")
    assert times._clip(json.loads(json.dumps(clip))) == clip
