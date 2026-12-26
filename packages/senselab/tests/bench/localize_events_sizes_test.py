"""`benchmarks/localize_events_sizes.py`: which clips it asks, and how a reply is scored."""

import ast
import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path
from types import ModuleType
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


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("localize_events_sizes", BENCHMARKS / "localize_events_sizes.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sizes = _module()


def _answer(rows: list[list[float]] | None, layout: int = 0, variant: int = 0, **named: Any) -> dict[str, Any]:  # noqa: ANN401
    asked = [{"frames": 60, "seconds": 1.0, "video_tokens": 6600, "prompt_tokens": 7000, "reply_tokens": 50}]
    window = {"span": [0.0, 30.0], "rows": rows, "asked": asked}
    base = {"events": [[10.0, 13.0]], "layout": layout, "variant": variant, "seconds": 30.0, "seconds_taken": 2.0}
    return {**base, "windows": [window], **named}


def test_every_single_window_fits_one_request_and_has_events_over_all_of_it() -> None:
    """No cell is split by the engine, each has at least 20 events a variant, and their starts span the window."""
    for cell in sizes.cells([(1.0, 2.0)], 40.0):
        width, height = cell.size
        seconds = min(cell.seconds, sizes.WINDOW_S) if cell.joined else cell.seconds
        pairs = numpy.ceil(seconds * float(Fraction(cell.fps)) / 2)
        assert pairs * round(width / 32) * round(height / 32) <= ENCODER_CACHE, cell.name
        if not cell.joined:
            starts = sorted(a for clip in cell.clips if clip.variant == 0 for a, _ in clip.events)
            assert len(starts) >= 20 and len(set(starts)) == len(starts)
            assert numpy.diff([0.0, *starts, cell.seconds - sizes.EVENT_S]).max() <= cell.seconds / 20
            assert sum(not clip.events for clip in cell.clips) >= 2


HOST = {"_joined", "in_env", "measure"}
"""The script's functions that run on the host and may import all of senselab."""


def test_the_steps_in_the_backends_env_import_only_what_it_holds() -> None:
    """Outside `HOST`, the script and the generator import the backend's worker modules, the worker runtime and av."""
    [backend] = REGISTRY.backends("video.localize_events")
    held = {*backend.worker_sources, "senselab_worker", "numpy", "av"}
    generator = Path(sizes.generator().__file__ or "")
    for path in (BENCHMARKS / "localize_events_sizes.py", generator):
        tree = ast.parse(path.read_text())
        kept = [n for n in tree.body if getattr(n, "name", None) not in HOST]
        for node in (n for top in kept for n in ast.walk(top)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                full = [f"{node.module}.{a.name}" for a in node.names]
                names = [n for n in full if n in held] or [node.module or ""]
            for name in names:
                assert name in held or name.split(".")[0] in sys.stdlib_module_names | (held - {"senselab"}), name


def test_the_smoke_run_asks_a_few_clips_of_every_kind() -> None:
    """Two silent clips, one with the tone and one window of the public video, whose events lie in it."""
    few = sizes.smoke(sizes.cells([(5.0, 9.0), (28.0, 33.0), (50.0, 55.0)], 300.0))
    assert [(c.sound, c.joined, len(c.clips)) for c in few] == [(False, False, 2), (True, False, 1), (False, True, 1)]
    assert few[-1].clips[0].seconds == sizes.WINDOW_S and few[-1].clips[0].events == ((5.0, 9.0),)


def test_a_file_name_stands_for_one_clip() -> None:
    """Cells share a file only for the same picture, and their names differ."""
    asked = sizes.cells([(1.0, 2.0)], 40.0)
    assert len({c.name for c in asked}) == len(asked)
    files: dict[str, Any] = {}
    for clip in (clip for cell in asked for clip in cell.clips):
        assert files.setdefault(clip.file, clip) == clip


def test_a_row_no_event_overlaps_is_made_up_and_a_misplaced_one_is_an_error() -> None:
    """Errors are signed, row less event, with the event's place in the window."""
    found = sizes.judged([(10.0, 13.0), (20.0, 23.0)], [[3.7, 6.7], [8.5, 11.5], [20.0, 23.5]], 30.0)
    assert (found["events"], found["edges"], found["tiou"], found["made_up"]) == (2, 1, 1, 1)
    assert found["errors"] == [[0.333, -1.5, -1.5], [0.667, 0.0, 0.5]]


def test_errors_are_grouped_by_the_place_in_the_window() -> None:
    """Each quarter has its own medians; an empty one has none."""
    parts = sizes.by_position([[0.1, 0.5, 0.5], [0.2, 0.1, 0.1], [0.9, -2.0, -1.0]])
    assert [p["events"] for p in parts] == [2, 0, 0, 1]
    assert parts[0]["median_start_error_s"] == 0.3 and parts[3]["median_start_error_s"] == -2.0
    assert "median_start_error_s" not in parts[1]


def test_a_start_given_for_many_layouts_is_reported() -> None:
    """The start repeated over most layouts, a variant of one layout counted once."""
    answers = [_answer([[3.7, 6.7]], layout, variant) for layout in range(3) for variant in range(2)]
    answers.append(_answer([[9.0, 12.0]], 3))
    assert sizes.repeated_start(answers) == {"start_s": 3.7, "layouts": 3, "of": 4}
    assert sizes.repeated_start([_answer([])]) is None


def test_variants_that_get_other_replies_are_counted() -> None:
    """A row more, or an edge over a second away, is another reply; a layout with one answer is left out."""
    answers = [
        *(_answer([[10.0, 13.0]], 0, v) for v in range(2)),
        *(_answer([[10.0 + 2 * v, 13.0]], 1, v) for v in range(2)),
        *(_answer([[10.0, 13.0]] * v, 2, v) for v in range(2)),
        _answer([[10.0, 13.0]], 3, 0),
        _answer(None, 3, 1),
    ]
    assert sizes.variants_apart(answers) == {"differ": 2, "of": 3}


def test_a_cells_summary_counts_the_windows_and_the_time() -> None:
    """Made-up events in a window without any, an unanswered window and the seconds a minute of video takes."""
    cell = {
        "joined": False,
        "answers": [_answer([[10.0, 13.0]]), _answer([[1.0, 2.0]], 1, events=[]), _answer(None, 2)],
    }
    found = sizes.summary(cell, 1.0)
    assert (found["windows"], found["unanswered"], found["each_window"]["made_up"]) == (3, 1, 1)
    assert found["windows_without_events"] == {"windows": 1, "with_made_up_events": 1}
    assert found["engine_s_per_minute_of_window"] == 2.0 and found["seconds_per_minute_of_video"] == 4.0


def test_joined_windows_take_the_earliest_start() -> None:
    """An event two windows place differently is one row from the earlier start, judged on the video's clock."""
    first = {"span": [0.0, 30.0], "rows": [[23.0, 26.0]], "asked": []}
    second = {"span": [20.0, 50.0], "rows": [[5.0, 8.0]], "asked": []}
    answer = _answer([], events=[[25.0, 28.0]], seconds=50.0, windows=[first, second])
    found = sizes.summary({"joined": True, "answers": [answer]}, 1.0)
    assert found["each_window"]["events"] == 2 and found["each_window"]["edges"] == 1
    assert found["joined"]["rows"] == [[[23.0, 28.0]]]
    assert found["joined"]["errors"] == [[0.5, -2.0, 0.0]]


def test_a_poor_score_fails_nothing_and_a_stopped_run_does(tmp_path: Path) -> None:
    """`report` adds the summaries and returns whether every clip was answered."""
    path = tmp_path / "out.json"
    cell = {"name": "a", "joined": False, "answers": [_answer([[1.0, 2.0]])]}
    for complete, rows in ((True, [[1.0, 2.0]]), (False, [[1.0, 2.0]]), (True, None)):
        cell["answers"] = [_answer(rows)]
        path.write_text(json.dumps({"complete": complete, "gap_s": 1.0, "cells": [cell]}))
        assert sizes.report(path) == (complete and rows is not None)
        assert json.loads(path.read_text())["cells"][0]["summary"]["each_window"]["edges"] == 0


def test_a_sent_frame_that_shows_the_wrong_thing_is_counted() -> None:
    """The square in a frame outside the event is wrong; frames at an event's edge are not looked at."""
    frames = numpy.full((8, 32, 32, 3), 90, dtype=numpy.uint8)
    frames[2:5, 10:20, 10:20] = (220, 20, 20)
    assert sizes.wrong_frames(frames, Fraction(2), [(1.0, 2.5)]) == 0
    assert sizes.wrong_frames(frames, Fraction(2), [(1.0, 1.4)]) == 2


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
    assert sizes.door_events("".join(line.format(*r) for r in rows)) == [(2.0, 6.0), (8.0, 10.0)]


def test_the_public_videos_manifest_loads() -> None:
    """Both files are pinned and the license is one that allows the use."""
    manifest = DataManifest.load(BENCHMARKS / "manifests" / "meva-school-g419-door.yaml")
    assert [f.path for f in manifest.files] == ["g419.avi", "g419.activities.yml"]
    assert manifest.license.expression == "CC-BY-4.0"
