"""`video.body_pose` in its locked env with the pinned models, on videos made of one public photograph.

The photograph is of a volunteer, from the front and standing (`src/tests/data_for_testing/pose_data/README.md`). Its
points were marked by eye. Nothing here shows a child, a person who sits or lies, or one whose limbs are hidden.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.video.tasks.body_pose.mediapipe_backend
import senselab.video.tasks.body_pose.movenet_backend
import senselab.video.tasks.body_pose.rtmw_backend  # noqa: F401 - these declare the backends
from facial_analysis_env_test import PHOTO, _in_env
from senselab.video.tasks.body_pose import movenet, rtmw
from senselab.video.tasks.body_pose.boxes import NOT_SQUARE
from senselab.video.tile_rows import BOX
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import packaged
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.video_io import open_video
from senselab_core.testing.workers import RealWorkers

import senselab as sl

pytestmark = pytest.mark.model

TASK = "video.body_pose"
BACKENDS = ("movenet", "mediapipe", "rtmw")
WIDTH, HEIGHT = 408, 544
"""The photograph's size; the video shows it, and to its right the same mirrored."""
PERSON = (62, 20, 255, 525)
"""The box of the person, marked by eye."""
MARKED = {
    "nose": (166, 75),
    "left_eye": (177, 67),
    "right_eye": (154, 68),
    "left_shoulder": (218, 130),
    "right_shoulder": (112, 130),
    "left_wrist": (290, 250),
    "right_wrist": (83, 310),
    "left_hip": (215, 300),
    "right_hip": (160, 300),
    "left_knee": (210, 395),
    "right_knee": (175, 400),
    "left_ankle": (218, 490),
    "right_ankle": (178, 505),
}
TOES = {"left_big_toe": (218, 518), "right_big_toe": (178, 532)}
NEXT_TO = {"hand_root": "wrist", "heel": "ankle"}
NEAR = 0.06
"""How far a point may be from its mark, in heights of the box: 32 pixels, about the width of the wrist's glove."""
FPS = 10
STEP = 1_000_000_000 // FPS
MAKE = """
import sys
from fractions import Fraction

import av
import numpy

photo, path, aspect = sys.argv[1:]
pixels = next(av.open(photo).decode(video=0)).to_ndarray(format="rgb24")
pair = numpy.concatenate([pixels, pixels[:, ::-1]], axis=1)
out = av.open(path, "w")
stream = out.add_stream("mpeg4", rate=10)
context = stream.codec_context
context.width, context.height, context.pix_fmt, context.bit_rate = pair.shape[1], pair.shape[0], "yuv420p", 20_000_000
context.sample_aspect_ratio = Fraction(aspect)
for shown in (pair, pair, numpy.full_like(pair, 90)):
    for packet in stream.encode(av.VideoFrame.from_ndarray(shown, format="rgb24")):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
"""


@pytest.fixture
def people(real_worker: RealWorkers, tmp_path: Path) -> tuple[Any, Intervals]:
    """The video of the two, gray in its third frame, and a box of each in every frame."""
    backend = next(held for held in REGISTRY.backends(TASK) if held.name == "mediapipe")
    env = packaged().open_env(backend, real_worker.profile, real_worker.device_of(backend))
    _in_env(str(env.python), MAKE, PHOTO, tmp_path / "pair.mp4", "1")
    video = open_video(tmp_path / "pair.mp4")
    x, y, width, height = PERSON
    starts = [frame * STEP for frame in range(3) for _ in range(2)]
    boxes = Intervals(
        start_ns=starts,
        end_ns=[start + STEP for start in starts],
        label=["person", "mirrored"] * 3,
        clock_id=video.anchor.clock_id,
        time_step_ns=1,
        value_names=BOX,
        value_units=("px",) * len(BOX),
        values=[[x, y, width, height], [2 * WIDTH - x - width, y, width, height]] * 3,
    )
    return video, boxes


def _posed(real_worker: RealWorkers, name: str, people: tuple[Any, Intervals]) -> dict[str, numpy.ndarray]:
    """The columns that the backend `name` gives for `people`."""
    [backend] = [held for held in REGISTRY.backends(TASK) if held.name == name]
    params = REGISTRY.spec(TASK).params().model_dump(mode="json")
    params["backend_params"] = backend.params().model_dump(mode="json")
    item = {"id": "one", "inputs": {"video": wire_form(people[0]), "boxes": wire_form(people[1])}}
    [result] = real_worker(TASK, name).run([item], params)
    assert "outputs" in result, result.get("error")
    poses = from_wire_form(result["outputs"]["poses"])
    assert isinstance(poses, Intervals) and poses.values is not None
    return dict(zip(poses.value_names, poses.values.T, strict=True))


def _far(held: dict[str, numpy.ndarray], point: str, place: tuple[float, float], row: int) -> float:
    """How far `point` of `row` is from `place`, in heights of the box."""
    return float(numpy.hypot(held[f"{point}_x"][row] - place[0], held[f"{point}_y"][row] - place[1])) / PERSON[3]


@pytest.mark.env
@pytest.mark.parametrize("name", BACKENDS)
def test_the_points_are_where_they_were_marked(
    real_worker: RealWorkers, people: tuple[Any, Intervals], name: str, record_property: Callable[[str, object], None]
) -> None:
    """On the person and, with left and right exchanged, on the mirrored one beside; the same in both frames."""
    held = _posed(real_worker, name, people)
    far = {}
    for point, (x, y) in MARKED.items():
        side, _, part = point.partition("_")
        other = {"left": f"right_{part}", "right": f"left_{part}"}.get(side, point)
        far[point] = _far(held, point, (x, y), 0)
        far[f"mirrored {other}"] = _far(held, other, (2 * WIDTH - 1 - x, y), 1)
        assert _far(held, point, (held[f"{point}_x"][2], held[f"{point}_y"][2]), 0) < NEAR
    record_property("far", str({key: round(value, 3) for key, value in far.items()}))
    print(name, {key: round(value, 3) for key, value in far.items()})
    assert max(far.values()) < NEAR, far


@pytest.mark.env
def test_mediapipe_says_that_nobody_is_in_a_box(real_worker: RealWorkers, people: tuple[Any, Intervals]) -> None:
    """The gray frame has a pose, as every box has, with a low score; in meters the head is above the hips."""
    held = _posed(real_worker, "mediapipe", people)
    print("pose_score", held["pose_score"].round(3))
    assert (held["pose_score"][:4] > 0.9).all() and (held["pose_score"][4:] < 0.5).all()
    assert numpy.isfinite(held["nose_x"]).all()
    height = held["left_heel_world_y"][:4] - held["nose_world_y"][:4]
    assert ((height > 1.2) & (height < 1.9)).all(), height


@pytest.mark.env
def test_rtmw_gives_the_hands_feet_and_face(real_worker: RealWorkers, people: tuple[Any, Intervals]) -> None:
    """The root of each hand is at its wrist, each heel at its ankle, the nose's tip at the nose, the toes as marked."""
    held = _posed(real_worker, "rtmw", people)
    assert set(held) == {*BOX, *rtmw.COLUMNS}
    pairs = [(f"{side}_{part}", f"{side}_{at}") for side in rtmw.SIDES for part, at in NEXT_TO.items()]
    pairs += [("face_30", "nose")]
    far = {part: _far(held, part, (held[f"{at}_x"][0], held[f"{at}_y"][0]), 0) for part, at in pairs}
    far |= {toe: _far(held, toe, place, 0) for toe, place in TOES.items()}
    assert max(far.values()) < NEAR, far
    assert (held["nose_score"][:4] > held["nose_score"][4:].max()).all()


@pytest.mark.env
def test_a_file_that_states_its_pixels_are_not_square_is_told_from_one_that_does_not(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """The worker's reader takes it from the file."""
    backend = next(held for held in REGISTRY.backends(TASK) if held.name == "mediapipe")
    env = packaged().open_env(backend, real_worker.profile, real_worker.device_of(backend))
    for aspect, counted in (("1", 0), ("4/3", 1)):
        path = tmp_path / f"{aspect[0]}.mp4"
        _in_env(str(env.python), MAKE, PHOTO, path, aspect)
        video = open_video(path)
        rows = Intervals(
            start_ns=[0],
            end_ns=[STEP],
            label=["person"],
            clock_id=video.anchor.clock_id,
            time_step_ns=1,
            value_names=BOX,
            value_units=("px",) * len(BOX),
            values=[PERSON],
        )
        params = REGISTRY.spec(TASK).params().model_dump(mode="json")
        params["backend_params"] = backend.params().model_dump(mode="json")
        item = {"id": "one", "inputs": {"video": wire_form(video), "boxes": wire_form(rows)}}
        [result] = real_worker(TASK, "mediapipe").run([item], params)
        [note] = result["notes"]
        assert note["counts"][NOT_SQUARE] == counted, aspect


@pytest.mark.env
@pytest.mark.parametrize("name", BACKENDS)
def test_the_task_runs_by_the_public_call(
    site_profile: Callable[..., ExecutionProfile], people: tuple[Any, Intervals], name: str
) -> None:
    """`rtmw` once its model is accepted, the others as they are; the poses are series for the `signal.*` tasks."""
    [entry] = [held for held in packaged().catalogue.entries if held.backends == (name,) and TASK in held.tasks]
    config = sl.RunConfig(licenses=sl.LicensePolicy(accept=frozenset({entry.id} if name == "rtmw" else ())))
    with sl.use(execution=site_profile(), config=config):
        poses = sl.video.body_pose(*people, model=entry.ref).outputs["poses"]
        assert isinstance(poses, Intervals)
        mine = sl.signal.select_rows(poses, column="x", op="==", value=float(PERSON[0]), unit="px").outputs["rows"]
    assert isinstance(mine, Intervals)
    assert mine.label.tolist() == ["person"] * 3 and "left_wrist_y" in mine.value_names


@pytest.mark.env
def test_a_stored_pose_of_mediapipe_is_not_given_for_a_call_that_names_no_model(
    site_profile: Callable[..., ExecutionProfile], people: tuple[Any, Intervals]
) -> None:
    """The same video and boxes, first with `mediapipe` named, then as the default: `movenet`'s columns."""
    [mediapipe] = [
        held for held in packaged().catalogue.entries if held.backends == ("mediapipe",) and TASK in held.tasks
    ]
    with sl.use(execution=site_profile()):
        named = sl.video.body_pose(*people, model=mediapipe.ref).outputs["poses"]
        default = sl.video.body_pose(*people).outputs["poses"]
    assert isinstance(named, Intervals) and isinstance(default, Intervals)
    assert "left_heel_x" in named.value_names
    assert default.value_names == (*BOX, *movenet.COLUMNS)
