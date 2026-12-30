"""`video.gaze`: where a face looks, from its head pose and the place of the iris, and how far off the camera."""

import sys
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab._api.information import ABOUT
from senselab.signal.tasks import select_rows
from senselab.signal.tasks.columns import rows_of
from senselab.video.tasks import gaze
from senselab.video.tasks.face_landmarks import mediapipe as landmarks
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

logic = pytest.mark.logic
LEVEL = -0.107
"""The iris height of a level gaze in the packaged settings."""
TURN = 141.571
"""The degrees the eye turns per eye width of iris, in the packaged settings."""
HEAD = 0.662
"""The share of the head's forward direction in the gaze, in the packaged settings."""
K = numpy.radians(TURN)
"""The gaze's sine per eye width of iris."""


def _faces(rows: Sequence[tuple[float, ...]], names: tuple[str, ...] = gaze.READS) -> Intervals:
    starts = numpy.arange(len(rows), dtype=numpy.int64) * 100
    return Intervals(
        start_ns=starts,
        end_ns=starts + 100,
        label=numpy.array([f"T{i}" for i in range(len(rows))], dtype=str),
        clock_id="c",
        time_step_ns=100,
        value_names=names,
        value_units=tuple("deg" if n.startswith("head") else "1" for n in names),
        values=numpy.array(rows, dtype=float).reshape(len(rows), -1),
    )


def _run(faces: Intervals, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    gaze.load({})
    [result] = gaze.handle(None, [{"id": "a", "inputs": {"faces": wire_form(faces)}}], params)
    return result


def _looks(rows: Sequence[tuple[float, ...]], **params: Any) -> numpy.ndarray:  # noqa: ANN401
    out = from_wire_form(_run(_faces(rows), **params)["outputs"]["gaze"])
    assert isinstance(out, Intervals) and out.values is not None
    assert out.value_names == ("gaze_pitch", "gaze_yaw", "gaze_off_camera") and out.label.size == len(rows)
    assert out.value_units == ("deg",) * 3
    return out.values


def _angles(x: float, y: float) -> list[float]:
    """Return pitch and yaw of a unit gaze whose parts to the picture's right and up are `x` and `y`."""
    return [numpy.degrees(numpy.arcsin(y)), numpy.degrees(numpy.arctan2(-x, numpy.sqrt(1 - x * x - y * y)))]


@logic
def test_a_level_head_with_level_eyes_looks_at_the_camera() -> None:
    """Eyes turned back undo a turned head, whose narrower eye reads a level iris lower."""
    back = HEAD * numpy.sin(numpy.radians(12)) / (K * numpy.cos(numpy.radians(12)))
    looks = _looks([(0.0, 0.0, 0.0, 0.0, LEVEL), (0.0, 12.0, 0.0, back, LEVEL / numpy.cos(numpy.radians(12)))])
    assert looks == pytest.approx(numpy.zeros((2, 3)), abs=0.01)


@logic
def test_the_packaged_constants_are_those_of_the_eye() -> None:
    """With the head on the camera, the iris off its level place gives the sine of the gaze."""
    looks = _looks([(0.0, 0.0, 0.0, 0.1, LEVEL + 0.05)])
    assert looks[0, :2] == pytest.approx(_angles(K * 0.1, -K * 0.05), abs=0.01)


@logic
def test_a_turned_head_adds_a_share_of_its_forward_direction() -> None:
    """The eye's parts are along and across the turned corner line, not an angle added to the head's."""
    p, y = numpy.radians(10), numpy.radians(20)
    looks = _looks([(10.0, 20.0, 0.0, 0.1, LEVEL + 0.05)])
    corners = numpy.array([numpy.cos(y), 0.0])
    up = numpy.array([numpy.sin(y) * numpy.sin(p), numpy.cos(p)])
    front = numpy.array([-numpy.sin(y) * numpy.cos(p), numpy.sin(p)])
    across = numpy.array([corners[1], -corners[0]])
    x, z = K * (0.1 * corners + (LEVEL + 0.05) * across) + K * LEVEL * up + HEAD * front
    assert looks[0, :2] == pytest.approx(_angles(x, z), abs=0.01)


@logic
def test_the_angle_off_the_camera_is_that_between_the_gaze_and_the_camera() -> None:
    """It is the angle of the direction, not the sum of pitch and yaw."""
    looks = _looks([(15.0, 20.0, 0.0, 0.0, 0.0)], head_gain=1.0, eye_vertical_neutral=0.0)
    cosine = numpy.cos(numpy.radians(15)) * numpy.cos(numpy.radians(20))
    assert looks[0] == pytest.approx([15, 20, numpy.degrees(numpy.arccos(cosine))])


@logic
def test_the_params_replace_the_packaged_constants() -> None:
    """Pitch falls as the iris goes down, by the gain, from the neutral height given."""
    looks = _looks([(10.0, 0.0, 0.0, 0.1, 0.1)], eye_gain_deg=30.0, eye_vertical_neutral=0.0, head_gain=0.5)
    k, p = numpy.radians(30), numpy.radians(10)
    assert looks[0, :2] == pytest.approx(_angles(k * 0.1, -k * 0.1 + 0.5 * numpy.sin(p)))


@logic
def test_the_head_turn_limit_is_a_param() -> None:
    """A wider limit than the packaged one gives the gaze of a head turned further."""
    row = (0.0, gaze.SETTINGS["max_head_turn_deg"] + 5.0, 0.0, 0.0, LEVEL)
    assert numpy.isnan(_looks([row])).all()
    assert numpy.isfinite(_looks([row], max_head_turn_deg=gaze.SETTINGS["max_head_turn_deg"] + 6.0)).all()
    assert numpy.isnan(_looks([(0.0, 5.0, 0.0, 0.0, LEVEL)], max_head_turn_deg=4.0)).all()


@logic
@pytest.mark.parametrize("value", [0.0, -1.0, 91.0, float("nan")])
def test_a_head_turn_limit_out_of_range_is_refused(value: float) -> None:
    """A head turned past 90 degrees shows no eye."""
    with pytest.raises(ValueError, match="max_head_turn_deg"):
        gaze.GazeParams(max_head_turn_deg=value)


@logic
@pytest.mark.parametrize("gone", ["sigma_deg", "target_pitch_deg", "target_yaw_deg"])
def test_no_param_sets_a_limit_or_a_target(gone: str) -> None:
    """A limit of how near is a look is a pipeline's."""
    with pytest.raises(ValueError, match=gone):
        gaze.GazeParams(**{gone: 1.0})


def _example(faces: Intervals, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run the packaged example on `faces` and return its names."""

    def call(faces: Intervals, **params: Any) -> SimpleNamespace:  # noqa: ANN401
        return SimpleNamespace(outputs={"gaze": gaze.gaze_of(faces, gaze.GazeParams(**params))})

    def select(rows: Intervals, **rule: Any) -> SimpleNamespace:  # noqa: ANN401
        kept = select_rows.selected(rows, select_rows.SelectRowsParams(**rule))
        return SimpleNamespace(outputs={"rows": rows_of(rows, kept)})

    tools = {"video": SimpleNamespace(gaze=call), "signal": SimpleNamespace(select_rows=select)}
    monkeypatch.setitem(sys.modules, "senselab", SimpleNamespace(**tools))
    names: dict[str, Any] = {"faces": faces}
    exec(ABOUT["video.gaze"].example, names)  # noqa: S102 - the package's own example
    return names


def _call_of_two(measured: int) -> Intervals:
    """12 seconds of two tiles at 8 frames a second: the left face of T0 looks at the camera, and away after 10 seconds.

    It is there in the first `measured` frames of the 80 of the stretch, and in all after it. A second face at the right
    of T0, and the one of T1, look elsewhere all the time.
    """
    left, right = (200.0, 200.0, 100.0, 100.0), (900.0, 200.0, 100.0, 100.0)
    look, away = (-10.0, -22.0, 0.0, 0.02, LEVEL, *left), (0.0, 27.0, 0.0, 0.0, LEVEL, *left)
    none = (numpy.nan,) * 9
    others = [(0.0, 25.0, 0.0, 0.0, LEVEL, *right), (5.0, 25.0, 0.0, 0.0, LEVEL, *left)]
    person = [(look if i < measured else none) if i < 80 else away for i in range(96)]
    rows = [row for mine in person for row in (mine, *others)]
    starts = numpy.repeat(numpy.arange(96, dtype=numpy.int64) * 125_000_000, 3)
    return _faces(rows, (*gaze.READS, *gaze.KEPT[1:])).model_copy(
        update={"start_ns": starts, "end_ns": starts + 125_000_000, "label": numpy.array(["T0", "T0", "T1"] * 96)}
    )


@logic
def test_the_example_judges_looks_by_a_persons_own_median(monkeypatch: pytest.MonkeyPatch) -> None:
    """The median is that of one face in the stretch: neither the others nor its rows after it move it."""
    names = _example(_call_of_two(80), monkeypatch)
    assert names["own"].tolist() == [True] * 80 + [False] * 16
    assert not names["at_camera"].any()


@logic
@pytest.mark.parametrize("measured", [0, 1, 39])
def test_the_example_refuses_a_stretch_with_too_few_faces(measured: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """No face, one blink or under 5 seconds of faces is no target."""
    with pytest.raises(ValueError, match=f"in only {measured} frames of the stretch: choose another"):
        _example(_call_of_two(measured), monkeypatch)


@logic
def test_the_example_refuses_two_faces_in_one_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """Medians over two people are the direction of neither."""
    faces = _call_of_two(80)
    assert faces.values is not None
    values = faces.values.copy()
    values[:, faces.value_names.index("face_x")] = 200.0
    with pytest.raises(ValueError, match="two faces"):
        _example(faces.model_copy(update={"values": values}), monkeypatch)


@logic
def test_which_face_and_where_it_is_are_kept() -> None:
    """The count and the box of the faces are in the gaze, so that its rows can be told apart."""
    names = (*gaze.READS, "n_faces", "face_x", "face_y", "face_width", "face_height", "jawOpen")
    row = (1.0, 2.0, 0.0, 0.0, LEVEL, 2.0, 0.1, 0.2, 0.3, 0.4, 0.9)
    out = from_wire_form(_run(_faces([row], names))["outputs"]["gaze"])
    assert isinstance(out, Intervals) and out.values is not None
    assert out.value_names == ("gaze_pitch", "gaze_yaw", "gaze_off_camera", *names[5:10])
    assert out.values[0, 3:].tolist() == [2.0, 0.1, 0.2, 0.3, 0.4]


@logic
def test_a_tile_with_no_face_has_no_gaze() -> None:
    """A row whose measures are missing keeps its row, with its gaze missing."""
    assert numpy.isnan(_looks([(numpy.nan,) * 5])).all()


@logic
def test_faces_without_the_columns_are_refused() -> None:
    """The fault names the missing columns."""
    error = _run(_faces([(1.0, 2.0)], names=("head_pitch", "head_yaw")))["error"]
    assert isinstance(error, ContentFault) and "eye_horizontal" in str(error)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=n)
        for n, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if n.startswith("video.gaze")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()


@logic
def test_the_blinks_stand_beside_the_gaze() -> None:
    """A closed eye still gives a number: the blink scores are kept so that such rows can be left out."""
    names = (*gaze.READS, "eyeBlinkLeft", "eyeBlinkRight", "jawOpen")
    out = from_wire_form(_run(_faces([(1.0, 2.0, 0.0, 0.0, LEVEL, 0.9, 0.8, 0.1)], names))["outputs"]["gaze"])
    assert isinstance(out, Intervals) and out.values is not None
    assert out.value_names == ("gaze_pitch", "gaze_yaw", "gaze_off_camera", "eyeBlinkLeft", "eyeBlinkRight")
    assert out.values[0, 3:].tolist() == [0.9, 0.8]


R, IRIS, WIDTH, CORNER_PITCH = 13.9, 3.6, 25.45, 5.84
"""mm: the eye's center of rotation and the iris behind the cornea, the eye's width, and the corners' depth apart."""


def _turn(axis: int, degrees: float) -> numpy.ndarray:
    a = numpy.radians(degrees)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    out = numpy.eye(3)
    out[i, i] = out[j, j] = numpy.cos(a)
    out[i, j], out[j, i] = -numpy.sin(a), numpy.sin(a)
    return out


def _mesh(head: tuple[float, float, float], look: tuple[float, float], place: tuple[float, float]) -> numpy.ndarray:
    """The eyes of a made head in pixels of a 1280 x 720 picture, 50 cm away, `place` degrees off the middle.

    `head` is pitch, yaw and roll, `look` the gaze's pitch and yaw, all against the line to the camera. An eye turns
    about its center, `R` mm behind the cornea, with the iris `IRIS` behind it; its corners are those of the packaged
    constants: the pupil 3.7 mm above the inner one, the outer one 1.95 above the inner, the outer 10 behind the
    cornea and `CORNER_PITCH` behind the inner.
    """
    across, up = numpy.radians(place)
    middle = 500 * numpy.array([numpy.sin(across) * numpy.cos(up), numpy.sin(up), -numpy.cos(across) * numpy.cos(up)])
    d = middle / numpy.linalg.norm(middle)
    v = numpy.cross(d, (0.0, 0.0, -1.0))
    k = numpy.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    from_line = (numpy.eye(3) + k + k @ k / (1 - d[2])).T
    turned = from_line @ _turn(1, -head[1]) @ _turn(0, -head[0]) @ _turn(2, head[2])
    looking = from_line @ _turn(1, -look[1]) @ _turn(0, -look[0]) @ (0.0, 0.0, 1.0)
    points = numpy.zeros((478, 3))
    focal = 640 / numpy.tan(numpy.radians(67) / 2)

    def put(at: int, where: numpy.ndarray) -> None:
        points[at, :2] = where[:2] / -where[2] * focal * (1, -1) + (640, 360)

    for (iris, left, right), side in zip(landmarks.EYES, (-1, 1), strict=True):
        center = numpy.array([side * 31.0, 0.0, -R])
        inner = numpy.array([side * (31 - WIDTH / 2), -3.7, -10 + CORNER_PITCH])
        outer = numpy.array([side * (31 + WIDTH / 2), -1.75, -10.0])
        put(left if side < 0 else right, turned @ outer + middle)
        put(right if side < 0 else left, turned @ inner + middle)
        put(iris, turned @ center + middle + (R - IRIS) * looking)
    return points


def _made(head: tuple[float, float, float], look: tuple[float, float], place: tuple[float, float]) -> tuple[float, ...]:
    return (*head, *landmarks.eye_offset(_mesh(head, look, place)))


PLACES = [(0.0, 0.0), (10.0, 0.0), (-8.0, 6.0), (0.0, -10.0)]
"""Degrees to the side and up of the middle. Further out the offsets are those of a sheared eye."""


@logic
@pytest.mark.parametrize("roll", [0.0, 20.0, 30.0, 45.0, 60.0, 85.0, -45.0])
def test_a_tilted_head_has_the_gaze_of_an_upright_one(roll: float) -> None:
    """Eyes on the camera, and off it by a known angle, at several places: each angle within 1 degree."""
    looks = [(0.0, 0.0), (8.0, -12.0), (-6.0, 10.0)]
    rows = [_made((0.0, 0.0, roll), look, place) for look in looks for place in PLACES]
    truth = [look for look in looks for _ in PLACES]
    assert _looks(rows)[:, :2] == pytest.approx(numpy.array(truth), abs=1.0)


def _heads(turn: float, roll: float) -> list[tuple[float, float, float]]:
    """Heads turned `turn` degrees from the camera, and half that, in 24 directions of yaw and pitch together."""
    out = []
    for way in numpy.linspace(0, 2 * numpy.pi, 24, endpoint=False):
        for t in (turn / 2, turn):
            pitch = t * numpy.sin(way)
            cosine = numpy.cos(numpy.radians(t)) / numpy.cos(numpy.radians(pitch))
            yaw = numpy.degrees(numpy.arccos(numpy.clip(cosine, -1, 1))) * numpy.sign(numpy.cos(way))
            out.append((float(pitch), float(yaw), roll))
    return out


@logic
@pytest.mark.parametrize(("turn", "bound"), [(0.5, 0.2), (20, 0.7), (28, 1.2), (35, 1.6), (45, 2.8), (55, 4.8)])
@pytest.mark.parametrize("roll", [0.0, 45.0, -45.0, 85.0])
def test_a_turned_head_keeps_the_gaze_of_a_made_eye(turn: float, bound: float, roll: float) -> None:
    """Gazes up to 10 degrees off the camera, over heads turned up to `turn` degrees in 24 directions."""
    looks = [(0.0, 0.0), (10.0, 0.0), (-10.0, 0.0), (0.0, 10.0), (0.0, -10.0)]
    heads = _heads(turn, roll)
    rows = [_made(head, look, (0.0, 0.0)) for head in heads for look in looks]
    truth = [look for _ in heads for look in looks]
    assert _looks(rows, max_head_turn_deg=60.0)[:, :2] == pytest.approx(numpy.array(truth), abs=bound)


@logic
def test_beyond_the_stated_head_turn_there_is_no_gaze_and_the_note_counts_them() -> None:
    """A head turned further, or an iris read past sideways, is no value; a row with no face is not counted."""
    turn = gaze.SETTINGS["max_head_turn_deg"]
    rows = [
        (0.0, turn + 1, 0.0, 0.0, LEVEL),
        (-turn * 0.8, turn * 0.8, 0.0, 0.0, LEVEL),
        (0.0, 0.0, 0.0, 1.01 / K, LEVEL),
        (0.0, 0.0, 0.0, 0.0, LEVEL),
        (numpy.nan,) * 5,
    ]
    result = _run(_faces(rows))
    out = from_wire_form(result["outputs"]["gaze"])
    assert isinstance(out, Intervals) and out.values is not None
    assert numpy.isnan(out.values).all(axis=1).tolist() == [True, True, True, False, True]
    assert result["notes"] == [{"backend": "numpy", "counts": {"faces_beyond_range": 3}}]
    assert "notes" not in _run(_faces(rows[3:]))


@logic
def test_each_item_is_computed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The outputs and the note come from one reading of an item's faces."""
    calls: list[None] = []
    within = gaze.within

    def counted(*args: Any) -> numpy.ndarray:  # noqa: ANN401
        calls.append(None)
        return within(*args)

    monkeypatch.setattr(gaze, "within", counted)
    faces = wire_form(_faces([(0.0, 80.0, 0.0, 0.0, LEVEL)]))
    items = [{"id": name, "inputs": {"faces": faces}} for name in ("a", "b")]
    results = gaze.handle(None, items, {})
    assert len(calls) == 2 and all(r["notes"] and "gaze" in r["outputs"] for r in results)
