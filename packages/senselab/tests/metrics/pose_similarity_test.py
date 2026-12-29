"""`metrics.pose_similarity`: known answers by hand, points and people without a label, pairing, and refusals."""

import math
from typing import Any

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from senselab.metrics.tasks import pose_similarity
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals, Metric
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault, UnsupportedInput

NAN = float("nan")
FRAME = 40_000_000
AREA = 10_000.0
NOSE, WRIST = 0.026, 0.062
"""COCO's constants of the two points used here."""
BOX = ("x", "y", "width", "height")
Pose = dict[str, tuple[float, float]]


def off(constant: float, likeness: float) -> float:
    """Return how far a point of `constant` is from its label, with `AREA`, for it to be that alike."""
    return math.sqrt(-math.log(likeness) * 8 * constant**2 * AREA)


def poses(*rows: tuple[int, Pose], extra: dict[str, list[float]] | None = None, **changed: Any) -> Intervals:  # noqa: ANN401
    """Return a row for each frame number and pose of `rows`, a point it lacks being NaN, with the columns `extra`."""
    given = {"unit": "px", "tile": "frame", "points": ("nose", "left_wrist"), "box_unit": "px"} | changed
    extra = extra or {}
    start = numpy.array([frame * FRAME for frame, _ in rows], dtype=numpy.int64)
    area = {"1": "1"}.get(given["unit"], given["unit"] + "^2")
    values = [
        [v for point in given["points"] for v in pose.get(point, (NAN, NAN))] + [extra[name][i] for name in extra]
        for i, (_, pose) in enumerate(rows)
    ]
    names = (*(f"{point}_{axis}" for point in given["points"] for axis in "xy"), *extra)
    return Intervals(
        start_ns=start,
        end_ns=start + FRAME,
        label=numpy.array([given["tile"]] * len(rows), dtype=str),
        clock_id="recording",
        time_step_ns=1,
        value_names=names,
        value_units=(
            *(given["unit"],) * (2 * len(given["points"])),
            *(area if name == "area" else given["box_unit"] if name in BOX else "1" for name in extra),
        ),
        values=numpy.array(values, dtype=float).reshape(-1, len(names)),
    )


def labeled(*rows: tuple[int, Pose], unit: str = "px", **extra: list[float]) -> Intervals:
    """Return the labeled poses `rows`, each of a person of `AREA`; one without a point is of nobody."""
    return poses(*rows, extra={"area": [AREA if pose else NAN for _, pose in rows], **extra}, unit=unit)


def run(reference: Intervals, hypothesis: Intervals, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the result of the one item."""
    items = [{"id": "a", "inputs": {"reference": reference, "hypothesis": hypothesis}}]
    [result] = pose_similarity.handle(pose_similarity.load({}), items, params)
    return result


def parts(reference: Intervals, hypothesis: Intervals, measure: str, **params: Any) -> tuple[Any, Any]:  # noqa: ANN401
    """Return the numerator and the denominator of `measure`."""
    result = run(reference, hypothesis, measure=measure, **params)
    assert "outputs" in result, result
    metric = from_wire_form(result["outputs"]["metric"])
    assert isinstance(metric, Metric)
    return metric.numerator, metric.denominator


HERE: Pose = {"nose": (100, 100), "left_wrist": (150, 200)}
THERE: Pose = {"nose": (600, 100), "left_wrist": (650, 200)}


@pytest.mark.logic
def test_the_likeness_is_the_mean_over_the_labeled_points() -> None:
    """One point is right and the other half alike: 0.75; with only the first labeled it is 1."""
    found = poses((0, {"nose": (100, 100), "left_wrist": (150 + off(WRIST, 0.5), 200)}))
    assert parts(labeled((0, HERE)), found, "oks") == (pytest.approx(0.75), 1)
    assert parts(labeled((0, {"nose": (100, 100)})), found, "oks") == (pytest.approx(1.0), 1)


@pytest.mark.logic
def test_a_labeled_point_that_the_tool_leaves_out_counts_as_0() -> None:
    """Whether the value is missing or the column is not there at all."""
    assert parts(labeled((0, HERE)), poses((0, {"nose": (100, 100)})), "oks") == (0.5, 1)
    assert parts(labeled((0, HERE)), poses((0, HERE), points=("nose",)), "oks") == (0.5, 1)


@pytest.mark.logic
def test_a_person_without_a_pose_counts_as_0_and_is_counted() -> None:
    """Of two people one has a pose; a person without a labeled point is not counted."""
    reference = labeled((0, HERE), (0, THERE), (0, {}))
    assert parts(reference, poses((0, THERE)), "oks") == (1, 2)
    assert parts(reference, poses((0, THERE)), "without_pose") == (1, 2)
    assert parts(reference, poses((0, {})), "without_pose") == (2, 2)


@pytest.mark.logic
def test_poses_go_to_people_so_that_they_are_most_alike_together() -> None:
    """In any order of the rows, and a pose too many is nobody's."""
    reference = labeled((0, HERE), (0, THERE))
    assert parts(reference, poses((0, THERE), (0, HERE), (0, HERE)), "oks") == (2, 2)
    assert parts(reference, poses((0, THERE), (0, HERE), (0, HERE)), "without_pose") == (0, 2)


@pytest.mark.logic
def test_recall_is_the_share_of_people_with_a_pose_alike_enough() -> None:
    """A pose of 0.6 is one at 0.5, the packaged value, and none at 0.75."""
    found = poses((0, {"nose": (100 + off(NOSE, 0.6), 100), "left_wrist": (150 + off(WRIST, 0.6), 200)}))
    assert parts(labeled((0, HERE)), found, "recall") == (1, 1)
    assert parts(labeled((0, HERE)), found, "recall", min_oks=0.75) == (0, 1)


@pytest.mark.logic
def test_the_area_is_a_column_or_a_share_of_the_box() -> None:
    """The reference says it in `area`, or the call names a share of its box; with neither it is refused."""
    found = poses((0, {"nose": (100 + off(NOSE, 0.5), 100)}))
    boxed = poses((0, {"nose": (100, 100)}), extra={"x": [50.0], "y": [50.0], "width": [100.0], "height": [200.0]})
    assert parts(boxed, found, "oks", box_share=0.5) == (pytest.approx(0.5), 1)
    error = run(boxed, found, measure="oks")["error"]
    assert isinstance(error, UnsupportedInput) and "box_share" in str(error)
    error = run(poses((0, HERE), extra={"area": [NAN]}), found, measure="oks")["error"]
    assert isinstance(error, ContentFault) and "area" in str(error)


@pytest.mark.logic
def test_constants_that_are_given_say_which_points_are_compared() -> None:
    """A point that is not in `spread` is not compared; one that COCO has no constant for can be."""
    toe: dict[str, Any] = {"points": ("nose", "left_heel")}
    reference = poses((0, {"nose": (0, 0), "left_heel": (50, 50)}), extra={"area": [AREA]}, **toe)
    found = poses((0, {"nose": (400, 0), "left_heel": (50, 50)}), **toe)
    assert parts(reference, found, "oks", spread={"left_heel": 0.09}) == (1, 1)
    assert parts(reference, found, "oks")[0] == pytest.approx(0, abs=1e-9)
    error = run(reference, found, measure="oks", spread={"left_knee": 0.09})["error"]
    assert isinstance(error, UnsupportedInput) and "left_knee" in str(error)


@pytest.mark.logic
def test_people_to_ignore_and_others_than_asked_for_are_not_counted() -> None:
    """Neither is missed, and the pose of one is not given to somebody else in place of a better one."""
    reference = labeled((0, HERE), (0, THERE), ignore=[0, 1])
    assert parts(reference, poses((0, THERE)), "without_pose") == (1, 1)
    children = labeled((0, HERE), (0, THERE), child=[0, 1])
    assert parts(children, poses((0, HERE)), "oks", only="child") == (0, 1)


@pytest.mark.logic
def test_frames_the_tool_did_not_look_at_are_left_out_or_missed() -> None:
    """By default they count nowhere, and the note says how many."""
    reference = labeled((0, HERE), (1, HERE), (2, {}), (0, {}), area=[AREA, AREA, NAN, AREA])
    found = poses((0, HERE), (3, HERE))
    assert parts(reference, found, "oks") == (1, 1)
    assert parts(reference, found, "oks", skipped="missed") == (1, 2)
    assert parts(reference, found, "without_pose", skipped="missed") == (1, 2)
    assert parts(reference, found, "frames") == (1, 3)
    [note] = run(reference, found, measure="oks")["notes"]
    assert note["counts"] == {
        "labeled_frames": 3,
        "labeled_frames_not_looked_at": 2,
        "people_in_them": 1,
        "frames_without_a_label": 1,
        "people_without_a_labeled_point": 1,
    }


@pytest.mark.logic
def test_a_pose_of_somebody_else_does_not_hide_a_person_without_one() -> None:
    """One is missed, and somebody without a label far off is found, or somebody beside, who is a little alike."""
    far: Pose = {"nose": (3100, 100), "left_wrist": (3150, 200)}
    beside: Pose = {"nose": (400, 100), "left_wrist": (150 + off(WRIST, 0.18), 200)}
    for other in (far, beside):
        assert parts(labeled((0, HERE)), poses((0, other)), "without_pose") == (1, 1)
        assert parts(labeled((0, HERE)), poses((0, other)), "oks") == (0, 1)
    assert parts(labeled((0, HERE)), poses((0, beside)), "without_pose", min_oks_to_match=0.05) == (0, 1)


@pytest.mark.logic
def test_the_record_names_the_labeled_points_that_the_tool_never_gives() -> None:
    """A column that is not there and one that is always empty; not where the tool found nobody at all."""
    reference = labeled((0, HERE), (0, THERE), (1, {"nose": (1, 1)}))
    for found in (poses((0, HERE), points=("nose",)), poses((0, {"nose": (100, 100)}))):
        [note] = run(reference, found, measure="oks")["notes"]
        assert note["counts"]["people_with_absent_left_wrist"] == 2
        assert "people_with_absent_nose" not in note["counts"]
    [note] = run(reference, poses((0, {})), measure="oks")["notes"]
    assert not [name for name in note["counts"] if "absent" in name]
    apart = labeled((0, HERE), (0, THERE), ignore=[0, 1])
    [note] = run(apart, poses((0, HERE), points=("nose",)), measure="oks")["notes"]
    assert note["counts"]["people_with_absent_left_wrist"] == 1


@pytest.mark.logic
def test_an_area_or_a_box_in_another_unit_than_the_points_is_refused() -> None:
    """With points as shares of the picture and an area in pixels every pose would be fully alike."""
    shares = labeled((0, HERE), unit="1")
    assert parts(shares, poses((0, HERE), unit="1"), "oks") == (1, 1)
    units = tuple("px^2" if name == "area" else unit for name, unit in zip(shares.value_names, shares.value_units))
    error = run(shares.model_copy(update={"value_units": units}), poses((0, HERE), unit="1"), measure="oks")["error"]
    assert isinstance(error, UnsupportedInput) and "'px^2'" in str(error)
    box = {"x": [50.0], "y": [50.0], "width": [100.0], "height": [200.0]}
    error = run(poses((0, HERE), extra=box, box_unit="1"), poses((0, HERE)), measure="oks", box_share=0.5)["error"]
    assert isinstance(error, UnsupportedInput) and "box" in str(error)


@pytest.mark.logic
def test_two_units_are_refused() -> None:
    """A place in pixels is not compared with one in meters."""
    error = run(labeled((0, HERE)), poses((0, HERE), unit="m"), measure="oks")["error"]
    assert isinstance(error, UnsupportedInput) and "'m'" in str(error)


@pytest.mark.logic
@given(st.lists(st.tuples(st.integers(0, 500), st.integers(0, 500)), min_size=1, max_size=6), st.integers(0, 6))
def test_people_with_and_without_a_pose_are_all_of_them(places: list[tuple[int, int]], given_poses: int) -> None:
    """The labels are fully alike themselves, and as many people lack a pose as there are poses too few."""
    people: list[tuple[int, Pose]] = [
        (0, {"nose": place, "left_wrist": (place[0] + 5, place[1] + 9)}) for place in places
    ]
    reference = labeled(*people)
    assert parts(reference, poses(*people), "oks") == (pytest.approx(len(people)), len(people))
    found = poses((0, {}), *people[:given_poses])
    assert parts(reference, found, "without_pose") == (len(people) - min(given_poses, len(people)), len(people))


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=name)
        for name, case in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith(("metrics.pose_similarity::", "numpy-pose-similarity::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
