"""`video.kinematics`: joint angles, point speeds, and spectral arc length smoothness from body points."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
import pytest
from senselab.signal.tasks import summarize
from senselab.video.tasks import kinematics
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

logic = pytest.mark.logic
POINTS = ("left_shoulder", "left_elbow", "left_wrist", "right_shoulder")
"""The points the tests give, in column order."""


def _row(  # noqa: PLR0913 - a made pose row names each point it places
    t: float,
    wrist: tuple[float, float] = (10.0, 10.0),
    *,
    shoulder: tuple[float, float] = (0.0, 0.0),
    elbow: tuple[float, float] = (10.0, 0.0),
    right: tuple[float, float] = (20.0, 0.0),
    label: str = "T0",
    track: float | None = None,
    scores: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    return {
        "t": t,
        "label": label,
        "track": track,
        "places": {
            "left_shoulder": shoulder,
            "left_elbow": elbow,
            "left_wrist": wrist,
            "right_shoulder": right,
        },
        "scores": dict(scores or {}),
    }


def _poses(rows: Sequence[Mapping[str, Any]]) -> Intervals:
    """Return `rows` as poses, each with every point's `x`, `y` and `score`, and a `track` column when given."""
    names: list[str] = []
    for point in POINTS:
        names += [f"{point}_x", f"{point}_y", f"{point}_score"]
    if any(row.get("track") is not None for row in rows):
        names.append("track")
    values: list[list[float]] = []
    for row in rows:
        line: list[float] = []
        for point in POINTS:
            place = row["places"][point]
            line += [float(place[0]), float(place[1]), row.get("scores", {}).get(point, 1.0)]
        if "track" in names:
            line.append(numpy.nan if row.get("track") is None else float(row["track"]))
        values.append(line)
    starts = numpy.array([round(float(row["t"]) * 1e9) for row in rows], dtype=numpy.int64)
    return Intervals(
        start_ns=starts,
        end_ns=starts + 1,
        label=numpy.array([row["label"] for row in rows], dtype=str),
        clock_id="c",
        time_step_ns=1,
        value_names=tuple(names),
        value_units=tuple("1" if name.endswith("_score") or name == "track" else "px" for name in names),
        values=numpy.array(values, dtype=float),
    )


def _spans(*stretches: tuple[float, float], label: int = 0) -> Intervals:
    starts = numpy.array([round(start * 1e9) for start, _ in stretches], dtype=numpy.int64)
    ends = numpy.array([round(end * 1e9) for _, end in stretches], dtype=numpy.int64)
    return Intervals(
        start_ns=starts,
        end_ns=ends,
        label=numpy.array([label] * len(stretches), dtype=numpy.int64),
        clock_id="c",
        time_step_ns=1,
        value_names=(),
        value_units=(),
        values=None,
    )


def _run(poses: Intervals, spans: Intervals, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    kinematics.load({})
    defaults: dict[str, Any] = {
        "joints": [("left_shoulder", "left_elbow", "left_wrist")],
        "points": ["left_wrist"],
        "reference_length": ("left_shoulder", "right_shoulder"),
        "min_score": 0.5,
        "longest_gap_s": 0.5,
    }
    [result] = kinematics.handle(
        None, [{"id": "a", "inputs": {"poses": wire_form(poses), "spans": wire_form(spans)}}], {**defaults, **params}
    )
    return result


def _column(result: dict[str, Any], port: str, name: str) -> numpy.ndarray:
    out = from_wire_form(result["outputs"][port])
    assert isinstance(out, Intervals) and out.values is not None
    return out.values[:, out.value_names.index(name)]


def _measures(rows: Sequence[Mapping[str, Any]], **params: Any) -> dict[str, numpy.ndarray]:  # noqa: ANN401
    result = _run(_poses(rows), _spans((0.0, 10.0)), **params)
    assert "outputs" in result, result
    out = from_wire_form(result["outputs"]["measures"])
    assert isinstance(out, Intervals) and out.values is not None
    return {name: out.values[:, i] for i, name in enumerate(out.value_names)}


@logic
def test_two_people_has_the_values_of_each_alone() -> None:
    """Many rows and spans: each person's speeds and smoothness do not depend on the other's rows."""
    rng = numpy.random.default_rng(0)
    walks = rng.standard_normal((2, 3000, 2)).cumsum(axis=1)
    rows = [_row(i / 10, tuple(walks[track, i]), track=float(track)) for i in range(3000) for track in (0, 1)]
    spans = _spans(*((start, start + 5.0) for start in range(0, 300, 5)))
    both = _run(_poses(rows), spans)
    for track in (0, 1):
        alone = _run(_poses([row for row in rows if row["track"] == track]), spans)
        for port, name in (("measures", "left_wrist_speed"), ("smoothness", "left_wrist_sal")):
            mine = _column(both, port, "track") == track
            numpy.testing.assert_array_equal(_column(both, port, name)[mine], _column(alone, port, name))


@logic
def test_a_right_angle_and_a_straight_arm() -> None:
    """The angle at the elbow is 90 degrees when the forearm turns, 180 when the arm is straight."""
    columns = _measures(
        [
            _row(0.0, wrist=(10.0, 10.0)),
            _row(0.1, wrist=(20.0, 0.0)),
        ]
    )
    assert columns["left_elbow_angle"] == pytest.approx([90.0, 180.0])


@logic
def test_points_in_one_place_have_no_angle() -> None:
    """A joint with no direction gives NaN, never 0."""
    columns = _measures([_row(0.0, wrist=(10.0, 0.0), elbow=(10.0, 0.0), shoulder=(10.0, 0.0))])
    assert numpy.isnan(columns["left_elbow_angle"][0])


@logic
def test_a_point_under_the_score_limit_has_no_angle_or_speed() -> None:
    """A score under `min_score` is missing, for the angle and for the speed of the next row."""
    columns = _measures(
        [
            _row(0.0, wrist=(0.0, 0.0), scores={"left_wrist": 0.4}),
            _row(0.1, wrist=(10.0, 0.0)),
        ]
    )
    assert numpy.isnan(columns["left_elbow_angle"][0])
    assert numpy.isnan(columns["left_wrist_speed"][1])


@logic
def test_a_point_moving_at_a_known_speed_with_uneven_times() -> None:
    """Speed is distance over the actual time between rows, and normalized by the shoulder length."""
    columns = _measures(
        [
            _row(0.0, wrist=(0.0, 0.0)),
            _row(0.1, wrist=(10.0, 0.0)),
            _row(0.3, wrist=(30.0, 0.0)),
        ]
    )
    assert columns["left_wrist_speed"] == pytest.approx([numpy.nan, 100.0, 100.0], nan_ok=True)
    assert columns["left_wrist_speed_normalized"] == pytest.approx([numpy.nan, 5.0, 5.0], nan_ok=True)


@logic
def test_two_tracks_interleaved_do_not_mix() -> None:
    """Each track's speed comes from its own previous row, not from the row before it in the input."""
    rows = [
        _row(0.0, wrist=(0.0, 0.0), track=1),
        _row(0.0, wrist=(100.0, 0.0), track=2),
        _row(0.1, wrist=(10.0, 0.0), track=1),
        _row(0.1, wrist=(100.0, 0.0), track=2),
    ]
    columns = _measures(rows)
    assert columns["left_wrist_speed"] == pytest.approx([numpy.nan, numpy.nan, 100.0, 0.0], nan_ok=True)


@logic
def test_a_speed_across_a_gap_is_missing() -> None:
    """A row with no point breaks the chain: the next speed is NaN, not a jump over the gap."""
    rows = [
        _row(0.0, wrist=(0.0, 0.0)),
        _row(0.1, wrist=(numpy.nan, numpy.nan)),
        _row(0.2, wrist=(20.0, 0.0)),
    ]
    columns = _measures(rows)
    assert numpy.isnan(columns["left_wrist_speed"]).tolist() == [True, True, True]


def _minimum_jerk(tau: float) -> float:
    """Return the minimum-jerk position share at phase `tau` in [0, 1]."""
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def _movement_rows(pause: bool, scale: float = 1.0) -> list[dict[str, Any]]:
    """Return rows of a wrist moving 100 pixels in x, smooth, or with a pause in the middle."""
    rows: list[dict[str, Any]] = []
    if not pause:
        for step in range(25):
            rows.append(_row(step * 0.05, wrist=(100.0 * scale * _minimum_jerk(step / 24), 0.0)))
    else:
        for step in range(9):
            rows.append(_row(step * 0.05, wrist=(50.0 * scale * _minimum_jerk(step / 8), 0.0)))
        for step in range(9, 17):
            rows.append(_row(step * 0.05, wrist=(50.0 * scale, 0.0)))
        for step in range(17, 25):
            rows.append(_row(step * 0.05, wrist=((50.0 + 50.0 * _minimum_jerk((step - 16) / 8)) * scale, 0.0)))
    return rows


@logic
def test_a_pause_makes_the_smoothness_worse() -> None:
    """A minimum-jerk movement is smoother than the same movement with a pause in it."""
    smooth = _column(_run(_poses(_movement_rows(False)), _spans((0.0, 2.0))), "smoothness", "left_wrist_sal")
    paused = _column(_run(_poses(_movement_rows(True)), _spans((0.0, 2.0))), "smoothness", "left_wrist_sal")
    assert numpy.isfinite(smooth).all() and numpy.isfinite(paused).all()
    assert paused[0] < smooth[0]


@logic
def test_the_smoothness_is_unchanged_when_the_movement_is_scaled() -> None:
    """Scaling the movement in pixels scales the speed, and the spectrum is normalized by its zero frequency."""
    small = _column(_run(_poses(_movement_rows(False, scale=1.0)), _spans((0.0, 2.0))), "smoothness", "left_wrist_sal")
    large = _column(_run(_poses(_movement_rows(False, scale=3.0)), _spans((0.0, 2.0))), "smoothness", "left_wrist_sal")
    assert large == pytest.approx(small)


@logic
def test_a_stretch_with_one_row_has_no_smoothness() -> None:
    """One row gives no speed profile, so its smoothness is NaN, not a number."""
    result = _run(_poses([_row(0.0)]), _spans((0.0, 1.0)))
    assert numpy.isnan(_column(result, "smoothness", "left_wrist_sal")).all()


@logic
def test_poses_without_a_named_point_are_refused() -> None:
    """The fault names the missing point instead of measuring from a wrong column."""
    poses = _poses([_row(0.0)]).model_copy(
        update={"value_names": ("left_wrist_x",), "value_units": ("px",), "values": numpy.zeros((1, 1))}
    )
    error = _run(poses, _spans((0.0, 1.0)), joints=[("left_shoulder", "left_elbow", "left_wrist")])["error"]
    assert isinstance(error, ContentFault) and "left_shoulder" in str(error)


@logic
def test_three_points_move_at_three_known_speeds_read_by_name() -> None:
    """Each point's speed and normalized speed stand under its own name, in the order of `points`."""
    rows = [
        _row(0.0, wrist=(0.0, 0.0), shoulder=(0.0, 0.0), elbow=(0.0, 0.0), right=(0.0, 0.0)),
        _row(0.1, wrist=(10.0, 0.0), shoulder=(0.0, 0.0), elbow=(20.0, 0.0), right=(30.0, 0.0)),
    ]
    columns = _measures(rows, points=["left_wrist", "left_elbow", "right_shoulder"])
    assert list(columns) == [
        "left_elbow_angle",
        "left_wrist_speed",
        "left_wrist_speed_normalized",
        "left_elbow_speed",
        "left_elbow_speed_normalized",
        "right_shoulder_speed",
        "right_shoulder_speed_normalized",
    ]
    assert columns["left_wrist_speed"] == pytest.approx([numpy.nan, 100.0], nan_ok=True)
    assert columns["left_wrist_speed_normalized"] == pytest.approx([numpy.nan, 100.0 / 30.0], nan_ok=True)
    assert columns["left_elbow_speed"] == pytest.approx([numpy.nan, 200.0], nan_ok=True)
    assert columns["left_elbow_speed_normalized"] == pytest.approx([numpy.nan, 200.0 / 30.0], nan_ok=True)
    assert columns["right_shoulder_speed"] == pytest.approx([numpy.nan, 300.0], nan_ok=True)
    assert columns["right_shoulder_speed_normalized"] == pytest.approx([numpy.nan, 300.0 / 30.0], nan_ok=True)


@logic
def test_the_published_spectral_arc_length_value() -> None:
    """The Gaussian profile at 100 Hz gives the authors' value, to five decimals."""
    times = numpy.arange(-1, 1, 0.01)
    profile = numpy.exp(-5 * times**2)
    assert kinematics.spectral_arc_length(profile, 100.0, 10.0, 0.05) == pytest.approx(-1.41403, abs=1e-5)


@logic
def test_a_zero_profile_has_no_spectral_arc_length() -> None:
    """A profile of zeros has no largest amplitude to divide by, so its arc length is NaN."""
    assert numpy.isnan(kinematics.spectral_arc_length(numpy.zeros(10), 100.0, 10.0, 0.05))


@logic
def test_the_smoothness_defaults_are_the_published_ones() -> None:
    """`max_freq_hz` defaults to 10 and the zero-padding level to 4."""
    params = kinematics.KinematicsParams(
        joints=[("left_shoulder", "left_elbow", "left_wrist")],
        points=["left_wrist"],
        reference_length=("left_shoulder", "right_shoulder"),
        min_score=0.5,
        longest_gap_s=0.5,
    )
    assert params.max_freq_hz == 10.0 and params.padding == 4


@logic
def test_measures_carry_track_first_and_summarize_over_it() -> None:
    """`measures` has `track` first when `poses` does, and `signal.summarize` groups by it."""
    rows = [
        _row(0.0, wrist=(0.0, 0.0), track=1),
        _row(0.0, wrist=(100.0, 0.0), track=2),
        _row(0.1, wrist=(10.0, 0.0), track=1),
        _row(0.1, wrist=(100.0, 0.0), track=2),
    ]
    result = _run(_poses(rows), _spans((0.0, 10.0)))
    assert "outputs" in result, result
    measures = from_wire_form(result["outputs"]["measures"])
    assert isinstance(measures, Intervals) and measures.values is not None
    assert measures.value_names[0] == "track"
    assert measures.values[:, 0].tolist() == [1.0, 2.0, 1.0, 2.0]
    [summary_result] = summarize.handle(
        None,
        [{"id": "a", "inputs": {"measures": wire_form(measures)}}],
        {"stats": ["mean"], "over_column": "track"},
    )
    assert "outputs" in summary_result, summary_result
    summary = from_wire_form(summary_result["outputs"]["summary"])
    assert isinstance(summary, Intervals) and summary.values is not None
    assert summary.value_names[0] == "track"
    by_track = {row[0]: row for row in summary.values.tolist()}
    index = summary.value_names.index("left_wrist_speed.mean")
    assert by_track[1.0][index] == pytest.approx(100.0) and by_track[2.0][index] == pytest.approx(0.0)


@logic
def test_rows_without_a_track_are_put_in_time_order() -> None:
    """A group without a `track` is measured in time order, not in the order of the input."""
    rows = [
        _row(0.2, wrist=(20.0, 0.0)),
        _row(0.0, wrist=(0.0, 0.0)),
        _row(0.1, wrist=(10.0, 0.0)),
    ]
    columns = _measures(rows)
    assert columns["left_wrist_speed"] == pytest.approx([100.0, numpy.nan, 100.0], nan_ok=True)


@logic
def test_a_step_longer_than_longest_gap_gives_no_speed() -> None:
    """A step longer than `longest_gap_s` gives NaN for the speed at its end, not an average over the hole."""
    columns = _measures(
        [
            _row(0.0, wrist=(0.0, 0.0)),
            _row(0.1, wrist=(10.0, 0.0)),
            _row(0.3, wrist=(30.0, 0.0)),
        ],
        longest_gap_s=0.15,
    )
    assert columns["left_wrist_speed"] == pytest.approx([numpy.nan, 100.0, numpy.nan], nan_ok=True)


@logic
def test_a_span_holding_a_long_step_has_no_smoothness() -> None:
    """A constant speed is smooth, but a span holding a step longer than `longest_gap_s` has no smoothness."""
    rows = [
        _row(0.0, wrist=(0.0, 0.0)),
        _row(0.1, wrist=(10.0, 0.0)),
        _row(0.2, wrist=(20.0, 0.0)),
        _row(0.7, wrist=(70.0, 0.0)),
        _row(0.8, wrist=(80.0, 0.0)),
    ]
    gapped = _column(_run(_poses(rows), _spans((0.0, 1.0)), longest_gap_s=0.2), "smoothness", "left_wrist_sal")
    whole = _column(_run(_poses(rows), _spans((0.0, 1.0)), longest_gap_s=1.0), "smoothness", "left_wrist_sal")
    assert numpy.isnan(gapped).all()
    assert whole == pytest.approx([kinematics.spectral_arc_length(numpy.array([100.0] * 4), 10.0, 10.0, 0.05)])


@logic
def test_smoothness_uses_the_speeds_of_the_span_only() -> None:
    """The first row of a span keeps its speed from before the span, and that speed is not in its smoothness."""
    rows = [
        _row(0.0, wrist=(0.0, 0.0)),
        _row(1.0, wrist=(10.0, 0.0)),
        _row(1.1, wrist=(20.0, 0.0)),
        _row(1.2, wrist=(30.0, 0.0)),
        _row(1.3, wrist=(40.0, 0.0)),
    ]
    smoothness = _column(_run(_poses(rows), _spans((1.0, 2.0)), longest_gap_s=0.2), "smoothness", "left_wrist_sal")
    assert smoothness == pytest.approx([kinematics.spectral_arc_length(numpy.array([100.0] * 3), 10.0, 10.0, 0.05)])


@logic
def test_smoothness_is_labeled_by_the_span_with_and_without_a_track() -> None:
    """The label of a `smoothness` row is the span's label, whether `poses` has a `track` or not."""
    rows = [_row(0.0, wrist=(0.0, 0.0)), _row(0.1, wrist=(10.0, 0.0)), _row(0.2, wrist=(20.0, 0.0))]
    plain = from_wire_form(_run(_poses(rows), _spans((0.0, 1.0), label=9))["outputs"]["smoothness"])
    tracked_rows = [_row(row["t"], wrist=row["places"]["left_wrist"], track=1) for row in rows]
    tracked = from_wire_form(_run(_poses(tracked_rows), _spans((0.0, 1.0), label=7))["outputs"]["smoothness"])
    assert isinstance(plain, Intervals) and plain.label.tolist() == [9]
    assert isinstance(tracked, Intervals) and tracked.label.tolist() == [7]


@logic
def test_smoothness_without_a_track_refuses_more_than_one_label() -> None:
    """Without a `track`, poses with two labels cannot be told apart; the refusal says what to do."""
    rows = [
        _row(0.0, wrist=(0.0, 0.0), label="ada"),
        _row(0.1, wrist=(10.0, 0.0), label="bo"),
    ]
    result = _run(_poses(rows), _spans((0.0, 1.0)))
    error = result["error"]
    assert isinstance(error, ContentFault)
    assert "track" in str(error) and "select_rows" in str(error)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=n)
        for n, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if n.startswith("video.kinematics")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
