"""`video.kinematics`: joint angles, point speeds, and smoothness from the body points of `video.body_pose`.

The backend `numpy` and its worker (`load`, `handle`) are this module. It runs no model.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field, field_validator
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.video.tasks.kinematics"
Point = tuple[str, str, str]
"""A joint: the first and third points, and the middle point the angle is at."""
JOINT_POINTS = 3  # invariant: a joint names three points
FEWEST_SPEEDS = 2  # invariant: a speed profile needs at least two speeds for a spectrum


class KinematicsParams(TaskParams):
    """Params of `video.kinematics`: the joints, the points, the reference length, and the smoothness settings."""

    joints: tuple[Point, ...] = Field(
        min_length=1,
        description="Each joint as three point names: the first and third, and the middle point the angle is at, "
        "such as `left_shoulder`, `left_elbow`, `left_wrist`. The angle is named by the middle point.",
        examples=[[["left_shoulder", "left_elbow", "left_wrist"]]],
        json_schema_extra={"contract_probe": [["left_shoulder", "left_elbow", "left_wrist"]]},
    )
    points: tuple[str, ...] = Field(
        min_length=1,
        description="The points whose speed is measured, such as `left_wrist`.",
        examples=[["left_wrist"]],
        json_schema_extra={"contract_probe": ["left_wrist"]},
    )
    reference_length: tuple[str, str] = Field(
        description="Two point names whose distance in pixels divides each speed, such as the two shoulders. "
        "The distance is taken at the row of the speed.",
        examples=[["left_shoulder", "right_shoulder"]],
        json_schema_extra={"contract_probe": ["left_shoulder", "right_shoulder"]},
    )
    min_score: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="The lowest score of a point that is used; a point under it, or with a missing place, gives NaN. "
        "Scores have a scale of their own for each backend of `video.body_pose`, so this is stated, not packaged.",
        examples=[0.5],
        json_schema_extra={"contract_probe": 0.5},
    )
    longest_gap_s: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="The longest time between the starts of two rows of a track that a speed may span, in seconds. "
        "A longer step gives NaN for the speed, and for the smoothness of a span that holds it.",
        examples=[0.5],
        json_schema_extra={"contract_probe": 0.5},
    )
    max_freq_hz: float = Field(
        default=10.0,
        gt=0,
        allow_inf_nan=False,
        description="The highest frequency kept in the spectral arc length, in Hz.",
        examples=[10.0],
    )
    amplitude_threshold: float = Field(
        default=0.05,
        ge=0,
        lt=1,
        allow_inf_nan=False,
        description="The lowest share of the largest spectral amplitude kept in the spectral arc length: the "
        "stretch from the first to the last amplitude at least this share is measured.",
        examples=[0.05],
    )
    padding: int = Field(
        default=4,
        ge=0,
        description="The zero-padding level of the spectral arc length: the transform length is "
        "`2 ** (ceil(log2(n)) + padding)` for a profile of `n` speeds, with zeros added at the end.",
        examples=[4],
    )

    @field_validator("joints")
    @classmethod
    def _joints_are_three_distinct_points(cls, value: tuple[Point, ...]) -> tuple[Point, ...]:
        """Refuse a joint that repeats a point, names an empty point, or shares a middle point with another."""
        for joint in value:
            if not all(joint) or len(set(joint)) != JOINT_POINTS:
                raise ValueError(f"a joint is three distinct point names, got {list(joint)}")
        if len({joint[1] for joint in value}) != len(value):
            raise ValueError(f"two joints have the same middle point: {[joint[1] for joint in value]}")
        return value

    @field_validator("points")
    @classmethod
    def _points_are_named_once(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse an empty point name or one named twice."""
        if not all(value) or len(set(value)) != len(value):
            raise ValueError(f"points are named once each, got {list(value)}")
        return value

    @field_validator("reference_length")
    @classmethod
    def _reference_is_two_distinct_points(cls, value: tuple[str, str]) -> tuple[str, str]:
        """Refuse a reference length of one point or an empty name."""
        if not all(value) or value[0] == value[1]:
            raise ValueError(f"a reference length is two distinct point names, got {list(value)}")
        return value


@task(
    name="video.kinematics",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("poses", "spans"), property="clock_id"),),
    input_forms={"poses": "senselab.video.tasks.forms:body_points"},
)
class Kinematics:
    """Measure joint angles and point speeds from `poses`, and the smoothness of each point in each span.

    `poses` is the output `poses` of `video.body_pose`: one row per person and frame, with `<point>_x`, `<point>_y`
    in pixels and `<point>_score`. `spans` are stretches on the same clock, such as the turns of a recording.

    `measures` has the rows of `poses`, in their order, with `track` first when `poses` has that column, then
    `<middle>_angle` in degrees from 0 to 180 for each joint, the angle between the two arms at the middle point
    in the plane of the picture, and for each point, in the order of `points`, `<point>_speed` in pixels a
    second and `<point>_speed_normalized` in units of `reference_length` at that row. A speed is the distance
    from the previous row of the same group over the time between the rows, read from `start_ns`, never an
    assumed step. `smoothness` has a row for each span and each group with a row in it, labeled by the span
    and with `track` first when `poses` has that column, with `<point>_sal`, the spectral arc length
    (Balasubramanian et al., 2015) of the point's speed profile in the span, a number at most 0, closer to 0
    the smoother: the zero-padded spectrum is normalized by its largest amplitude, kept to `max_freq_hz`
    (10 unless set, and to half the rate of the rows when that is lower), and the arc length is taken over
    the stretch from the first to the last amplitude at least `amplitude_threshold`, in the plane of
    frequency over that stretch's span and amplitude.

    A point is used only when its place is finite and its score is at least `min_score`; a missing point, or one
    under the limit, gives NaN, never 0, and a speed across a row without the point is NaN. A step longer
    than `longest_gap_s` between the starts of two rows of a group gives NaN for the speed, and for the
    smoothness of a span that holds it. Rows are grouped by label and track when `poses` has a `track`
    column, a row without a track being its own group, and all together otherwise; each group is taken
    in time order. Without a `track` column, poses with more than one label are refused: give the rows
    a `track`, or keep one label with `signal.select_rows` first. A span with fewer than two
    speeds of a point, or with a NaN speed between them, has no smoothness (NaN). A summary over rows,
    such as a mean angle per track, is `signal.summarize` over `measures`.

    Pixels are places in the picture, not distances in the world. Turning toward the camera changes angles and
    lengths, so a normalized speed is free of the distance to the camera only for a body facing the camera. Body
    points jump from frame to frame, so smooth the `x` and `y` columns first, as in the example, and only then
    take a speed from them. It runs no model.
    """

    inputs = {"poses": Intervals, "spans": Intervals}
    outputs = {"measures": Intervals, "smoothness": Intervals}
    Params = KinematicsParams


@series.host_backend("video.kinematics", WORKER_MODULE, requirements=("numpy",), version="1")
class Numpy:
    """Joint angles, speeds, and spectral arc length in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _point(poses: Intervals, name: str, min_score: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the `(n, 2)` places of `name`, and which rows are usable at `min_score`."""
    if poses.values is None:
        raise ContentFault("the poses have no value columns; they come from video.body_pose")
    columns: dict[str, int] = {}
    for field, unit in (("x", "px"), ("y", "px"), ("score", "1")):
        column = f"{name}_{field}"
        if column not in poses.value_names:
            raise ContentFault(f"the poses have no column {column!r}; they come from video.body_pose")
        if poses.value_units[poses.value_names.index(column)] != unit:
            raise ContentFault(
                f"the column {column!r} is in {poses.value_units[poses.value_names.index(column)]!r}, not {unit!r}"
            )
        columns[field] = poses.value_names.index(column)
    places = poses.values[:, [columns["x"], columns["y"]]].astype(numpy.float64)
    score = poses.values[:, columns["score"]].astype(numpy.float64)
    usable = numpy.isfinite(places).all(axis=1) & numpy.isfinite(score) & (score >= min_score)
    return places, usable


def _angles(data: Mapping[str, tuple[numpy.ndarray, numpy.ndarray]], joints: tuple[Point, ...]) -> numpy.ndarray:
    """Return the angle in degrees at the middle point of each joint, NaN where any point is unusable or coincident."""
    angles = numpy.full((len(next(iter(data.values()))[0]), len(joints)), numpy.nan)
    for i, (first, middle, third) in enumerate(joints):
        places = [data[name][0] for name in (first, middle, third)]
        usable = [data[name][1] for name in (first, middle, third)]
        vectors = places[0] - places[1], places[2] - places[1]
        lengths = numpy.linalg.norm(vectors, axis=-1)
        good = usable[0] & usable[1] & usable[2] & (lengths[0] > 0) & (lengths[1] > 0)
        cosine = numpy.divide(
            (vectors[0] * vectors[1]).sum(axis=1),
            lengths[0] * lengths[1],
            out=numpy.zeros_like(lengths[0]),
            where=(lengths[0] > 0) & (lengths[1] > 0),
        )
        angles[good, i] = numpy.degrees(numpy.arccos(numpy.clip(cosine[good], -1.0, 1.0)))
    return angles


def _groups(poses: Intervals) -> tuple[list[numpy.ndarray], list[float | None]]:
    """Return each group's rows in time order, and each group's track (None without a `track` column).

    Raises:
        ContentFault: The `track` column is in another unit than `1`, or there is none and the labels are several.
    """
    tracks: numpy.ndarray | None = None
    if poses.values is not None and "track" in poses.value_names:
        index = poses.value_names.index("track")
        if poses.value_units[index] != "1":
            raise ContentFault(f"the column 'track' is in {poses.value_units[index]!r}, not '1'")
        tracks = poses.values[:, index].astype(numpy.float64)
    elif len(labels := sorted({str(label) for label in poses.label})) > 1:
        raise ContentFault(
            f"the poses have labels {labels} and no `track` column; give the rows a `track`, or keep one label with "
            "`signal.select_rows` first"
        )
    rows_of: dict[tuple[Any, ...], list[int]] = {}
    for row, label in enumerate(poses.label):
        if tracks is None:
            key: tuple[Any, ...] = ()
        elif numpy.isfinite(tracks[row]):
            key = (label, float(tracks[row]))
        else:
            key = (label, numpy.nan, row)
        rows_of.setdefault(key, []).append(row)
    groups = [numpy.array(rows)[numpy.argsort(poses.start_ns[rows], kind="stable")] for rows in rows_of.values()]
    return groups, [None if tracks is None else key[1] for key in rows_of]


def _speeds(
    poses: Intervals,
    data: Mapping[str, tuple[numpy.ndarray, numpy.ndarray]],
    params: KinematicsParams,
    groups: list[numpy.ndarray],
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the raw and reference-normalized speed of each point, one row per pose row."""
    (first, first_usable), (second, second_usable) = (data[name] for name in params.reference_length)
    length = numpy.linalg.norm(first - second, axis=1)
    reference = numpy.where(first_usable & second_usable & (length > 0), length, numpy.nan)
    raw = numpy.full((len(poses.start_ns), len(params.points)), numpy.nan)
    for group in groups:
        before, now = group[:-1], group[1:]
        step_s = (poses.start_ns[now] - poses.start_ns[before]) / NS_PER_S
        in_step = (step_s > 0) & (step_s <= params.longest_gap_s)
        for j, point in enumerate(params.points):
            places, usable = data[point]
            good = in_step & usable[before] & usable[now]
            moved = numpy.linalg.norm(places[now[good]] - places[before[good]], axis=1)
            raw[now[good], j] = moved / step_s[good]
    return raw, raw / reference[:, None]


def spectral_arc_length(
    profile: numpy.ndarray,
    fs: float,
    max_freq_hz: float,
    amplitude_threshold: float,
    padding: int = 4,
) -> float:
    """Return the spectral arc length of `profile` at rate `fs` Hz (Balasubramanian et al., 2015).

    The profile is zero-padded to `2 ** (ceil(log2(n)) + padding)` and transformed; amplitudes are divided by
    their largest value, kept from 0 to `max_freq_hz`, and measured only over the stretch from the first to
    the last amplitude at least `amplitude_threshold`, in the plane of frequency over that stretch's span and
    amplitude. NaN when there are fewer than two speeds, or one is missing, or all are 0.
    """
    if len(profile) < FEWEST_SPEEDS or not numpy.isfinite(profile).all() or not numpy.isfinite(fs) or fs <= 0:
        return float("nan")
    nfft = 2 ** (int(numpy.ceil(numpy.log2(len(profile)))) + padding)
    magnitudes = numpy.abs(numpy.fft.fft(profile, nfft))
    peak = magnitudes.max()
    if not numpy.isfinite(peak) or peak == 0:
        return float("nan")
    frequencies = numpy.fft.fftfreq(nfft, d=1.0 / fs)
    keep = (frequencies >= 0) & (frequencies <= max_freq_hz)
    frequencies, amplitudes = frequencies[keep], magnitudes[keep] / peak
    above = numpy.flatnonzero(amplitudes >= amplitude_threshold)
    if above.size == 0:
        return float("nan")
    first, last = int(above[0]), int(above[-1])
    if last == first:
        return 0.0
    stretch_f, stretch_a = frequencies[first : last + 1], amplitudes[first : last + 1]
    arc = numpy.sqrt((numpy.diff(stretch_f) / (stretch_f[-1] - stretch_f[0])) ** 2 + numpy.diff(stretch_a) ** 2)
    return float(-arc.sum())


def _smoothness(
    poses: Intervals,
    spans: Intervals,
    params: KinematicsParams,
    raw: numpy.ndarray,
    grouped: tuple[list[numpy.ndarray], list[float | None]],
) -> Intervals:
    """Return the spectral arc length of each point in each span, one row per span and group with a row in it."""
    groups = [(group, poses.start_ns[group], track) for group, track in zip(*grouped, strict=True)]
    kept: list[int] = []
    rows: list[list[float]] = []
    for span, (start, end) in enumerate(zip(spans.start_ns, spans.end_ns, strict=True)):
        for group, times, track in groups:
            first, last = numpy.searchsorted(times, (start, end))
            if first == last:
                continue
            # The speed of the first row comes from a row before the span.
            speeds, steps = raw[group[first + 1 : last]], numpy.diff(times[first + 1 : last])
            rate = NS_PER_S / float(numpy.median(steps)) if len(steps) else numpy.nan
            lengths = [
                spectral_arc_length(speed, rate, params.max_freq_hz, params.amplitude_threshold, params.padding)
                for speed in speeds.T
            ]
            kept.append(span)
            rows.append(lengths if track is None else [track, *lengths])
    names = ("track",) if "track" in poses.value_names else ()
    names = (*names, *(f"{point}_sal" for point in params.points))
    units = tuple("1" for _ in names)
    return Intervals(
        start_ns=spans.start_ns[kept],
        end_ns=spans.end_ns[kept],
        label=spans.label[kept],
        clock_id=spans.clock_id,
        time_step_ns=spans.time_step_ns,
        value_names=names,
        value_units=units,
        values=numpy.array(rows, dtype=numpy.float64).reshape(-1, len(names)),
    )


def _work(inputs: Mapping[str, Any], params: KinematicsParams) -> dict[str, Any]:
    """Return `measures` and `smoothness` for one pair of `poses` and `spans`."""
    poses, spans = series.series_of(inputs["poses"]), series.series_of(inputs["spans"])
    if poses.clock_id != spans.clock_id:
        raise ContentFault(f"the poses are on clock {poses.clock_id!r}, the spans on {spans.clock_id!r}")
    needed: dict[str, tuple[numpy.ndarray, numpy.ndarray]] = {}
    wanted = [name for joint in params.joints for name in joint]
    for name in dict.fromkeys([*wanted, *params.points, *params.reference_length]):
        needed[name] = _point(poses, name, params.min_score)
    assert poses.values is not None
    angles = _angles(needed, params.joints)
    grouped = _groups(poses)
    raw, normalized = _speeds(poses, needed, params, grouped[0])
    columns: list[tuple[str, str, numpy.ndarray]] = []
    if "track" in poses.value_names:
        columns.append(("track", "1", poses.values[:, poses.value_names.index("track")].astype(numpy.float64)))
    for i, joint in enumerate(params.joints):
        columns.append((f"{joint[1]}_angle", "deg", angles[:, i]))
    for j, point in enumerate(params.points):
        columns.append((f"{point}_speed", "px/s", raw[:, j]))
        columns.append((f"{point}_speed_normalized", "1", normalized[:, j]))
    measures = Intervals(
        start_ns=poses.start_ns,
        end_ns=poses.end_ns,
        label=poses.label,
        clock_id=poses.clock_id,
        time_step_ns=poses.time_step_ns,
        value_names=tuple(name for name, _, _ in columns),
        value_units=tuple(unit for _, unit, _ in columns),
        values=numpy.column_stack([column for _, _, column in columns]),
    )
    return {"measures": measures, "smoothness": _smoothness(poses, spans, params, raw, grouped)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"measures": ..., "smoothness": ...}}` per item, or its error."""
    return series.run_items(items, params, KinematicsParams, _work)
