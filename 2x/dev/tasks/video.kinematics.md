# `video.kinematics`

For each row of `poses`: `track` first when `poses` has that column, the angle in degrees at the middle point of each joint, and the speed of each named point in pixels a second, raw and divided by the reference length at that row.

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Measuring how a joint bends and how fast a point moves, and how smooth a movement is, from body points.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-kinematics)

</div>

## What you get

### `measures` (Intervals)

For each row of `poses`: `track` first when `poses` has that column, the angle in degrees at the middle point of each joint, and the speed of each named point in pixels a second, raw and divided by the reference length at that row.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the poses' clock; angles in degrees; speeds in px/s; normalized speeds without a unit.
- **Time resolution:** The rows of `poses`, in their order. A point that is missing, or under `min_score`, gives NaN, never 0, and a speed across a row without the point, or across a step longer than `longest_gap_s`, is NaN.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `smoothness` (Intervals)

For each span and each group with a row in it: the spectral arc length of each named point's speed profile in the span, at most 0, closer to 0 the smoother. Rows are labeled by the span and carry `track` first when `poses` has that column.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the spans' clock; smoothness without a unit.
- **Time resolution:** One row per span and group. A span with fewer than two speeds of a point, or with a NaN speed between them, has NaN.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import numpy
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.video_io import open_video

import senselab as sl

# One box around the child for 10 seconds, marked by hand, as a row for each tenth of a second.
video = open_video("home.mp4")
starts = numpy.arange(100) * 100_000_000
boxes = Intervals(
    start_ns=starts,
    end_ns=starts + 100_000_000,
    label=["child"] * 100,
    clock_id=video.anchor.clock_id,
    time_step_ns=1,
    value_names=("x", "y", "width", "height"),
    value_units=("px",) * 4,
    values=[[40.0, 20.0, 180.0, 400.0]] * 100,
)
poses = sl.video.body_pose(video, boxes).outputs["poses"]

# Body points jump from frame to frame, so take the running median of three rows for each place first.
values = poses.values.copy()
for column, name in enumerate(poses.value_names):
    if name.endswith(("_x", "_y")):
        values[1:-1, column] = numpy.median([values[:-2, column], values[1:-1, column], values[2:, column]], axis=0)
poses = poses.model_copy(update={"values": values})

# The stretch to measure smoothness in.
spans = Intervals(start_ns=[0], end_ns=[10_000_000_000], label=["start"], clock_id=poses.clock_id, time_step_ns=1)

result = sl.video.kinematics(
    poses,
    spans,
    joints=[("left_shoulder", "left_elbow", "left_wrist")],
    points=["left_wrist"],
    reference_length=("left_shoulder", "right_shoulder"),
    min_score=0.5,
    longest_gap_s=0.5,
)
measures, smoothness = result.outputs["measures"], result.outputs["smoothness"]

elbow = measures.values[:, measures.value_names.index("left_elbow_angle")]  # degrees, missing where not seen
```

## Limits and accuracy

- Angles and lengths are in the plane of the picture. A person turning toward the camera changes both, so a normalized speed is free of the distance to the camera only for a body facing the camera; pixels are not distances in the world.
- Body points jump from frame to frame, so speed needs smoothing first: smooth the `x` and `y` columns before the call, as in the example. This tool does not smooth.
- Scores have a scale of their own for each backend of `video.body_pose`, so `min_score` is stated by the caller, not packaged. A point under it gives NaN.
- Without a `track` column, `poses` with more than one label are refused: give the rows a `track`, or keep one label with `signal.select_rows` first.
- Smoothness uses the speed profile normalized by its largest spectral amplitude, kept to `max_freq_hz` (10 unless set), over the stretch from the first to the last amplitude at least `amplitude_threshold` (0.05 unless set), with zero-padding level `padding` (4 unless set). When the rate of the rows is under twice `max_freq_hz`, frequencies end at half the rate. It runs no model.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: geometry and a Fourier transform, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Measure joint angles and point speeds from `poses`, and the smoothness of each point in each span.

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

`senselab.video.kinematics(...)` runs the task once. `senselab.video.Kinematics(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.kinematics", "inputs": {"poses": "<object>", "spans": "<object>"}, "params": {"joints": [["left_shoulder", "left_elbow", "left_wrist"]], "points": ["left_wrist"], "reference_length": ["left_shoulder", "right_shoulder"], "min_score": 0.5, "longest_gap_s": 0.5}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `poses` | `Intervals` | The body points of `video.body_pose`: a row per person and frame, with `<point>_x` and `<point>_y` in pixels and `<point>_score`. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `spans` | `Intervals` | The stretches to measure smoothness in, on the same clock, such as the turns of a recording. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `video.kinematics`: the joints, the points, the reference length, and the smoothness settings.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `joints` | array of array | required | Each joint as three point names: the first and third, and the middle point the angle is at, such as `left_shoulder`, `left_elbow`, `left_wrist`. The angle is named by the middle point. |
| `points` | array of string | required | The points whose speed is measured, such as `left_wrist`. |
| `reference_length` | array | required | Two point names whose distance in pixels divides each speed, such as the two shoulders. The distance is taken at the row of the speed. |
| `min_score` | number (minimum 0) | required | The lowest score of a point that is used; a point under it, or with a missing place, gives NaN. Scores have a scale of their own for each backend of `video.body_pose`, so this is stated, not packaged. |
| `longest_gap_s` | number (exclusiveMinimum 0) | required | The longest time between the starts of two rows of a track that a speed may span, in seconds. A longer step gives NaN for the speed, and for the smoothness of a span that holds it. |
| `max_freq_hz` | number (exclusiveMinimum 0) | `10.0` | The highest frequency kept in the spectral arc length, in Hz. |
| `amplitude_threshold` | number (minimum 0) | `0.05` | The lowest share of the largest spectral amplitude kept in the spectral arc length: the stretch from the first to the last amplitude at least this share is measured. |
| `padding` | integer (minimum 0) | `4` | The zero-padding level of the spectral arc length: the transform length is `2 ** (ceil(log2(n)) + padding)` for a profile of `n` speeds, with zeros added at the end. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["poses", "spans"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[video.kinematics.json](video.kinematics.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
