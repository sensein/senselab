# `metrics.box_detection`

The boxes found, missed, and given falsely in the labeled frames, at one overlap.

**Helps answer:** [How well does a model do on my data?](../questions/evaluating-models/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Comparing tools that find faces or people, on videos you have labeled.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-box-detection)

</div>

## What you get

### `metric` (Metric)

- **Units:** A fraction; for `false_per_frame`, boxes per frame.
- **Time resolution:** One number per comparison.

## Example

```python
import numpy
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.video_io import open_video

import senselab as sl

# Your labels: the second of the frame, and the left, top, width, and height of the face in pixels.
labeled = numpy.array([[0.0, 100, 80, 60, 70], [0.5, 104, 80, 60, 70], [0.5, 400, 90, 50, 60]])
start = (labeled[:, 0] * 1e9).round().astype("int64")
faces = Intervals(
    start_ns=start,
    end_ns=start + 1,
    label=["camera"] * len(start),  # as the tile below
    clock_id="labels",
    time_step_ns=1,
    value_names=("x", "y", "width", "height"),
    value_units=("px",) * 4,
    values=labeled[:, 1:],
)

# One camera: the whole frame, from the start to past the end (a day, in nanoseconds).
video = open_video("home.mp4")
day_ns = 24 * 3600 * 1_000_000_000
whole = Intervals(
    start_ns=[0], end_ns=[day_ns], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1
)
recordings = sl.Dataset.from_records([{"id": "home", "inputs": {"video": video, "tiles": whole}}])
tools = {"boxes": sl.video.FaceBoxes(fps=8), "landmarks": sl.video.FaceLandmarks(fps=8)}
for measure in ("recall", "false_per_frame", "frames"):
    metric = sl.metrics.BoxDetection(measure=measure)
    print(sl.evaluation.compare(tools, recordings, metric=metric, references={"home": faces}))
```

## Limits and accuracy

- Results depend on the overlap; report it. Tools box more or less of a head than labels do, and one whose boxes are only wider counts as missing the face: compare them with `overlap="smaller"` too.
- A frame in which a tool has no row counts as not looked at, not as missed, unless you set `skipped="missed"`. Tools look at some frames only: at `fps=8`, a video of 29.97 frames a second gives about a quarter of the frames labeled every half second. Label frames that the tools look at, such as those at the times of their rows. A comparison prints how many each tool looked at, for which it scores each recording a second time.
- `false_per_frame` counts each tile of a picture as a frame.
- A box on somebody the labels leave out is false. Mark such places with `ignore`.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-box-detection` (stack `metric`) | The only backend: the standard computation, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score the boxes of a tool, such as faces or people, against labeled ones, frame by frame.

Both sides are rows with the four columns of a box, as the video tools give them: a row for each box and frame,
whose label is the tile. A frame that was looked at and has no box is a row with a missing (NaN) box. A frame
without a row was not looked at. `skipped` says whether such a labeled frame is left out or its boxes are missed.
The misses of a tool that writes no row where it finds nothing are so not counted: give it such rows, or set
`skipped="missed"`. Frames that have no label count nowhere. The labeled frame and the tool's that are each other's
nearest in time, within `tolerance_s`, are one.

In each frame the tool's boxes go in the order of their `score`, the highest first, or as given without one. Each
takes the labeled box that it overlaps most, by `min_overlap` or more, and that no other has taken. One that takes
none is false, a second box on one face too. This is how COCO counts, at one
overlap, but for a label to be ignored together with a height limit or `only`: a box can then take a label of
another height before the ignored one, and a second box there is false.

A labeled box with a value above 0 in a column `ignore`, such as a crowd or a drawing, is not to be found. Any
number of boxes that find nobody else, and have at least `min_overlap` of their own area in it, count nowhere.

Each measure but `frames` pools over recordings as counts. Average precision does not:
`senselab.evaluation.box_report` gives it for a dataset. The
result's record, under `senselab:validation`, counts the labeled frames (`labeled_frames`), those the tool did not
look at (`labeled_frames_not_looked_at`) with the boxes to be found in them (`boxes_in_them`), the tool's frames
that have no label (`frames_without_a_label`), and its boxes that count nowhere (`boxes_ignored`).

`senselab.metrics.box_detection(...)` runs the task once. `senselab.metrics.BoxDetection(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.box_detection", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {"measure": "recall"}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `reference` | `Intervals` | The labeled boxes, a row for each box and labeled frame, with the tile as its label. A frame without anybody is a row with a missing (NaN) box. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `hypothesis` | `Intervals` | The boxes to score, such as the faces of `video.face_boxes`. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `metrics.box_detection`; `min_overlap` and `tolerance_s` have the packaged value when None.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `measure` | `"recall"` or `"precision"` or `"f1"` or `"false_per_frame"` or `"frames"` | required | What to score: `recall`, the share of the labeled boxes that were found; `precision`, the share of the boxes given that are right; `f1`, both in one; `false_per_frame`, the false boxes over the frames counted, each tile of a picture being one; or `frames`, the share of the labeled frames that the tool looked at. |
| `reference_box` | string or null | `null` | What the names of the box's columns in `reference` start with: `face_` for `face_x`, `face_y`, `face_width`, and `face_height`, an empty text for `x`, `y`, `width`, and `height`. None: the only box the rows have. |
| `hypothesis_box` | string or null | `null` | The same for the box in `hypothesis`. None: the only box they have. |
| `overlap` | `"union"` or `"smaller"` | `"union"` | How much two boxes overlap: the area they share over the area they cover together (`union`), or over that of the `smaller` one, for tools that box more or less of a person than the labels do. |
| `min_overlap` | number (maximum 1, exclusiveMinimum 0) or null | `null` | The least overlap of a box with a labeled one for the two to be one. None: the packaged value. |
| `min_score` | number or null | `null` | The lowest score of a box that counts, in the column `score` of the same start as the box's. None: every box the tool gave. |
| `only` | string or null | `null` | A column of `reference`, such as `child`: only the labeled boxes where it is above 0 are to be found. The others are neither missed nor, when found, false. None: all of them. |
| `min_height` | number (minimum 0) or null | `null` | The least height of the labeled boxes that are to be found, in the unit of the box. A lower box of the tool that finds none is not false. None: any. |
| `max_height` | number (exclusiveMinimum 0) or null | `null` | The same for the height that a box is under. None: any. |
| `tolerance_s` | number (minimum 0) or null | `null` | The most seconds between the start of a labeled frame and that of the tool's for them to be one. None: the packaged value. |
| `skipped` | `"left_out"` or `"missed"` | `"left_out"` | What a labeled frame is that the tool did not look at, one where it has no row: `left_out` of the count, or what is labeled in it `missed`. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-box-detection` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.box_detection.json](metrics.box_detection.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `labeled_frames`, frames with a label; `labeled_frames_not_looked_at`, labeled frames that the tool did not look at; `frames_without_a_label`, frames of the tool that have no label, which are not scored; `boxes_in_them`, labeled boxes in the frames that the tool did not look at; `boxes_ignored`, boxes of the tool that count neither as right nor as false.
