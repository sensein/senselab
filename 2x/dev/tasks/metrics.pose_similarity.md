# `metrics.pose_similarity`

How alike the poses are to the labeled ones, or the share of people without one.

**Helps answer:** [How well does a model do on my data?](../questions/evaluating-models/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Comparing tools that find body points, on videos you have labeled.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-pose-similarity)

</div>

## What you get

### `metric` (Metric)

- **Units:** A fraction; for `oks`, 1 where every point is on its label.
- **Time resolution:** One number per comparison.

## Example

```python
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.video_io import open_video

import senselab as sl

video = open_video("home.mp4")
frames = [0, 500_000_000]  # nanoseconds from the start


def poses(places, area=()):
    """A row for each frame: the nose and the left wrist of one person, in pixels."""
    names = ("nose_x", "nose_y", "left_wrist_x", "left_wrist_y") + (("area",) if area else ())
    return Intervals(
        start_ns=frames,
        end_ns=[start + 1 for start in frames],
        label=["camera"] * len(frames),
        clock_id=video.anchor.clock_id,
        time_step_ns=1,
        value_names=names,
        value_units=("px",) * 4 + (("px^2",) if area else ()),
        values=[[*place, *area] for place in places],
    )


# Your labels, with the area that the person fills in the picture, in square pixels.
labeled = poses([(310, 90, 250, 300), (312, 91, 252, 280)], area=(42_000,))

# What two tools gave: the second found nobody in the second frame, so its values are missing (NaN).
nobody = (float("nan"),) * 4
tools = {
    "one": {"home": poses([(311, 92, 262, 310), (313, 90, 240, 285)])},
    "two": {"home": poses([(310, 91, 251, 301), nobody])},
}
print(sl.metrics.pose_similarity(labeled, tools["one"]["home"], measure="oks").metric.value)

# Both, over all your recordings: how alike the poses are, and how many people got none.
recordings = sl.Dataset.from_records([{"id": "home", "inputs": {"video": video}}])
for measure in ("oks", "without_pose"):
    metric = sl.metrics.PoseSimilarity(measure=measure)
    print(sl.evaluation.compare(tools, recordings, metric=metric, references={"home": labeled}))
```

## Limits and accuracy

- Read `oks` beside `without_pose`: a person without a pose counts as 0 in the first, so a tool that leaves out the hard people and one that gets them wrong can have the same `oks`.
- A pose alike by less than 0.1 is taken as somebody else's (`min_oks_to_match`). On photographs that left out 1 to 2 of 100 right poses of four tools, and 11 and 22 of the two weakest, whose bad ones count as none. Of 100 people without a pose, 10 to 19 still got one of somebody beside them.
- Poses too many cost nothing here, so a tool that guesses many places can score high. Count the poses that nobody labeled beside this score.
- A labeled point that a tool never gives counts as 0 for everybody. A comparison names such points. To compare the others alone, name them in `spread`.
- COCO's constants were measured on its own pictures. How well they fit small children is not known.
- Only people in labeled frames that the tool looked at count, unless you set `skipped="missed"`. Label frames that the tools look at. A comparison prints how many each looked at, for which it scores each recording a second time.
- With `box_share` the area is a guess, and the result is not comparable with one from an outline.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-pose-similarity` (stack `metric`) | The only backend: the standard computation, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score the body points of a tool against labeled ones, person by person, by COCO's object keypoint similarity.

Both sides are rows with the columns `<point>_x` and `<point>_y` for each point, such as `left_wrist_x`: a row for
each person and frame, whose label is the tile. A point without a label, or that the tool leaves out, is missing
(NaN). A frame that was looked at and has nobody is a row without any point. A frame without a row was not looked
at. `skipped` says whether such a labeled frame is left out or its people are without a pose.

A point that is `d` from its label is alike by `exp(-d**2 / (8 * spread**2 * area))`, `area` being the person's. A
pose is alike by the mean over the points labeled in that person, where one that the tool leaves out is 0. The
tool's scores of points are not read.

In each frame every person gets one pose at most, so that all are the most alike together, and none that is alike by
less than `min_oks_to_match`, which is taken as somebody else's. COCO gives them out by the score of the pose, so
where people are close its pairs can differ. A pose too many is not counted. Somebody without a labeled point is not
scored. Nor is one with a value above 0 in a column `ignore`, who still takes a pose.

Each measure pools over recordings as sums over people. The result's record, under `senselab:validation`, counts
the labeled frames (`labeled_frames`), those the tool did not look at (`labeled_frames_not_looked_at`) with the
people to be scored in them (`people_in_them`), the tool's frames that have no label (`frames_without_a_label`),
the labeled rows with an area and no point (`people_without_a_labeled_point`), and, for each labeled point that no
pose of the tool has, the people to be scored with it (such as `people_with_absent_nose`).

`senselab.metrics.pose_similarity(...)` runs the task once. `senselab.metrics.PoseSimilarity(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.pose_similarity", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {"measure": "oks"}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `reference` | `Intervals` | The labeled points, a row for each person and labeled frame, with the tile as its label, and the person's area. A frame without anybody is a row with missing (NaN) values. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `hypothesis` | `Intervals` | The points to score, in columns of the same names. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `metrics.pose_similarity`. None is the packaged value where there is one.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `measure` | `"oks"` or `"recall"` or `"without_pose"` or `"frames"` | required | What to score: `oks`, the mean likeness of the people's poses, 0 for a person without one; `recall`, the share of the people whose pose is alike by `min_oks` or more; `without_pose`, the share of the people left without a pose; or `frames`, the share of the labeled frames that the tool looked at. |
| `spread` | object or null | `null` | The points to compare, and for each how far it may be off, as a share of the root of the person's area. None: COCO's 17 points and constants, of which those that `reference` has are compared. |
| `min_oks` | number (maximum 1, exclusiveMinimum 0) or null | `null` | The least likeness that `recall` counts. None: the packaged value. |
| `min_oks_to_match` | number (minimum 0, maximum 1) or null | `null` | The least likeness at which a pose can be a person's at all. A person with no such pose has none, though the tool gives poses of others. Lower counts more bad poses as the person's, and takes more poses of others for them. None: the packaged value. |
| `box_share` | number (maximum 1, exclusiveMinimum 0) or null | `null` | The share of a person's box in `reference` to take as their area. MMPose's `xtcocotools` takes 0.53 for poses without an outline. None: the column `area`. |
| `reference_box` | string or null | `null` | What the names of that box's columns start with, an empty text for `x`, `y`, `width`, and `height`. None: the only box the rows have. |
| `only` | string or null | `null` | A column of `reference`, such as `child`: only the people where it is above 0 count. The others still take the poses that are theirs. None: all of them. |
| `tolerance_s` | number (minimum 0) or null | `null` | The most seconds between the start of a labeled frame and that of the tool's for them to be one. None: the packaged value. |
| `skipped` | `"left_out"` or `"missed"` | `"left_out"` | What a labeled frame is that the tool did not look at, one where it has no row: `left_out` of the count, or what is labeled in it `missed`. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-pose-similarity` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.pose_similarity.json](metrics.pose_similarity.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `labeled_frames`, frames with a label; `labeled_frames_not_looked_at`, labeled frames that the tool did not look at; `frames_without_a_label`, frames of the tool that have no label, which are not scored; `people_in_them`, people to be scored in the frames that the tool did not look at; `people_without_a_labeled_point`, labeled rows with an area and no point, which are not scored; `people_with_absent_nose`, people labeled with `nose`, which the tool lacks; `people_with_absent_left_eye`, people labeled with `left_eye`, which the tool lacks; `people_with_absent_right_eye`, people labeled with `right_eye`, which the tool lacks; `people_with_absent_left_ear`, people labeled with `left_ear`, which the tool lacks; `people_with_absent_right_ear`, people labeled with `right_ear`, which the tool lacks; `people_with_absent_left_shoulder`, people labeled with `left_shoulder`, which the tool lacks; `people_with_absent_right_shoulder`, people labeled with `right_shoulder`, which the tool lacks; `people_with_absent_left_elbow`, people labeled with `left_elbow`, which the tool lacks; `people_with_absent_right_elbow`, people labeled with `right_elbow`, which the tool lacks; `people_with_absent_left_wrist`, people labeled with `left_wrist`, which the tool lacks; `people_with_absent_right_wrist`, people labeled with `right_wrist`, which the tool lacks; `people_with_absent_left_hip`, people labeled with `left_hip`, which the tool lacks; `people_with_absent_right_hip`, people labeled with `right_hip`, which the tool lacks; `people_with_absent_left_knee`, people labeled with `left_knee`, which the tool lacks; `people_with_absent_right_knee`, people labeled with `right_knee`, which the tool lacks; `people_with_absent_left_ankle`, people labeled with `left_ankle`, which the tool lacks; `people_with_absent_right_ankle`, people labeled with `right_ankle`, which the tool lacks.
