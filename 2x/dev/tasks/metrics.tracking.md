# `metrics.tracking`

How well each track keeps to one person, and each person to one track.

**Helps answer:** [How well does a model do on my data?](../questions/evaluating-models/index.html), [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Comparing trackers, or the settings of one, on videos in which you have labeled who is who.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-metrics-tracking)

</div>

## What you get

### `metric` (Metric)

- **Units:** A fraction; for `swaps` and `breaks`, how many for each labeled box.
- **Time resolution:** One number per comparison.

## Example

```python
import numpy
from senselab_core.kernel.results import Intervals

import senselab as sl

# Your labels: the second of the frame, the left, top, width, and height of the face, and whose it is.
labeled = numpy.array(
    [[0.0, 100, 80, 60, 70, 1], [0.0, 400, 90, 50, 60, 2], [0.5, 104, 80, 60, 70, 1], [0.5, 398, 90, 50, 60, 2]]
)
start = (labeled[:, 0] * 1e9).round().astype("int64")
names, units = ("x", "y", "width", "height"), ("px",) * 4


def rows(columns, values):
    """A row for each face, with the box and the columns given."""
    return Intervals(
        start_ns=start,
        end_ns=start + 500_000_000,
        label=["camera"] * len(start),
        clock_id="home",
        time_step_ns=1,
        value_names=(*names, *columns),
        value_units=(*units, *("1" for _ in columns)),
        values=values,
    )


people = rows(("person",), labeled[:, 1:])

# The trackers get the labeled boxes without the persons, so the finder of the faces does not count.
faces = rows((), labeled[:, 1:5])
recordings = sl.Dataset.from_records([{"id": "home", "inputs": {"boxes": faces}}])
tools = {"margin 0.1": sl.video.Track(margin=0.1), "margin 0.5": sl.video.Track(margin=0.5)}
settings = sl.evaluation.CompareSettings(port="boxes")
for measure in ("idf1", "swaps", "breaks", "without_track"):
    metric = sl.metrics.Tracking(measure=measure, min_overlap=0.99)  # near 1: the boxes are the labels
    print(
        sl.evaluation.compare(tools, recordings, metric=metric, references={"home": people}, settings=settings)
    )
```

## Limits and accuracy

- A swap mixes the data of two people, and a break only splits that of one. `idf1` does not say which of the two went wrong: read `swaps` and `breaks` beside it.
- A break is counted once for each new track. Somebody who goes back and forth between two tracks shows only in `idf1`.
- Boxes that the finder missed count as boxes without a track, and lower `idf1`. To compare trackers alone, give all of them the same boxes.
- The fewer frames a second, the harder it is to follow somebody: compare trackers at one rate.
- Only labeled frames that the tracker looked at count, unless you set `skipped="missed"`. Label frames that the trackers look at. A comparison prints how many each looked at, for which it scores each recording a second time.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy-tracking` (stack `metric`) | The only backend: the standard computation, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score the tracks of a tool against labeled people: whether each keeps to one person, and a person to one track.

Both sides are rows with the four columns of a box, a row for each box and frame, whose label is the tile. A
labeled box has the number of its person in the column `person`. A box to score has that of its track in the
column `track`, as `video.track` gives it, and a missing (NaN) one where the tracker gave none. The numbers of two
tiles have nothing to do with each other. Frames are paired, and `skipped` is read, as in `metrics.box_detection`.

In each frame each labeled box gets one box with a track at most, at `min_overlap` or more, so that they overlap
the most in all. From these pairs, in the order of time: a swap is a track on another person than the last it was
on. A break is a person on another track than their last, which was on nobody before. Two people who exchange their
tracks are two swaps and no break. The switches of MOTChallenge are neither: they count each time a person's
track is another than their last, new or not, and leave out a track that goes over to somebody who had none.

`idf1` is that of MOTChallenge: each person has one track at most over the whole recording, so that the most boxes
are right, which are those that overlap by `min_overlap` or more. It is twice those over the labeled boxes and the
boxes with a track. When the tracker was given the labeled boxes themselves, set `min_overlap` near 1, or a track on
somebody close by counts as right.

A labeled box with a value above 0 in a column `ignore` is not counted, nor are boxes with a track that are of
nobody else and have at least `min_overlap` of their own area in it.

Each measure pools over recordings as counts. The result's record, under `senselab:validation`, counts the labeled
frames (`labeled_frames`), those the tracker did not see (`labeled_frames_not_looked_at`) with the labeled boxes in
them (`boxes_in_them`), its frames that have no label (`frames_without_a_label`), and its boxes that count nowhere
(`boxes_ignored`).

`senselab.metrics.tracking(...)` runs the task once. `senselab.metrics.Tracking(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "metrics.tracking", "inputs": {"reference": "<object>", "hypothesis": "<object>"}, "params": {"measure": "idf1"}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `reference` | `Intervals` | The labeled boxes, with the number of each one's person in the column `person`. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `hypothesis` | `Intervals` | The boxes with their tracks, such as `boxes` of `video.track`. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `metrics.tracking`; `min_overlap` and `tolerance_s` have the packaged value when None.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `measure` | `"idf1"` or `"swaps"` or `"breaks"` or `"without_track"` or `"frames"` | required | What to score: `idf1`, the share of the boxes that are right when each person has the one track that suits all best; `swaps`, how often a track goes over to another person, over the labeled boxes; `breaks`, how often a person gets a track that nobody had before, over the same; `without_track`, the share of the labeled boxes that got no track; or `frames`, the share of the labeled frames that the tracker saw. |
| `reference_box` | string or null | `null` | What the names of the box's columns in `reference` start with: `face_` for `face_x`, `face_y`, `face_width`, and `face_height`, an empty text for `x`, `y`, `width`, and `height`. None: the only box the rows have. |
| `hypothesis_box` | string or null | `null` | The same for the box in `hypothesis`. None: the only box they have. |
| `overlap` | `"union"` or `"smaller"` | `"union"` | How much two boxes overlap: the area they share over the area they cover together (`union`), or over that of the `smaller` one, for tools that box more or less of a person than the labels do. |
| `min_overlap` | number (maximum 1, exclusiveMinimum 0) or null | `null` | The least overlap of a box with a labeled one for the two to be one. None: the packaged value. |
| `tolerance_s` | number (minimum 0) or null | `null` | The most seconds between the start of a labeled frame and that of the tool's for them to be one. None: the packaged value. |
| `skipped` | `"left_out"` or `"missed"` | `"left_out"` | What a labeled frame is that the tool did not look at, one where it has no row: `left_out` of the count, or what is labeled in it `missed`. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy-tracking` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[metrics.tracking.json](metrics.tracking.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `labeled_frames`, frames with a label; `labeled_frames_not_looked_at`, labeled frames that the tool did not look at; `frames_without_a_label`, frames of the tool that have no label, which are not scored; `boxes_in_them`, labeled boxes in the frames that the tool did not look at; `boxes_ignored`, boxes of the tool that count neither as right nor as false.
