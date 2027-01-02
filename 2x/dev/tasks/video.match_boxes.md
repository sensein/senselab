# `video.match_boxes`

The rows given, with the track of the box that each belongs to (`track`), how much the two boxes overlap (`track_overlap`), and how much the next best ones do (`track_next_overlap`).

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Giving each measure of a face the number of the person, when the tool that measured and the tool that found the boxes to follow are not the same.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-match-boxes)

</div>

## What you get

### `rows` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; the three without a unit; the other columns as they were given.
- **Time resolution:** The rows given, in their order. A row that fits no box, or two alike, has no track (NaN).
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

tiles = sl.video.tiles("call.mp4").outputs["tiles"]

# One tool finds the faces that are followed, another one measures. Both look 10 times a second.
faces = sl.video.face_boxes("call.mp4", tiles, fps=10).outputs["faces"]
followed = sl.video.track(faces).outputs["boxes"]
measured = sl.video.face_landmarks("call.mp4", tiles, fps=10).outputs["faces"]

# Each measured face gets the track of its person.
rows = sl.video.match_boxes(measured, followed).outputs["rows"]

# The mean of each measure for each track. The last row is of the faces without one.
summary = sl.signal.summarize(rows, stats=["mean"], over_column="track").outputs["summary"]
```

## Limits and accuracy

- Only places are compared. A face on the wrong track stays there: check the tracks first, and read the limits of `video.track`.
- Two people whose boxes overlap, such as a child on a lap, are often both left without a track, so follow faces where you can. On made clips of moving people, at 10 frames a second, 99 of 100 faces or more got their person's track, but of whole bodies 87 of 100 in a room and 67 in a crowd.
- If the person's own box was missed, the row can take a neighbor's track: up to 1 of 1,000 such faces and 19 of 1,000 such bodies did on those clips. Recorded video was not tried.
- To find faces in boxes of whole bodies, set `overlap="smaller"`: the default finds nothing there. Do not set it for two boxes of faces, where a small face can get the track of a larger one around it.
- Read both at 10 frames a second or more. A row takes the track of the nearest frame, up to 0.1 s away, and in that time somebody who moves can be where another person was.
- The result's record counts the rows without a track, by reason. Look at it: a measure of a person is over the rows that have the track alone.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: the places of the boxes, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Give each row of measures the track of the box it belongs to, by their places at the same time.

`rows` are measures with a box, such as those of `video.facial_affect`, `video.face_landmarks`, `video.gaze`, or
`video.face_embeddings`, and `boxes` the output of that name of `video.track`. The output has the same rows in the
same order with three columns more, so embeddings paired with them still match. `signal.summarize` with
`over_column="track"` then gives the measures of each person.

A row is compared with the boxes of the nearest frame of its tile, no further off than `tolerance_s`, and never
with those of another tile. `track_overlap` is how much it overlaps the box that it overlaps most, as `overlap`
says. `track_next_overlap` is the largest overlap of any other match of this row or of that box. `track` is the
box's number where `track_overlap` is at least `min_overlap` and larger than `track_next_overlap` by `margin`; each
box then goes to one row of a frame at most.

Where nothing fits or two fit alike, such as the face of a child on a lap in the boxes of two bodies, `track` is
missing (NaN), and nothing is chosen. A row without a box, or without a frame of `boxes` near, has none of the
three. The result's record, under `senselab:validation`, counts the rows with a box and no track by reason:
`rows_without_a_frame_near`, `rows_that_fit_no_box`, `rows_that_fit_two_alike`, and
`rows_of_a_box_without_a_track`.

`senselab.video.match_boxes(...)` runs the task once. `senselab.video.MatchBoxes(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.match_boxes", "inputs": {"rows": "<object>", "boxes": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `rows` | `Intervals` | The measures, a row for each face or person in a frame, with its box, such as `gaze` of `video.gaze` or `affect` of `video.facial_affect`. Give the Intervals object as its format schema gives it; a string is not read as a path. |
| `boxes` | `Intervals` | The followed boxes, `boxes` of `video.track`, of the same video and the same tiles. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `video.match_boxes`; `tolerance_s`, `min_overlap`, and `margin` have the packaged value when None.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `rows_box` | string or null | `null` | What the names of the box's columns in `rows` start with: `face_` for `face_x`, `face_y`, `face_width`, and `face_height`, an empty text for `x`, `y`, `width`, and `height`. None: the only box the rows have. |
| `boxes_box` | string or null | `null` | The same for the box in `boxes`. None: the only box they have. |
| `overlap` | `"union"` or `"smaller"` | `"union"` | What two boxes share is measured against the area that both cover together (`union`), for two boxes of faces or two of whole people, or against the `smaller` one, for a face in the box of a whole person. By the `smaller`, a face within a larger one, whose own box was missed, gets the track of the larger. |
| `tolerance_s` | number (minimum 0) or null | `null` | The most seconds between the frame of a row and the nearest frame of `boxes`, from start to start. Longer gives more rows a track where the two were read at different rates, and more often the wrong one of people who move. None: the packaged value. |
| `min_overlap` | number (maximum 1, exclusiveMinimum 0) or null | `null` | The least overlap of a row's box with the one whose track it gets. None: the packaged value for `overlap`. |
| `margin` | number (minimum 0, maximum 1) or null | `null` | How much larger that overlap must be than the next best one of the same row, and of the same box. A row where it is less has no track. 0 takes the best, and none only where two are equal. None: the packaged value. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["rows", "boxes"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[video.match_boxes.json](video.match_boxes.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `rows_without_a_frame_near`, rows without a track, since `boxes` has no frame near enough in time; `rows_that_fit_no_box`, rows without a track, since they overlap no box enough; `rows_that_fit_two_alike`, rows without a track, since they fit two boxes alike; `rows_of_a_box_without_a_track`, rows without a track, since their box has none.
