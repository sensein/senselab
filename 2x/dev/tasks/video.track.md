# `video.track`

The rows given, with the number of each box's track in the column `track`.

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Following each person in view, or each object, from frame to frame, to measure one of them alone.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Compared with other tools:** [Following people through a video from their boxes](../comparisons.html#following-people)
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-track)

</div>

## What you get

### `boxes` (Intervals)

The rows given, with the number of each box's track in the column `track`.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; `track` without a unit; the other columns as they were given.
- **Time resolution:** The rows given, in their order. A row without a box has no track (NaN). The numbers start again in each recording.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `tracks` (Intervals)

Each track: the number of its boxes, the longest time without one, and whether it ended because two people could be exchanged (`ended_unclear`).

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; `longest_gap` in s; the rest without a unit.
- **Time resolution:** One row per track, from its first box to the end of its last.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import numpy

import senselab as sl

# Faces 10 times a second: at the packaged 2 a person who walks is lost, or taken for another.
tiles = sl.video.tiles("call.mp4").outputs["tiles"]
faces = sl.video.face_boxes("call.mp4", tiles, fps=10).outputs["faces"]
result = sl.video.track(faces)
boxes, tracks = result.outputs["boxes"], result.outputs["tracks"]

# The track with the most boxes. Look at the video to see who it is: a person can have several.
count = tracks.values[:, tracks.value_names.index("boxes")]
if not len(count):
    raise ValueError("no face was found")
longest = tracks.values[numpy.argmax(count), tracks.value_names.index("track")]
mine = sl.signal.select_rows(boxes, column="track", op="==", value=float(longest), unit="1").outputs["rows"]
seconds = (mine.end_ns - mine.start_ns).sum() / 1e9
```

## Limits and accuracy

- A person normally has several tracks: one ends when the person is not found for `lost_s`, and when two people could be exchanged. Join them by other means, such as `video.face_embeddings`.
- `margin` trades swaps against breaks. A lower value gives longer tracks, and in a crowd more of them go over to someone else, which nothing shows. A higher one ends more tracks where people come close.
- Children and adults who play, 95,747 labeled heads, about 10 a second: a track went over to someone else 0 times and people got 45 new tracks with a `margin` of 0.5, 0 and 35 with 0.1 and with 0, and 1 and 70 with SORT, a known tracker.
- Pedestrians, 23,653 boxes of a detector, counted the same way: 225 and 1,797 with 0.5, 323 and 927 with 0.1, 354 and 867 with 0, 463 and 618 with SORT. Dancers who overlap, 112,654 labeled bodies: 64 and 14,178, 223 and 2,330, 376 and 1,705, and 706 and 496. SORT left 1 to 4 % of the boxes without a track.
- It is made for a few people, as in videos of a home, a playroom, or a talk. In crowds SORT did better.
- 0.1 was chosen on the videos above. On 98 others with many people (PersonPath22, 292,588 boxes, 5 frames a second), read once after, a track went over 4,395 times and people got 16,307 new tracks; with 0.5 it was 1,720 and 41,900, and with SORT, which left 6 % of the boxes without a track, 3,525 and 7,492.
- A camera that turns fast ends many tracks. With a turn of 40 degrees a second, in 40 made clips of people in a row, at 10 boxes a second, people got 5,729 new tracks in 19,280 boxes, and a track went over to someone else 93 times. At 6 boxes a second and 60 degrees it was 431 times in 11,057 boxes.
- When the camera turns fast while people enter or leave, or with one or two people in view, tracks go over to someone else often, and the boxes do not show it. Look at the video before you use a track there.
- Set the finder's `fps` to 10 or more: at its packaged 2 frames a second a track went over about four times as often as at 6, and half of the tracks were a single box. The log and the result's record say how many tiles had fewer than 6 boxes a second.
- A cut, or another camera in the same tile, is not noticed, and can join two people in one track.
- Where the finder gives two boxes for one face, the track goes on with the better one, or ends where they fit about alike.
- Many people in one tile take long: an hour at 10 frames a second about 20 seconds with 5 people, and about 20 minutes with 30.

Measured beside other tools on the same public data: [Following people through a video from their boxes](../comparisons.html#following-people).

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: the places of the boxes, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Give each box a number, the same for the boxes of one person as long as that is clear, by their places alone.

`boxes` are the rows of any tool that finds faces, people, or objects: a row per box and frame, labeled by its tile,
with the four columns of its box. The output `boxes` has the same rows in the same order with one column more,
`track`: whole numbers from 1 on, no two tiles having one in common. They start again in each recording, so track 1
of one is nobody of another. A row without a box, or with a score under
`min_score`, has none (NaN). Embeddings paired with the rows still match them. Nothing is picked, joined, or left
out: `signal.select_rows` with `column="track"` keeps the rows of one person.

A track is a person who is followed for as long as the places leave no doubt. Where two people could be exchanged,
as when they meet, both tracks end and new ones begin, since pieces can be joined later and nothing shows a swap. So
one person normally has several tracks. `tracks` has a row for each, from its first box to the end of its last, with
the number of its `boxes`, the `longest_gap` without one in seconds, and `ended_unclear`, 1 where it ended because
of such a doubt and 0 where nobody was found for `lost_s` or the rows end. Which tracks are one person can be asked
of their faces, by `video.face_embeddings` and `signal.group_embeddings`.

`margin` says how cautious this is. A lower one gives longer tracks, and in a crowd more of them go over to someone
else, which nothing shows; a higher one ends more tracks. With 0.1, the packaged value, in 401 real videos of
children and adults who play, with at 10 frames a second every head labeled, 867 people got 35 new tracks, and no
track went over. Where people overlap it does worse: in 25 videos of dancers, with every body labeled, at 10 a
second a track went over 223 times in 112,654 boxes, and 273 people got 2,330 new tracks.

A camera that turns moves everyone at once, so that each stands where the neighbor was. Where three or more
tracks agree on one shift, it is followed; where the boxes fit as well without it, the tracks end. In 40 made
clips of three to five people in a row, at 10 boxes a second and a turn of 40 degrees a second, a track still
went over 93 times in 19,280 boxes, and people got 5,729 new tracks. Two cases stay wrong, as the boxes do not
show them: a fast turn while people enter or leave, where most tracks are of no use, and a fast turn with one or
two people in view. Where the camera turns fast, look at the video before you use a track.

Each tile is a camera of its own, and is followed alone. A cut, or another camera in the same tile, is not
noticed and can join two people in one track. Of two boxes on one face the track goes on with the better one, or
ends where they fit about alike. Someone who comes back after `lost_s` has a new track, and someone who sits
down in another's place within it can get the other's.

The finder's rate matters, and the packaged one of the face tools, 2 frames a second, is too low: in 1,000 boxes
a track went over about 2 times at 6 boxes a second, 6 at 4, and 10 at 2. Set the finder's `fps` to 10 or more.
The result's record counts the tiles with fewer than 6 boxes a second (`tiles_with_few_boxes_a_second`, under
`senselab:validation`), and the log says how many there were; they are followed all the same. At 2 a second half
of the tracks of the made clips were a single box. With frames further apart than `lost_s` each box is a track
of its own.

The time grows fast with the people in one tile: an hour at 10 frames a second takes about 20 seconds with 5 people,
and about 20 minutes with 30.

`senselab.video.track(...)` runs the task once. `senselab.video.Track(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.track", "inputs": {"boxes": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `boxes` | `Intervals` | The boxes to follow, from any tool that finds faces, people, or objects: a row for each box in each frame, labeled by its tile, with columns for its `x`, `y`, `width`, and `height`, such as `faces` of `video.face_boxes`. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `video.track`; `lost_s` and `margin` have the packaged value when None.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `box` | string or null | `null` | What the names of the box's columns start with: `face_` for `face_x`, `face_y`, `face_width`, and `face_height`, an empty text for `x`, `y`, `width`, and `height`. None: the only box the rows have. |
| `min_score` | number or null | `null` | The lowest score of a box that is followed, in the column `score` of the same start as the box's; a box under it has no track. None: every box the finder gave. |
| `lost_s` | number (exclusiveMinimum 0) or null | `null` | The most seconds from one box of a person to the next. After a longer time, whoever is there gets a new track. Longer bridges more gaps, and joins more often someone who took another's place. None: the packaged value. |
| `margin` | number (minimum 0) or null | `null` | How much worse than the best match the next best must be for a track to go on, in sizes of a box. Both tracks end where it is less. A lower value gives longer tracks, and in a crowd more of them go over to someone else in silence; a higher one ends more tracks. 0 always takes the best match. None: the packaged value. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 4 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[video.track.json](video.track.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 4.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `tiles_with_few_boxes_a_second`, tiles with too few boxes a second to follow people well.
