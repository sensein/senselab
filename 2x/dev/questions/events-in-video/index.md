# What is in the video, and when do events happen?

A video embedding per clip, its soundtrack on the video's clock, sound events in that soundtrack, fixed windows and cuts on the video's timeline, still frames at scene cuts, each participant's tile in a recorded call with head pose, gaze and face movement, a description of the visible environment in a frame, and a standardized copy that every tool can seek in.

## Tasks

| Task | What it gives |
|---|---|
| [`signal.merge_windows`](../../tasks/signal.merge_windows.html) | Intervals or events found in overlapping windows, joined into one result on the whole recording's timeline. |
| [`multimodal.demux`](../../tasks/multimodal.demux.html) | The soundtrack of a video. |
| [`video.standardize`](../../tasks/video.standardize.html) | A copy of the video in one standard format (H.264 and AAC in MP4) that every tool can seek in, with its original timing. |
| [`video.embeddings`](../../tasks/video.embeddings.html) | A vector that places one video clip in the model's space: clips with similar content and motion are close. |
| [`video.localize_events`](../../tasks/video.localize_events.html) | Experimental, not for event times: the events of a label set you give that a video-language model finds in a clip's frames and sound, one interval per answer. |
| [`video.sample_frames`](../../tasks/video.sample_frames.html) | The still frames chosen: one at each scene cut and one per interval between them, with the color-histogram distance to the frame compared before it. |
| [`video.describe_scene`](../../tasks/video.describe_scene.html) | The visible environment of one frame of a recorded call: number of tiles, cameras on and people visible, layout, and whether other people or distractions are seen. |
| [`video.gaze`](../../tasks/video.gaze.html) | An estimate of where each face looks against the line from the face to the camera, and the angle between the gaze and the camera (`gaze_off_camera`). |
| [`video.track`](../../tasks/video.track.html) | The rows given, with the number of each box's track in the column `track`. |
| [`video.kinematics`](../../tasks/video.kinematics.html) | For each row of `poses`: `track` first when `poses` has that column, the angle in degrees at the middle point of each joint, and the speed of each named point in pixels a second, raw and divided by the reference length at that row. |
| [`video.match_boxes`](../../tasks/video.match_boxes.html) | The rows given, with the track of the box that each belongs to (`track`), how much the two boxes overlap (`track_overlap`), and how much the next best ones do (`track_next_overlap`). |
| [`video.track_people`](../../tasks/video.track_people.html) | Each person found in each tile: a number that stays the same (`track`), a box around what is seen of the person, and how sure the model is, with the number of people found (`n_people`). |
| [`video.face_embeddings`](../../tasks/video.face_embeddings.html) | Each face found in each tile: its box, the detector's score, and the places of the eyes, the nose and the corners of the mouth, with the number of faces found (`n_faces`). |
| [`video.face_boxes`](../../tasks/video.face_boxes.html) | Each face found in each tile: its box and the detector's score, with the number of faces found (`n_faces`). |
| [`video.body_pose`](../../tasks/video.body_pose.html) | The rows given, with the place of each named point of the body and the model's score for it. |

Also useful here: [`audio.classify`](../../tasks/audio.classify.html), [`signal.crop`](../../tasks/signal.crop.html), [`signal.windows`](../../tasks/signal.windows.html), [`signal.changes`](../../tasks/signal.changes.html), [`signal.synchronize`](../../tasks/signal.synchronize.html), [`metrics.event_detection`](../../tasks/metrics.event_detection.html), [`metrics.box_detection`](../../tasks/metrics.box_detection.html), [`metrics.pose_similarity`](../../tasks/metrics.pose_similarity.html), [`metrics.tracking`](../../tasks/metrics.tracking.html), [`video.frame_metrics`](../../tasks/video.frame_metrics.html), [`video.tiles`](../../tasks/video.tiles.html), [`video.face_landmarks`](../../tasks/video.face_landmarks.html), [`video.active_speaker`](../../tasks/video.active_speaker.html).

## Ready-made pipelines

- [`localize_events` pipeline](../../pipelines.html#localize_events): Experimental, not for event times: list the events of a label set written for the study that a model finds in a whole video.
- [`sweep_events` pipeline](../../pipelines.html#sweep_events): Experimental, not for event times: look for the events you can see with a larger model than `localize_events` uses. What `glimmer` adds over guessing is fewer made-up answers, hardly more starts.

## Compared on the same public data

- [Following people through a video from their boxes](../../comparisons.html#following-people)

## Example

Example (`docs_site/examples/events-in-video.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""Events in a video: when the sound events in its soundtrack happen, on the video's timeline."""
# runs-on: cpu

from huggingface_hub import hf_hub_download

import senselab as sl

video = hf_hub_download(
    "sensein/senselab-examples",
    "video/events_synthetic.mkv",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
reference = hf_hub_download(
    "sensein/senselab-examples",
    "text/events_synthetic.json",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
audio = sl.multimodal.demux(video).outputs["audio"]
scores = sl.audio.classify(audio, win_length_s=1.0, hop_length_s=1.0).outputs["scores"]
top = sl.labels.membership(scores, top_k=1).outputs["labels"]
previous = None
for label, start in zip(top.label, top.start_ns, strict=True):
    if label != previous:  # print each change of the top label
        print(f"{start / 1e9:5.1f} s  {label}")
    previous = label
print(open(reference, encoding="utf-8").read())  # the reference event times
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/53281290186) on `2027-01-02T09:56:35+00:00`: senselab `fef9474bce5c` (built from `fef9474bce5c`), dataset revision `427e01a65937`; calls: `multimodal.demux` v`2` on `pyav` v`4` (`cpu`); `audio.classify` v`1` on `transformers` v`1` (`cpu`, model `MIT/ast-finetuned-audioset-10-10-0.4593@f826b80d28226b62986cc218e5cec390b1096902`, the default); `labels.membership` v`1` on `numpy` v`1` (`cpu`).

```text
  0.0 s  Silence
 11.0 s  Beep, bleep
 14.0 s  Silence
 22.0 s  Beep, bleep
 26.0 s  Silence
 34.0 s  Beep, bleep
 37.0 s  Silence
 46.0 s  Beep, bleep
 51.0 s  Silence
 53.0 s  Beep, bleep
 57.0 s  Silence
{
  "events": [
    {
      "label": "red square with 1 kHz tone",
      "start_s": 11.2,
      "end_s": 13.68
    },
    {
      "label": "red square with 1 kHz tone",
      "start_s": 22.32,
      "end_s": 25.4
    },
    {
      "label": "red square with 1 kHz tone",
      "start_s": 34.56,
      "end_s": 36.6
    },
    {
      "label": "red square with 1 kHz tone",
      "start_s": 46.52,
      "end_s": 50.28
    },
    {
      "label": "red square with 1 kHz tone",
      "start_s": 53.56,
      "end_s": 56.24
    }
  ]
}
```