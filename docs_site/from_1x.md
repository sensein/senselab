# Coming from senselab 1.x

senselab 2.x is a new package: every task is declared with typed inputs and outputs, models are pinned to a
commit, and results are cached by content. Not every 1.x audio capability exists in 2.x yet. The tables below
list each one with its 2.x counterpart and a status: **same** (the same model and behavior), **renamed or
merged** (another name, or a combination of tasks), **partial** (some backends or options are missing),
**planned** (no counterpart yet; work is scheduled), **not planned yet** and **dropped**. A 2.x name without a link,
such as audio.separate, is a planned task that does not exist yet.

<!-- generated: from_1x -->

In 1.x a task was a function over `Audio` objects, such as `transcribe_audios(audios, model)`. In 2.x every task is
called the same way, on a file or an object, with params by keyword:

```python
import senselab as sl

transcript = sl.audio.speech_to_text("interview.wav").outputs["transcript"]
```

## Faces in a video

In 1.x `extract_facial_affect` kept one face of each tile and frame, the largest, and `extract_face_geometry` one that
the model followed. In 2.x `video.facial_affect`, `video.face_landmarks`, and `video.face_embeddings` return every face,
each as a row with its box in pixels of the video. To keep the largest as 1.x did, choose it by the longer side of its
box:

```python
import numpy

import senselab as sl

tiles = sl.video.tiles("call.mp4").outputs["tiles"]
faces = sl.video.facial_affect("call.mp4", tiles).outputs["affect"]

side = faces.values[:, [faces.value_names.index(n) for n in ("face_width", "face_height")]].max(axis=1)
largest = {(faces.label[k], faces.start_ns[k]): k for k in numpy.argsort(side)}  # the last one stays: the largest
values = faces.values[sorted(largest.values())]  # a row per tile and frame, in their order
```

The largest face can be another person from one frame to the next. With `backend_params={"mediapipe": {"settings": {"num_faces": 1}}}`
the model of `video.face_landmarks` follows one face, as in 1.x.

The head angles of `video.face_landmarks` are not those of 1.x: they are fitted against the line from the face to the
camera, so 0 is a face turned to the camera wherever it is in the picture. The `toward_camera` score of
`extract_face_geometry` is gone, as it held a limit of its own. `video.gaze` gives `gaze_off_camera`, in degrees: state
your limit, such as `gaze_off_camera < 10`. That is False, too, for a face with no gaze (NaN): none found, or a head
turned further than `max_head_turn_deg`.

`count_faces` of the scene description is the column `n_faces` of `video.face_boxes`, which also says where the faces
are. It uses another detector, so the counts differ. The default of 2.x is Metrika's detector, which needs no permission.

The default before it, MediaPipe's, is still there. In a portrait, 1.x took parts of a coat for faces, and MediaPipe did
not. In a call with seven faces, 1.x counted 1 to 6 and MediaPipe 2 to 5: both miss small and tilted faces. YuNet counted
5 to 7; it has to be allowed once, as its training data has non-commercial terms. Metrika's counts on these two files are
not recorded.

## Poses in a video

`estimate_pose` read one picture and found the people itself, by MediaPipe or YOLO. `video.body_pose` reads a video and
measures the person in each box you give it, a row per person and frame, so you say who is measured. The places are in
pixels, not in shares of the picture. The default model gives 17 points; for the 33 of MediaPipe, name its model, as
the task's page shows. YOLO is not in 2.x.
