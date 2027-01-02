# Comparisons

How several tools for a task did on the same public data, with the data, the models, and their licenses.

A comparison is of the data it was made on. Another recording situation, language, or group of people can turn the order
around, so read what a comparison does not show, and compare the tools on recordings of your own with
[`senselab.evaluation.compare`](api/senselab/reference/evaluation.html).

"No result" counts the recordings that a tool gave no usable output for. A tool that fails on the hard recordings looks
better than it is.

## [`video.track`](tasks/video.track.html)

<a id="following-people"></a>

### Following people through a video from their boxes

Which tracker keeps one number for one person, and which exchanges people or starts again?

**ChildPlay Gaze, every clip, 10 frames a second**, 401 recordings

| Tool | tracks that went over to another person (lower is better) | times a person got a new track (lower is better) | boxes without a track (lower is better) | IDF1, in % (higher is better) | Recordings scored | No result |
|---|---|---|---|---|---|---|
| video.track, margin 0.1 | 0 | 35 | 0 | 99.2 | 401 of 401 | - |
| video.track, margin 0.5 | 0 | 45 | 0 | 98.9 | 401 of 401 | - |
| SORT | 1 | 70 | 953 | 97.7 | 401 of 401 | - |
| OCSORT | 1 | 37 | 916 | 98.4 | 401 of 401 | - |
| ByteTrack | 0 | 37 | 904 | 98.5 | 401 of 401 | - |
| CBIoU | 0 | 32 | 48 | 99.1 | 401 of 401 | - |

No interval: none was computed.

**DanceTrack, validation videos, 10 frames a second**, 25 recordings

| Tool | tracks that went over to another person (lower is better) | times a person got a new track (lower is better) | boxes without a track (lower is better) | IDF1, in % (higher is better) | Recordings scored | No result |
|---|---|---|---|---|---|---|
| video.track, margin 0.1 | 223 | 2,330 | 0 | 50.4 | 25 of 25 | - |
| video.track, margin 0.5 | 64 | 14,178 | 0 | 31.7 | 25 of 25 | - |
| SORT | 706 | 496 | 788 | 65.1 | 25 of 25 | - |
| OCSORT | 1,137 | 327 | 616 | 63.1 | 25 of 25 | - |
| ByteTrack | 759 | 265 | 542 | 69.7 | 25 of 25 | - |
| CBIoU | 872 | 205 | 257 | 66.2 | 25 of 25 | - |

No interval: none was computed.

**PersonPath22, test videos, 5 frames a second**, 98 recordings

| Tool | tracks that went over to another person (lower is better) | times a person got a new track (lower is better) | boxes without a track (lower is better) | IDF1, in % (higher is better) | Recordings scored | No result |
|---|---|---|---|---|---|---|
| video.track, margin 0.1 | 4,395 | 16,307 | 0 | 63.8 | 98 of 98 | - |
| video.track, margin 0.5 | 1,720 | 41,900 | 0 | 51.4 | 98 of 98 | - |
| SORT | 3,525 | 7,492 | 16,911 | 71 | 98 of 98 | - |
| OCSORT | 4,993 | 6,158 | 15,187 | 71.9 | 98 of 98 | - |
| ByteTrack | 4,394 | 4,972 | 10,980 | 76 | 98 of 98 | - |
| CBIoU | 5,582 | 4,643 | 8,304 | 75.8 | 98 of 98 | - |

No interval: none was computed.

**Scored by a script of our own, not by `senselab.evaluation.compare`.**

**What this does not show:**

- The margin of 0.1 was chosen on ChildPlay Gaze, DanceTrack, and MOT17, so only PersonPath22 is new to it.
- MOT17, with the boxes of a detector, and a margin of 0 were also tried, and are not in the tables.
- The boxes are the labels of people. A detector misses some and adds others.
- The settings of the known trackers were not tuned to these videos.
- People are counted in each video, so somebody in two videos counts twice.
- Trackers that also see the pictures are not here, nor are cameras that turn fast.

<details markdown="1">
<summary>Data</summary>

| Data | Version | License | Recordings | People | Language | Age | Conditions |
|---|---|---|---|---|---|---|---|
| [ChildPlay Gaze, every clip, 10 frames a second](https://zenodo.org/records/8252535) | Zenodo record 8252535 | CC-BY-NC-4.0 | 401 | 867 | no sound used | children and adults | short clips of children at play, such as in kindergartens and therapy centers; labeled heads |
| [DanceTrack, validation videos, 10 frames a second](https://huggingface.co/datasets/noahcao/dancetrack) | a0ba42ac690c | CC-BY-4.0; this license is of the labels, and the authors give the dataset for non-commercial research only | 25 | 273 | no sound used | not known | groups who dance, look alike, and overlap; labeled bodies |
| [PersonPath22, test videos, 5 frames a second](https://huggingface.co/datasets/trackbench/personpath22) | 4a499f9d7153 | CC-BY-NC-4.0 | 98 | 4,750 | no sound used | not known | long videos with many people who walk; labeled bodies |

</details>

<details markdown="1">
<summary>Tools and models</summary>

| Tool | Version | Model | License of the code | License of the model | Trained on this data | Settings |
|---|---|---|---|---|---|---|
| video.track, margin 0.1 | [`video.track`](tasks/video.track.html) 4, `numpy` 4 | - | commercial use allowed, copyleft: weak | no model | no: it has no learned weights, but this margin was chosen on ChildPlay Gaze, DanceTrack, and MOT17 | `margin=0.1` |
| video.track, margin 0.5 | [`video.track`](tasks/video.track.html) 4, `numpy` 4 | - | commercial use allowed, copyleft: weak | no model | no: it has no learned weights | `margin=0.5` |
| SORT | [trackers 2.7.1](https://pypi.org/project/trackers/2.7.1/) | - | Apache-2.0 | no model | no: it has no learned weights | starts a track at the first box it can, waits 1 s for a person, all else by default |
| OCSORT | [trackers 2.7.1](https://pypi.org/project/trackers/2.7.1/) | - | Apache-2.0 | no model | no: it has no learned weights | starts a track at the first box it can, waits 1 s for a person, all else by default |
| ByteTrack | [trackers 2.7.1](https://pypi.org/project/trackers/2.7.1/) | - | Apache-2.0 | no model | no: it has no learned weights | starts a track at the first box it can, waits 1 s for a person, all else by default |
| CBIoU | [trackers 2.7.1](https://pypi.org/project/trackers/2.7.1/) | - | Apache-2.0 | no model | no: it has no learned weights | starts a track at the first box it can, waits 1 s for a person, all else by default |

</details>

<details markdown="1">
<summary>Time, memory, and how to make it again</summary>

2026-12-29, senselab 2.0.0.dev21+28.g58c0c8039, on a CPU, 32 videos at a time.

| Data | Tool | Computing time | GPU memory, at most |
|---|---|---|---|
| ChildPlay Gaze, every clip, 10 frames a second | video.track, margin 0.1 | 13.0 s for 401 recordings | not measured |
| ChildPlay Gaze, every clip, 10 frames a second | video.track, margin 0.5 | 13.0 s for 401 recordings | not measured |
| ChildPlay Gaze, every clip, 10 frames a second | SORT | 19.0 s for 401 recordings | not measured |
| ChildPlay Gaze, every clip, 10 frames a second | OCSORT | 13.2 s for 401 recordings | not measured |
| ChildPlay Gaze, every clip, 10 frames a second | ByteTrack | 9.2 s for 401 recordings | not measured |
| ChildPlay Gaze, every clip, 10 frames a second | CBIoU | 12.8 s for 401 recordings | not measured |
| DanceTrack, validation videos, 10 frames a second | video.track, margin 0.1 | 33.2 s for 25 recordings | not measured |
| DanceTrack, validation videos, 10 frames a second | video.track, margin 0.5 | 31.5 s for 25 recordings | not measured |
| DanceTrack, validation videos, 10 frames a second | SORT | 11.0 s for 25 recordings | not measured |
| DanceTrack, validation videos, 10 frames a second | OCSORT | 9.0 s for 25 recordings | not measured |
| DanceTrack, validation videos, 10 frames a second | ByteTrack | 4.3 s for 25 recordings | not measured |
| DanceTrack, validation videos, 10 frames a second | CBIoU | 7.3 s for 25 recordings | not measured |
| PersonPath22, test videos, 5 frames a second | video.track, margin 0.1 | 1,170.9 s for 98 recordings | not measured |
| PersonPath22, test videos, 5 frames a second | video.track, margin 0.5 | 1,052.4 s for 98 recordings | not measured |
| PersonPath22, test videos, 5 frames a second | SORT | 24.4 s for 98 recordings | not measured |
| PersonPath22, test videos, 5 frames a second | OCSORT | 24.0 s for 98 recordings | not measured |
| PersonPath22, test videos, 5 frames a second | ByteTrack | 11.9 s for 98 recordings | not measured |
| PersonPath22, test videos, 5 frames a second | CBIoU | 24.1 s for 98 recordings | not measured |

Made with [`benchmarks/compare_trackers_recorded.py`](https://github.com/sensein/senselab/blob/2x/phase-4/benchmarks/compare_trackers_recorded.py). [Discussion](https://github.com/sensein/senselab/discussions/1252).

</details>
