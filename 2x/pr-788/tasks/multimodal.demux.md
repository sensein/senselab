# `multimodal.demux`

The soundtrack of a video.

Helps answer: [What is in the video, and when do events happen?](../index.html#events-in-video)

## What you get

### `audio` (Audio)

The soundtrack of a video.

- **Units:** Audio samples at the stream's own rate and channels.
- **Time resolution:** Sample by sample, on the video's timeline: a time in the audio is that time in the video.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)



## What it is used for

Analysing the speech in video recordings with the audio tasks.

## Limits

- A video with no audio stream gives an `Absent` audio, marked with its cause.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `pyav` | The only backend: PyAV, in its own environment. | own env `av` | cpu | - | yes |

This task loads no model.

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

video = hf_hub_download("sensein/senselab-examples", "video/wikitongues_simon_45s.mp4", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.multimodal.demux(video)
audio = result.outputs["audio"]
```

## API details

The audio of a video, on the video's clock.

The audio keeps its stream's sampling rate and channels, as float32 full scale, and carries the video's anchor:
its time zero is the container's start, the earliest start of any stream. An audio stream that starts later than
the container is preceded by silence for the difference, rounded half to even to whole samples, so sample `k` is
`k / sampling_rate` seconds after the container's start. A video with no audio stream has an `Absent` audio
(`no-audio`), which a task that accepts one reads as a silent video; a `stream` that is not an audio stream of it
is a content fault. Resampling and mixing down are `signal.resample` and `signal.channels`.

`senselab.multimodal.demux(...)` runs the task once. `senselab.multimodal.Demux(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "multimodal.demux", "inputs": {"video": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | a path to a local file, read when the call runs, or the Video object |

Params. Params of `multimodal.demux`: `stream`, the audio stream taken.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `stream` | integer (minimum 0) or null | `null` | Index, in the container, of the audio stream to take; None takes the first audio stream. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `pyav` | 3 | (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (Zlib) | strong | every value |

Machine-readable: [multimodal.demux.json](multimodal.demux.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
