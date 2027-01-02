# `multimodal.demux`

The soundtrack of a video.

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Analyzing the speech in video recordings with the audio tasks.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-multimodal-demux)

</div>

## What you get

### `audio` (Audio)

- **Units:** Audio samples at the stream's own rate and channels.
- **Time resolution:** Sample by sample, on the video's timeline: a time in the audio is that time in the video.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
from huggingface_hub import hf_hub_download

import senselab as sl

video = hf_hub_download("sensein/senselab-examples", "video/events_synthetic.mkv", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.multimodal.demux(video)
audio = result.outputs["audio"]
```

## Limits and accuracy

- A video with no audio stream gives an `Absent` audio, marked with its cause.
- Of several sound tracks the first that can be decoded is taken, unless `stream` names one. The lineage of the result says which it was.
- Of a clip only its own part of the sound is held in memory. PCM, FLAC and ALAC in MP4, MOV and M4A are read from there, and PCM in AVI. AAC, Opus, MP3 and other sound, and all sound in MKV, WebM and other files, is decoded from the start of the file, so a clip late in a long file costs the decoding up to its end.
- For many clips of one long file, take the sound of the whole video once and cut it with `signal.crop`.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `pyav` | The only backend: PyAV, in its own environment. | own env `av` | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The audio of a video, on the video's clock.

The audio keeps its stream's sampling rate and channels, as float32 full scale, and carries the video's anchor:
its time zero is the container's start, the earliest start of any stream. An audio stream that starts later than
the container is preceded by silence for the difference, rounded half to even to whole samples, so sample `k` is
`k / sampling_rate` seconds after the container's start. A video with no audio stream has an `Absent` audio
(`no-audio`), which a task that accepts one reads as a silent video; a `stream` that is not an audio stream of it
is a content fault. Resampling and mixing down are `signal.resample` and `signal.channels`.

The audio of a clip is the part of its source's in the span, on the clip's clock. `signal.crop` cuts the
same samples of the whole if the sound is of 16 or 24 bits. Other sound is rounded to 24 bits below its peak, the
clip's and the whole's each by itself, so where the clip is quieter the two differ by up to a 10-millionth of the
next power of two above the whole's peak. The audio is `Absent` (`no-audio`) where the source's sound has ended.
Only that part is held in memory. PCM, FLAC and ALAC in MP4, MOV and M4A are read from there, and PCM in AVI. Any
other sound, such as AAC, Opus and MP3 or all of MKV and WebM, is decoded from the start of the file up to the
clip's end. For many clips of one long file, take the audio of the whole once and cut it with `signal.crop`.

`senselab.multimodal.demux(...)` runs the task once. `senselab.multimodal.Demux(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "multimodal.demux", "inputs": {"video": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The video whose sound to take. Give a path to a local file, read when the call runs, or the Video object. |

### Settings

Params of `multimodal.demux`: `stream`, the audio stream taken.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `stream` | integer (minimum 0) or null | `null` | Index, in the container, of the audio stream to take; None takes the first audio stream. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `pyav` | 4 | (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (Zlib) | strong | every value |

### Machine-readable

[multimodal.demux.json](multimodal.demux.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
