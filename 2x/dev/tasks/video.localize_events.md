# `video.localize_events`

Experimental, not for event times: the events of a label set you give that a video-language model finds in a clip's frames and sound, one interval per answer. Many events are missed and times are rough.

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Trying a video-language model on a label set written for the study, checked against human annotation.

<div class="glance" markdown="1">

- **Runs on:** NVIDIA GPU
- **Default model:** `Qwen/Qwen3-Omni-30B-A3B-Instruct`, Apache-2.0, no sign-up; commercial use: yes
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-localize-events)

</div>

## What you get

### `segments` (Intervals)

Experimental, not for event times: the events of a label set you give that a video-language model finds in a clip's frames and sound, one interval per answer. Many events are missed and times are rough.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds from the clip's start; your labels.
- **Time resolution:** The coarser of the model's frame grid at `fps` and `reply_resolution_s`; recorded on the output.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `points` (Events)

Experimental, not for event times: the model's instants of the labels you declare as points, such as an onset.

- **Units:** `time_ns`, integer nanoseconds from the clip's start; your labels.
- **Time resolution:** As `segments`.
- **Stored as:** `time_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.video.localize_events("path/to/video", instruction='List every interval in which the child shows one of the behaviors below.', labels={'red square': 'a red square is on screen'})
segments = result.outputs["segments"]
```

## Limits and accuracy

- The default model is hardly better than a guess made without looking, such as one every four seconds. Its share of starts found, less chance, was 6 points above the better of two such guesses in the 54 landscape clips (95 % interval -4 to 17), and 10 points above it in all 70 videos (0.3 to 19).
- The answers come from a language model: they are not validated measurements, and can miss or invent events; check them against human annotation before use.
- What `glimmer` adds over guessing is fewer made-up answers, hardly more starts. On 24 short public videos with 59 events, a guess every four seconds without looking gets 35 starts within a second, but 64 of its 122 answers are made up. `glimmer` got 32 to 39 in four runs that differ only in `seed`, with 12 to 19 of 64 to 70 made up. The default backend got 19, with 3 of 31 made up, and 26, with 6 of 51, in the windows of `sweep_events`. Less the share that as many evenly spaced answers get, that is 14 points for the guess, 30 to 41 for `glimmer`, and 20 and 24 for the default backend.
- Do not use the `glimmer` backend for event counts or times without checking them. It was tested on those 24 videos only (17 to 29 seconds, one label each, some of them from the train split), not on long recordings, clinic or lab video, or `points`.
- Each clip must fit the model; the `localize_events` pipeline cuts a long video to fit.
- Needs a GPU served by vLLM.
- With the default model, in 54 public landscape clips at 640x360, 49 of 140 starts were within a second (23 to 24 by chance), 54 events had no answer, and 24 of 98 answers were made up: they neither start within a second of an event nor touch one. The start of a clip's first event was found in 27 of 54 clips, a later one's 22 of 86 times. The run says nothing on whether the model reports events that are absent, and the model may have been trained on these clips ([#883](https://github.com/sensein/senselab/issues/883)).
- In 14 public upright clips, 24 of 42 starts were within a second (10 to 12 by chance) and no answer was made up. In made-up upright clips most times were wrong by more than a second at every size measured.
- In made-up landscape clips of 7 and 14 seconds, far fewer starts were right at 960x540 than at 640x360, so a larger video can be reduced first with `sl.video.standardize(video, profile="transient", resolution=640)`. Real clips did not show this: at 960x540 slightly more events had both edges within a second.
- Also measured on made-up clips only: in long windows, what is seen late in a window is placed too early, by a few seconds; the packaged rate and window length were not measured for this.
- The `glimmer` backend hears no sound and is slow. In `sweep_events` it is asked about one window at a time: 49 GPU seconds for a window of 14 seconds, about 3.5 GPU minutes for a minute of video (default backend: 6 seconds), and up to two minutes to start.
- The same video can give clearly different events with another `seed`: only 12 of the 24 videos got the same answers in all four runs. 26 of the 59 starts were found in every run, 18 in some and 15 in none, and 9 of the 25 places where an event was made up came back in every run. A second run finds a few more, and what both give can still be made up.
- The `glimmer` backend needs a GPU with about 79 GB of memory, such as an H100, and an NVIDIA driver for CUDA 13 (580 or later; tested with 620 only). A smaller GPU is refused. It uses a development build of vLLM; if its environment can no longer be built, see [#995](https://github.com/sensein/senselab/issues/995).
- Muse Glimmer comes with a use policy besides its license: read the model's entry in the catalogue first.
- On cuda, `vllm` and `glimmer` may not be reproducible: another run may answer the same input differently, by how much is not known.
- `results.reply_notes` counts what was left out of the model's replies, or changed in them: `unparsed`, replies that could not be read, so events may be missing; `salvaged`, replies cut off in their list, of which the whole events were kept; `cut_off`, replies that did not end by themselves, of which nothing was kept; `bad_item`, events without a usable time, or that are no event; `bad_label`, events with a label that was not asked for; `bad_order`, events that end before they start, or have no length; `outside`, events with a time outside the window, for which `glimmer` leaves out the reply; `clamped`, events with a time outside the window that was moved to its edge.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. This one is an exception: it needs an NVIDIA GPU. Why this one: Its license is Apache-2.0 and it needs no sign-up; no other model here runs without an NVIDIA GPU. More accurate where it was measured: `meta-models/Muse-Glimmer-1.5-30B`, which found 32 to 39 of 59 event starts within a second in four runs, against 19 for the default, but made up 12 to 19 answers, against 3, in 24 short public videos ([source](https://github.com/sensein/senselab/pull/996)). [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.video.localize_events.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.video.localize_events.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `vllm` | Qwen3-Omni 30B in vLLM, in its own environment: the default. Choose it for a first look at many recordings, and for events that are heard. | own env `vllm-video` | cuda | not declared | unknown | yes |
| `glimmer` (stack `vllm`) | Experimental: Muse Glimmer 1.5 30B in a development build of vLLM, in its own environment. What `glimmer` adds over guessing is fewer made-up answers, hardly more starts. Choose it to try a larger model on events you can see, when the GPU time does not matter and you check every answer; the `sweep_events` pipeline gives it the trial's windows. The task's `prompt` and `strict` do nothing here: it has a prompt of its own in `backend_params`, and always reads a reply strictly. `request.max_reply_tokens` there takes the place of `max_new_tokens`. | own env `vllm-glimmer` | cuda | 78.8 GB | unknown | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `Qwen3Omni` | yes | Apache-2.0 | yes | yes | no | needed | events that are seen or heard, for a first look | - | vllm | `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695` |
| `MuseGlimmer1_5` |  | Apache-2.0 | yes | yes | no | needed | events that are seen; experimental | - | glimmer | `meta-models/Muse-Glimmer-1.5-30B@4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |

<a id="api-details"></a>

## Settings and programming details

Experimental, not for event times: a video-language model's list of the labeled events it finds in one clip.

The item is one clip (a `Video`, or a `Video` with a span) and its source recording's audio (`multimodal.demux` of
the source), of which the clip's span is taken as `signal.crop` takes it; without it, or with an `Absent` one (a
video without sound), the video is sent alone. Audio is mono at the model's rate (`signal.channels`,
`signal.resample`). Frames are taken at `fps` by their own times, its instants counted from the item's first frame.
An instant no frame falls in, as in a gap, is sent the frame on screen then, so frames and audio keep one clock; how
many and where (`held_frames`), where a frame may be one too late by the rounding of its time (`late_frames`) or
because the one before it reads just too early (`passed_over`), the time of the first frame from the item's start
(`first_frame_gap`), and how many frames the model's processor enlarges, their area being below its limit for video
(`upscaled_frames`), are in the result's provenance. No frame is sent for the time before the first one, and no
sound either when that is more than one period of `fps`. The last frame stays on screen to a clip's end, and no
instant at or after the end is sent; a whole video, and a clip at a constant rate, ends with its last frame. The
reply is constrained to the labels and validated; `segments` are the intervals of the other labels, `points` the
instants of `point_labels`, both in ns from the item's start, at a time step that is the coarser of the model's
temporal grid at `fps` and `reply_resolution_s`. A clip the model refuses as too long is halved at the instant
nearest its middle, down to `min_window_s`, and the halves' items are put together as they are, so an event across
the split is one item in each; a clip still refused is `Absent` (`too-long`). What was left out of a reply or
changed in it is counted in `results.reply_notes`. The `localize_events` pipeline windows and crops a long video and
joins the clips' segments and points. The clip enters the key by its span on its source's clock as well as by its
frames (`span_keyed`), as the audio it is sent is the span's. The audio is cut by that span from the source's zero,
so it must be the clip's source's: that is the caller's wiring (the pipeline demuxes the record's own video), not a
clock the runtime checks.

With the default model about one event in three is found within a second of its start; many are missed and some
answers are made up. A result does not show it. The task's page has the measured limits, and when to reduce a video
first.

A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused.

`senselab.video.localize_events(...)` runs the task once. `senselab.video.LocalizeEvents(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.localize_events", "inputs": {"video": "<path>"}, "params": {"instruction": "List every interval in which the child shows one of the behaviors below.", "labels": {"red square": "a red square is on screen"}}, "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The clip to search: a video, or a part of one, short enough for the model. Give a path to a local file, read when the call runs, or the Video object. |
| `audio` | `Audio` | May be left out. Without it, the video goes alone. The sound of the whole video, from `multimodal.demux`, made one channel at the model's rate. `glimmer` does not use it. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `video.localize_events`: what to list, the closed label set, and how the reply is read.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `instruction` | string | required | One sentence of what to list, as the prompt states it. |
| `labels` | array of Label | required | The closed label set, label to definition, in prompt order; a mapping is taken in its order. |
| `point_labels` | array of string | `[]` | Labels that are instants: their items go to `points` at their start; the rest to `segments`. |
| `strict` | boolean | `false` | Accept only labels spelled exactly and times under `start_s` and `end_s`. |
| `fps` | integer or number or string or null | `"2"` | Take the first frame at or after each instant of this rate, by the frames' own times and each frame once: a ratio such as `10000/1001`, or an int or float (`5`, `12.5`), kept as the reduced fraction. A rate that divides a constant frame rate takes every `d`th frame; one above the frame rate takes every frame. None: every frame. The packaged default is `video/data/localize_events.yaml`'s. |
| `prompt` | object | `{"version": 3, "head": "You are watching {win} seconds of a recording, with its soundtrack. Time in this clip starts at 0.0 seconds and ends at {win} seconds.", "head_without_audio": "You are watching {win} seconds of a silent recording. Time in this clip starts at 0.0 seconds and ends at {win} seconds.", "points": "Except: {points} are instants, not intervals. Report each occurrence of them as one item whose start_s equals its end_s, the moment it happens, for example {{\"label\": \"{point}\", \"start_s\": 0.4, \"end_s\": 0.4}}.", "rules": "Rules:\n- Report every separate occurrence as its own item; the same label may occur several times, and different labels may occur in the same clip.\n- start_s and end_s are seconds from the start of this clip, between 0.0 and {win}, with one decimal; end_s is after start_s.\n- Use only the labels listed above, spelled exactly.\n- Any stream may be absent, silent, frozen or distorted in part or all of this clip; judge each label only from the evidence actually present in the stream it refers to, what is seen for something visible and what is heard for a sound.\n- If nothing from the list occurs in this clip, reply with an empty list: []\nReply with only a JSON list and no other text, for example [{{\"label\": \"{example}\", \"start_s\": 2.5, \"end_s\": 6.0}}]"}` | The text around the instruction and labels; the packaged template by default. |
| `reply_resolution_s` | number (exclusiveMinimum 0) | `0.1` | The resolution the template asks the reply's times in, in seconds. |
| `min_window_s` | number (exclusiveMinimum 0) | `4.0` | A window refused as too long is halved if it lasts at least twice this, in seconds. It is split at a frame's instant, so a half may be up to half a period of `fps` shorter, and far shorter when the first frame comes after the middle. |
| `max_new_tokens` | integer (minimum 1) | `2048` | The most tokens a reply may take. |
| `audio_tolerance_s` | number (minimum 0) | `0.05` | Audio that ends at most this long before the clip does is zero-filled to its end, in seconds; longer is refused. |

### Settings of one backend

Params of the `vllm` backend, given as `backend_params={"vllm": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_model_len": 32768, "max_num_seqs": 1, "gpu_memory_utilization": 0.9, "kv_cache_dtype": "auto", "generation_config": "vllm", "limit_mm_per_prompt": {"image": 0, "video": 1, "audio": 1}, "enable_prefix_caching": false, "mm_processor_cache_gb": 0, "flashinfer_sampler": false}` |  |

Params of the `glimmer` backend, given as `backend_params={"glimmer": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_model_len": 49152, "max_num_seqs": 12, "gpu_memory_utilization": 0.9, "kv_cache_dtype": "auto", "generation_config": "vllm", "limit_mm_per_prompt": {"image": 57, "video": 0, "audio": 0}, "enable_prefix_caching": false, "mm_processor_cache_gb": 0, "flashinfer_sampler": false}` |  |
| `request` | object | `{"long_side_px": 640, "reasoning_effort": "high", "current_date": "2026-12-27", "temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 0, "max_reply_tokens": 12000, "queued_at_once": 64, "prompt": {"version": 1, "text": "You are shown {win} seconds of a recording, from {a} to {b} seconds, as {n} pictures, {fps} a second. There is no sound. Before each picture stands its true time in the recording, in seconds.\n\n{instruction}\n\nLabels:\n{labels}\n\nRules:\n- Report every separate occurrence as its own item; the same label may occur several times.\n- start_s and end_s are the times in the recording, as written before the pictures, at which the occurrence begins and ends: between {a} and {b}, end_s after start_s.\n- Use only the labels listed above, spelled exactly.\n- Judge only from what is visible in the pictures. An occurrence may already be under way in the first picture, or still go on in the last.\n- If nothing from the list occurs, reply with an empty list of events.\nReply with only JSON and no other text, for example {{\"events\": [{{\"label\": \"{label}\", \"start_s\": {ex_a}, \"end_s\": {ex_b}}}]}}", "points": "These labels are instants: {points}. Report each occurrence of one as its own item, with end_s equal to start_s."}}` |  |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `vllm` | 7 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT) AND (Apache-2.0 AND BSD-2-Clause) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (Apache-2.0 OR BSD-3-Clause) AND (Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause AND ISC) AND (BSD-3-Clause-Clear) AND (CC0-1.0 OR Apache-2.0) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (ISC) AND (LGPL-2.1-only) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (LicenseRef-NVIDIA-Proprietary) AND (LicenseRef-NVIDIA-Software-License-Agreement) AND (LicenseRef-repoze-bsd-derived) AND (MIT) AND (MIT OR Apache-2.0) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Unlicense) AND (Zlib) | strong | every value |
| `glimmer` | 1 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT) AND (Apache-2.0 AND BSD-2-Clause) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (Apache-2.0 OR BSD-3-Clause) AND (Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause AND ISC) AND (BSD-3-Clause-Clear) AND (CC0-1.0 OR Apache-2.0) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (ISC) AND (LGPL-2.1-only) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (LicenseRef-NVIDIA-Proprietary) AND (LicenseRef-NVIDIA-Software-License-Agreement) AND (LicenseRef-repoze-bsd-derived) AND (MIT) AND (MIT OR Apache-2.0) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND (Apache-2.0 OR MIT)) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Unlicense) AND (Zlib) | strong | `min_window_s`: 4.0; `max_new_tokens`: 2048; `audio_tolerance_s`: 0.05 |

### Machine-readable

[video.localize_events.json](video.localize_events.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate at which no new frame was there and the one before was still on screen; `late_frames`, instants whose frame may be one too late, by the rounding of the frame times; `passed_over`, instants that a frame is just too early for, so that the next one was taken; `empty`, replies that say there is no event; `folded`, labels that were matched after changes of case, spaces, or hyphens; `refused`, windows the model refused as too long; `audio_filled_samples`, samples of silence added to sound that ends before the clip; `audio_absent`, clips without sound; `audio_unused`, clips whose sound was not given to the model; `first_frame_gap`, clips whose first frame is after their start; `upscaled_frames`, frames that the model's processor enlarges.
