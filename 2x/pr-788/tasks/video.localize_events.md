# `video.localize_events`

When each event of a label set you give occurs in a clip, as a video-language model answers from its frames and sound: one interval per event.

Helps answer: [What is in the video, and when do events happen?](../index.html#events-in-video)

## What you get

### `segments` (Intervals)

When each event of a label set you give occurs in a clip, as a video-language model answers from its frames and sound: one interval per event.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds from the clip's start; your labels.
- **Time resolution:** The coarser of the model's frame grid at `fps` and `reply_resolution_s`; recorded on the output.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



### `points` (Events)

The instants of the labels you declare as points, such as an onset.

- **Units:** `time_ns`, integer nanoseconds from the clip's start; your labels.
- **Time resolution:** As `segments`.
- **Stored as:** `time_ns` (ns), `time_step_ns` (ns)



## What it is used for

Annotating behaviour in video with a label set written for the study, as a first pass for review.

## Limits

- The answers come from a language model: they are not validated measurements, and can miss or invent events; check them against human annotation before use.
- Each clip must fit the model; a long video is windowed and cropped first (the `localize_events` pipeline does this).
- Needs a GPU served by vLLM.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `vllm` | Qwen3-Omni 30B served by vLLM, in its own environment; the only backend. | own env `vllm-video` | cuda | - | unknown |

Models:

| Model | Backends | Licence | Commercial use | Gated | Longest input | Default |
|---|---|---|---|---|---|---|
| `Qwen/Qwen3-Omni-30B-A3B-Instruct` | vllm | Apache-2.0 | yes | no | - | yes |

## Example

```python
import senselab as sl

result = sl.video.localize_events("path/to/video", "path/to/audio", instruction='List every interval in which the child shows one of the behaviours below.', labels={'red square': 'a red square is on screen'})
segments = result.outputs["segments"]
```

## API details

List when the labelled events of a closed set occur in one clip, as a video-language model answers.

The item is one clip (a `Video`, or a `Video` with a span) and its source recording's audio (`multimodal.demux` of
the source), of which the clip's span is taken as `signal.crop` takes it; an `Absent` audio (a video without sound)
sends the video alone. Audio is mono at the model's rate (`signal.channels`, `signal.resample`). Frames are taken
at `fps`, which must divide the frame rate. The reply is constrained to the labels and validated; `segments` are
the intervals of the other labels, `points` the instants of `point_labels`, both in ns from the item's start, at a
time step that is the coarser of the model's temporal grid at `fps` and `reply_resolution_s`. A clip the model
refuses as too long is halved, down to `min_window_s`, and the halves' items are joined; one still refused is
`Absent` (`too-long`). The counts of what validation dropped or repaired are in the result's provenance. The
`localize_events` pipeline windows and crops a long video and joins the clips' segments and points. The clip
enters the key by its span on its source's clock as well as by its frames (`span_keyed`), as the audio it is sent
is the span's. The audio is cut by that span from the source's zero, so it must be the clip's source's: that is the
caller's wiring (the pipeline demuxes the record's own video), not a clock the runtime checks.

`senselab.video.localize_events(...)` runs the task once. `senselab.video.LocalizeEvents(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.localize_events", "inputs": {"video": "<path>", "audio": "<path>"}, "params": {"instruction": "List every interval in which the child shows one of the behaviours below.", "labels": {"red square": "a red square is on screen"}}, "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695", "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | a path to a local file, read when the call runs, or the Video object |
| `audio` | `Audio` | a path to a local file, read when the call runs, or the Audio object |

Params. Params of `video.localize_events`: what to list, the closed label set, and how the reply is read.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `instruction` | string | required | One sentence of what to list, as the prompt states it. |
| `labels` | array of Label | required | The closed label set, label to definition, in prompt order; a mapping is taken in its order. |
| `point_labels` | array of string | `[]` | Labels that are instants: their items go to `points` at their start; the rest to `segments`. |
| `strict` | boolean | `false` | Accept only labels spelled exactly and times under `start_s` and `end_s`. |
| `fps` | integer or number or string or null | `"2"` | Resample to this exact rate, which must divide the video's frame rate: a ratio such as `10000/1001`, or an int or float that is exactly the rate (`5`, `12.5`); `9.99` is not `10000/1001`. It is kept as the reduced fraction. None: every frame. The packaged default is `video/data/localize_events.yaml`'s. |
| `prompt` | PromptTemplate | `{"version": 3, "head": "You are watching {win} seconds of a recording, with its soundtrack. Time in this clip starts at 0.0 seconds and ends at {win} seconds.", "head_without_audio": "You are watching {win} seconds of a silent recording. Time in this clip starts at 0.0 seconds and ends at {win} seconds.", "points": "Except: {points} are instants, not intervals. Report each occurrence of them as one item whose start_s equals its end_s, the moment it happens, for example {{\"label\": \"{point}\", \"start_s\": 0.4, \"end_s\": 0.4}}.", "rules": "Rules:\n- Report every separate occurrence as its own item; the same label may occur several times, and different labels may occur in the same clip.\n- start_s and end_s are seconds from the start of this clip, between 0.0 and {win}, with one decimal; end_s is after start_s.\n- Use only the labels listed above, spelled exactly.\n- Any stream may be absent, silent, frozen or distorted in part or all of this clip; judge each label only from the evidence actually present in the stream it refers to, what is seen for something visible and what is heard for a sound.\n- If nothing from the list occurs in this clip, reply with an empty list: []\nReply with only a JSON list and no other text, for example [{{\"label\": \"{example}\", \"start_s\": 2.5, \"end_s\": 6.0}}]"}` | The text around the instruction and labels; the packaged template by default. |
| `reply_resolution_s` | number (exclusiveMinimum 0) | `0.1` | The resolution the template asks the reply's times in, in seconds. |
| `min_window_s` | number (exclusiveMinimum 0) | `4.0` | A window refused as too long is halved while each half is at least this long, in seconds. |
| `max_new_tokens` | integer (minimum 1) | `2048` | The most tokens a reply may take. |
| `audio_tolerance_s` | number (minimum 0) | `0.05` | Audio that ends at most this long before the clip does is zero-filled to its end, in seconds; longer is refused. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `vllm` | 3 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT) AND (Apache-2.0 AND BSD-2-Clause) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (Apache-2.0 OR BSD-3-Clause) AND (Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause AND ISC) AND (BSD-3-Clause-Clear) AND (CC0-1.0 OR Apache-2.0) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (ISC) AND (LGPL-2.1-only) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (LicenseRef-NVIDIA-Proprietary) AND (LicenseRef-NVIDIA-Software-License-Agreement) AND (LicenseRef-repoze-bsd-derived) AND (MIT) AND (MIT OR Apache-2.0) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Unlicense) AND (Zlib) | strong | every value |

Params of the `vllm` backend, given as `backend_params={"vllm": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | EngineSettings | `{"max_model_len": 32768, "max_num_seqs": 1, "gpu_memory_utilization": 0.9, "kv_cache_dtype": "auto", "generation_config": "vllm", "limit_mm_per_prompt": {"image": 0, "video": 1, "audio": 1}, "enable_prefix_caching": false, "mm_processor_cache_gb": 0, "flashinfer_sampler": false}` |  |

Machine-readable: [video.localize_events.json](video.localize_events.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
