# `video.describe_scene`

The visible environment of one frame of a recorded call: number of tiles, cameras on and people visible, layout, and whether other people or distractions are seen.

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html), [How good is the recording?](../questions/recording-quality/index.html)

**Used for:** Coding the recording environment of many video calls, one chosen frame at a time.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU, Apple GPU
- **Default model:** `Qwen/Qwen3-VL-4B-Instruct`, Apache-2.0, no sign-up; commercial use: yes
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-describe-scene)

</div>

## What you get

### `scene` (Intervals)

The visible environment of one frame of a recorded call: number of tiles, cameras on and people visible, layout, and whether other people or distractions are seen.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; counts, and flags of 1 or 0.
- **Time resolution:** One row for the one frame described.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `tiles` (Intervals)

Per participant tile: camera on, people visible, setting, background, lighting, head framing and distractions.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; counts, and flags of 1 or 0.
- **Time resolution:** One row per tile of the frame.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `notes` (PlainText)

The model's one-sentence remark about the frame.

- **Units:** Text.
- **Time resolution:** One per frame.

## Example

```python
import senselab as sl

result = sl.video.describe_scene("path/to/video")
scene = result.outputs["scene"]
```

## Limits and accuracy

- The values are a language model's judgment and carry no confidence; check them against your own coding.
- Only the first frame of the clip given is described.
- From `transformers` on an NVIDIA GPU, a frame gets the same reply in every run, on one kind of card; its backend param `deterministic: false` gives that up for speed and memory.
- A frame with no valid reply is absent in every output, never filled in.
- The remark may describe a person; `notes=False` leaves it out.
- On cuda, `transformers` with `deterministic=False` is not reproducible: 10 of 16 frames, chosen as hard to decide, did not get one reply in four runs.
- On mps, `transformers` may not be reproducible: another run may answer the same input differently, by how much is not known.
- On cuda, `vllm` may not be reproducible: another run may answer the same input differently, by how much is not known.
- `results.reply_notes` counts what was left out of the model's replies, or changed in them: `invalid_replies`, replies that were no valid description; `repaired`, frames whose second reply, a correction, was taken; `cut_off`, replies that ended at `max_new_tokens`.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is Apache-2.0, it needs no sign-up, and its `transformers` backend runs on a CPU, an NVIDIA GPU, or an Apple GPU; its speed and memory on a CPU were not measured. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.video.describe_scene.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.video.describe_scene.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `transformers` | Qwen3-VL 4B through transformers, on a GPU, Apple silicon or a CPU. | own env `video-transformers` | cuda, mps, cpu | 11.5 GB | unknown | yes |
| `vllm` | The same model served by vLLM on an NVIDIA GPU, its replies held to the expected shape. | own env `vllm-video` | cuda | not declared | unknown | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `Qwen3VL_4B` | yes | Apache-2.0 | yes | yes | no | optional | a description of the surroundings a frame shows | - | transformers, vllm | `Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17` |

<a id="api-details"></a>

## Settings and programming details

Describe the visible environment of a recorded call in one frame, as a vision-language model answers.

The item is a clip, usually of one frame of `video.sample_frames` (`signal.crop`), of which the first frame is
described; every row is over that frame's span. `scene` has one row: `n_tiles` as the model counts them,
`n_camera_on` and `n_people_visible` summed over the tiles it lists, then flags (1 or 0): `other_people_present` in
any tile, `layout.<value>` and, in any tile, `distraction.<value>`. `tiles` has a row per participant tile,
labeled 0 for the largest and on in the model's order: `camera_on`, `n_people_visible`, `other_people_present`,
`setting.<value>`, `background_type.<value>`, `lighting.<value>`, `head_framing.<value>` and
`distraction.<value>`. `notes` is the model's remark in one sentence. So the mean of a flag over frames
(`signal.summarize`) is the fraction of frames that show it. The values are the model's judgment and carry no
confidence. A reply that is not valid is sent back once for correction, unless it was cut off at `max_new_tokens`
or lists more tiles than it counts; a frame with no valid reply is `Absent` (`invalid-reply`) in every output,
never filled in, and one the model refuses as too long is `too-long`. A valid reply without a remark leaves `notes`
`Absent` (`not-stated`). Invalid, repaired and cut-off replies are counted in `results.reply_notes`.

On cuda, `transformers` gives the same reply to the same frame in every run on one kind of GPU with the locked env,
alone or in a batch. Another GPU or driver may give another reply. That costs memory and time; its backend param
`deterministic: false` gives it up for a smaller card. `vllm`, and `transformers` on mps or cpu, state no such
guarantee.

`transformers` is not placed on a GPU with too little memory for the default frame size. Where the profile also has
a CPU class, the task then runs on the CPU, without a warning and much more slowly; elsewhere it is refused.

A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused.

`senselab.video.describe_scene(...)` runs the task once. `senselab.video.DescribeScene(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.describe_scene", "inputs": {"video": "<path>"}, "params": {}, "model": "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | A clip of the recorded call, usually of one frame: its first frame is described. Give a path to a local file, read when the call runs, or the Video object. |

### Settings

Params of `video.describe_scene`: the frame's size, the questions, and whether the free text is kept.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `notes` | boolean | `true` | Keep the model's free-text remark, which may describe a person; False leaves `notes` `Absent` (`not-requested`). |
| `long_side_px` | integer (minimum 2) | `896` | The frame is reduced to this many pixels on its longer side; a smaller frame is sent as it is. The GPU memory `transformers` needs beside the weights grows with its fourth power: about 20 GB in all at 1920 for a 16:9 frame, or 10 with its backend param `deterministic` false; a square frame needs about twice that (an estimate). Placement checks a card for the default size only, so a card can pass and still run out of memory with a larger frame. |
| `max_new_tokens` | integer (minimum 1) | `3072` | The most tokens a reply may take; a reply cut off there is invalid. |
| `max_tiles` | integer (minimum 1) | `25` | The most participant tiles a reply may list; a longer list is invalid. |
| `max_notes_chars` | integer (minimum 1) | `500` | The most characters of the free-text remark; a longer one is invalid. |
| `prompt` | object | `{"version": 1, "schema_text": "{\n \"layout\": \"gallery\" \| \"speaker_view\" \| \"screen_share\" \| \"single\" \| \"other\",\n \"n_tiles\": <integer, number of participant video tiles; 1 if a single view>,\n \"tiles\": [\n {\n \"camera_on\": <true \| false>,\n \"n_people_visible\": <integer>,\n \"setting\": \"home\" \| \"office\" \| \"clinic\" \| \"vehicle\" \| \"outdoors\" \| \"classroom\" \| \"other\" \| \"unknown\",\n \"background_type\": \"real\" \| \"virtual\" \| \"blurred\" \| \"unknown\",\n \"lighting\": \"good\" \| \"dim\" \| \"backlit\" \| \"uneven\" \| \"unknown\",\n \"other_people_present\": <true \| false>,\n \"distractions\": [zero or more of \"pets\", \"children\", \"tv_screen\", \"phone_use\", \"eating\",\n \"moving_background\", \"noise_source_visible\"; or [\"none\"]],\n \"head_framing\": \"centered\" \| \"partial\" \| \"off_frame\"\n }\n ],\n \"notes\": \"<one short sentence>\"\n}", "describe": "This image is one frame of a recorded video call or video interview. Describe the visible environment of each participant tile.\nReturn STRICT JSON only, on a single line without indentation (no markdown, no code fences, no commentary), matching exactly this schema:\n{schema}\nRules: list one entry in \"tiles\" per participant tile, the largest tile first; a frame showing one person or one camera view is layout \"single\" with one tile. A tile showing only a name, initials or an avatar has camera_on false, n_people_visible 0, setting, background_type and lighting \"unknown\", and head_framing \"off_frame\". \"other_people_present\" means someone besides the tile's main participant is visible, so it is true whenever n_people_visible is greater than 1. Use only the listed values.", "repair": "The text below was supposed to be JSON matching this schema:\n{schema}\nIt failed validation with this error:\n{error}\nText:\n{text}\nReturn only the corrected JSON object, no markdown and no commentary.", "repair_max_chars": 8192}` | The questions asked; the packaged ones by default. |

### Settings of one backend

Params of the `transformers` backend, given as `backend_params={"transformers": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `deterministic` | boolean | `true` | On cuda, use only operations that give the same reply to the same frame in every run, on one kind of GPU with the locked env. It costs memory, about 20 GB in all against 10 for a 16:9 frame at `long_side_px` 1920 and about twice that for a square one (an estimate), and once warm about 1.7 times the time. Set it to false for a smaller card; replies may then differ from run to run. On cpu and mps it changes nothing. |

Params of the `vllm` backend, given as `backend_params={"vllm": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"max_model_len": 8192, "max_num_seqs": 1, "gpu_memory_utilization": 0.9, "kv_cache_dtype": "auto", "generation_config": "vllm", "limit_mm_per_prompt": {"image": 1, "video": 0, "audio": 0}, "enable_prefix_caching": false, "mm_processor_cache_gb": 0, "flashinfer_sampler": false}` |  |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `transformers` | 3 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (ISC) AND (LicenseRef-NVIDIA-Proprietary) AND (MIT) AND (MIT-CMU) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |
| `vllm` | 2 | (0BSD) AND (Apache-2.0) AND (Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT) AND (Apache-2.0 AND BSD-2-Clause) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 AND MIT) AND (Apache-2.0 OR BSD-2-Clause) AND (Apache-2.0 OR BSD-3-Clause) AND (Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause) AND (BSD-2-Clause AND Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause AND ISC) AND (BSD-3-Clause-Clear) AND (CC0-1.0 OR Apache-2.0) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (ISC) AND (LGPL-2.1-only) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (LicenseRef-NVIDIA-Proprietary) AND (LicenseRef-NVIDIA-Software-License-Agreement) AND (LicenseRef-repoze-bsd-derived) AND (MIT) AND (MIT OR Apache-2.0) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Unlicense) AND (Zlib) | strong | every value |

### Machine-readable

[video.describe_scene.json](video.describe_scene.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
