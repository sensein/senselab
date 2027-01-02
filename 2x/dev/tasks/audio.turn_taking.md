# `audio.turn_taking`

For each of two speakers, who is projected to hold the floor 0 to 0.6 s and 0.6 to 2 s ahead (`p_now`, `p_future`), whether they are speaking (`vad`) and whether they give a backchannel now (`p_bc`).

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Studying how the two people in a conversation coordinate turns.

<div class="glance" markdown="1">

- **Runs on:** CPU, NVIDIA GPU
- **Default model:** `maai-kyoto/vap_en_kyoto`, MIT, no sign-up; commercial use: yes
- **Refused until you allow it:** `https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/60k_epoch4-d0f474de.pt` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-turn-taking)

</div>

## What you get

### `frames` (Intervals)

- **Units:** Per speaker, shares and probabilities from 0 to 1; `start_ns`/`end_ns`, integer nanoseconds on the recording's clock.
- **Time resolution:** One row every 100 ms; a row uses only the audio up to its end.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

result = sl.audio.turn_taking("path/to/audio")
frames = result.outputs["frames"]
```

## Limits and accuracy

- The models were trained on English conversations. Give `language` when you know it: another one is refused, and with none given the result records that English was assumed.
- Needs two channels at 16 kHz, one speaker on each; `signal.resample` changes the rate.
- The whole recording is read into memory, so memory grows with its length.
- For now no faster on a GPU than on 8 CPU cores ([#874](https://github.com/sensein/senselab/issues/874)).

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. This one is an exception: a run refuses `https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/60k_epoch4-d0f474de.pt` until you accept the terms. Why this one: Its license is MIT and it needs no sign-up, but the speech encoder it loads has no stated license; no other model here does this task. No more accurate model is recorded here. [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.audio.turn_taking.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.audio.turn_taking.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `maai` | The only backend: MaAI's streaming models, on a CPU or an NVIDIA GPU. | own env `maai` | cuda, cpu | not declared | yes | unknown, yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `VAPEnglish` | yes | MIT | yes | refused until you allow it | no | optional | who of two speakers is likely to speak next, frame by frame | - | maai | `maai-kyoto/vap_en_kyoto@8450d1d8bba95f1e240a82667b29cbc105b4ef78` |

Models a backend loads by itself, which a call does not name:

| Model | Backend | Role | Loaded for | License | Commercial use |
|---|---|---|---|---|---|
| `maai-kyoto/vap_bc_en@3ff203ce14de279045eb1b145a1dd24caa8f1c9d` | maai | backchannel | every call | MIT | yes |
| `url:https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/60k_epoch4-d0f474de.pt#sha256=d0f474de968c7243c20f43dee1626681618f2f150d3e638e82b79e22563b17f1` | maai | encoder | every call | LicenseRef-none-stated | unknown |

Refused until you allow it, for its license: `https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/60k_epoch4-d0f474de.pt`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Project who holds the floor next from two speakers' audio, one speaker per channel, named by its channel.

`frames` has a row per model frame. A row's values use only audio up to the row's end. For each speaker, in
channel order: `p_now.<speaker>` and `p_future.<speaker>`, the share of the projected voice activity that is
theirs 0 to 0.6 s and 0.6 to 2 s after the row's end (the two speakers' shares sum to 1); `vad.<speaker>`, the
probability that they are speaking; and `p_bc.<speaker>`, the probability that they give a backchannel now while
the other speaks. Audio after the last whole frame has no row.

`senselab.audio.turn_taking(...)` runs the task once. `senselab.audio.TurnTaking(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.turn_taking", "inputs": {"audio": "<path>"}, "params": {}, "model": "maai-kyoto/vap_en_kyoto@8450d1d8bba95f1e240a82667b29cbc105b4ef78", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `audio` | `Audio` | A conversation of two people, each on a channel of their own. Give a path to a local file, read when the call runs, or the Audio object. |

### Settings

Params of `audio.turn_taking`: the `language` spoken, and whether to predict `backchannel`s.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `language` | string or null | `null` | The language the two speak: a code such as `en`, or its English name; of `en-US` only `en` counts. One the model is not for is refused; with none given, the result says which was assumed. |
| `backchannel` | boolean | `true` | Also predict each speaker's backchannels, as the columns `p_bc.<speaker>`; false saves two of the three model passes. |

### Settings of one backend

Params of the `maai` backend, given as `backend_params={"maai": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `checkpoint` | `"multi-condition"` or `"standard"` | `"multi-condition"` | Which weights of the projection model: `multi-condition` was trained with noise and gain changes added, `standard` without. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `maai` | 1 | (Apache-2.0) AND (Apache-2.0 AND CNRI-Python) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (ISC) AND (MIT) AND (MIT-0) AND (MIT-CMU) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.turn_taking.json](audio.turn_taking.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
