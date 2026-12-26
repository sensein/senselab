# `audio.speaker_enrollment`

A vector that places the recording in the model's space: recordings that sound alike are close.

Helps answer: [Who is speaking, and when?](../index.html#who-is-speaking-and-when)

## What you get

### `embedding` (Embedding)

A vector that places the recording in the model's space: recordings that sound alike are close.

- **Units:** None; compare vectors by cosine similarity, never by their raw values.
- **Time resolution:** One vector per input recording or clip.




## What it is used for

Building one reference voice per participant from several recordings. Pooled speaker embeddings are compared across sessions to follow a person's voice over time, and to check that recordings filed under one participant come from one speaker.

## Limits

- Needs at least two recordings of the speaker.
- Recordings of another speaker pull the reference towards them; `reject_contamination` keeps the largest group.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain arithmetic, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.audio.speaker_enrollment(embeddings)  # embeddings: values an earlier call returned
embedding = result.outputs["embedding"]
```

## API details

Pool the embeddings of one speaker's recordings into one enrolment `Embedding` in their space.

The embeddings are unit-normalised on entry, so a recording counts by its direction and not its loudness; one with
no direction is set aside, and at least two are needed. With `reject_contamination` the embeddings are first
clustered by angle and only the largest group is kept. Run it over a grouping key to enrol each participant.

`senselab.audio.speaker_enrollment(...)` runs the task once. `senselab.audio.SpeakerEnrollment(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.speaker_enrollment", "inputs": {"embeddings": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `embeddings` | `list[Embedding]` | a JSON value |

Params. Params of `audio.speaker_enrollment`: the `aggregate` of the recordings' directions, and its `trim_fraction`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `aggregate` | `"spherical_mean"` or `"trimmed_mean"` or `"medoid"` | `"spherical_mean"` | `spherical_mean`: the mean direction of the unit-length embeddings. `trimmed_mean`: the same after dropping the `trim_fraction` of embeddings least aligned with the rest. `medoid`: the embedding nearest all the others by angle. |
| `trim_fraction` | number (minimum 0) | `0.1` | The share of embeddings `trimmed_mean` drops, rounded down; no other aggregate takes it. |
| `reject_contamination` | boolean | `false` | Keep only the largest group of the embeddings, found by clustering on angle, before pooling them. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [audio.speaker_enrollment.json](audio.speaker_enrollment.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
