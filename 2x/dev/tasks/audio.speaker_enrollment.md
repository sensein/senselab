# `audio.speaker_enrollment`

One reference vector for a speaker, pooled from their recordings.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Building one reference voice per participant from several recordings. Pooled speaker embeddings are compared across sessions to follow a person's voice over time, and to check that recordings filed under one participant come from one speaker. A voice changes with age, a child's most, and close relatives can sound alike: over years, or within a family, check by listening.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-speaker-enrollment)

</div>

## What you get

### `embedding` (Embedding)

- **Units:** None; compare vectors by cosine similarity, never by their raw values.
- **Time resolution:** One vector per input recording or clip.

## Example

```python
import senselab as sl

pipeline = sl.Pipeline("enroll")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
embedded = pipeline.add(sl.audio.Embeddings(), audio=audio)
pooled = pipeline.add(sl.audio.SpeakerEnrollment(), embeddings=pipeline.gather(embedded.out.embedding))
pipeline.output(embedding=pooled.out.embedding)
paths = ["rec1.wav", "rec2.wav"]  # one speaker's recordings
dataset = sl.Dataset.from_records([{"id": p, "inputs": {"audio": p}} for p in paths])
results = sl.run(pipeline, dataset)
```

## Limits and accuracy

- Needs at least two recordings of the speaker.
- Recordings of another speaker pull the reference towards them; `reject_contamination` keeps the largest group.
- A vector made from a speaker model's embeddings can identify the person, so treat it as identifying data.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain arithmetic, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Pool the embeddings of one speaker's recordings into one enrollment `Embedding` in their space.

The embeddings are unit-normalized on entry, so a recording counts by its direction and not its loudness; one with
no direction is set aside, and at least two are needed. With `reject_contamination` the embeddings are first
clustered by angle and only the largest group is kept. Run it over a grouping key to enroll each participant.

`senselab.audio.speaker_enrollment(...)` runs the task once. `senselab.audio.SpeakerEnrollment(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `embeddings` | `list[Embedding]` | Embeddings of recordings of one speaker, all of one model. Give a list of Embedding, at least one. |

### Settings

Params of `audio.speaker_enrollment`: the `aggregate` of the recordings' directions, and its `trim_fraction`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `aggregate` | `"spherical_mean"` or `"trimmed_mean"` or `"medoid"` | `"spherical_mean"` | `spherical_mean`: the mean direction of the unit-length embeddings. `trimmed_mean`: the same after dropping the `trim_fraction` of embeddings least aligned with the rest. `medoid`: the embedding nearest all the others by angle. |
| `trim_fraction` | number (minimum 0) | `0.1` | The share of embeddings `trimmed_mean` drops, rounded down; no other aggregate takes it. |
| `reject_contamination` | boolean | `false` | Keep only the largest group of the embeddings, found by clustering on angle, before pooling them. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.speaker_enrollment.json](audio.speaker_enrollment.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
