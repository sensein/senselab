# `audio.speaker_similarity`

How alike two voice embeddings are.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Checking whether a recording matches a participant's enrolled voice, with a threshold you choose and validate on your data.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-speaker-similarity)

</div>

## What you get

### `similarity` (Annotation)

- **Units:** Cosine similarity, from -1 to 1; higher is more alike.
- **Time resolution:** One score per pair.
- **Stored as:** `start_ns` (ns), `end_ns` (ns)

## Example

```python
import senselab as sl

result = sl.audio.speaker_similarity(left, right)  # left, right: values an earlier call returned
similarity = result.outputs["similarity"]
```

## Limits and accuracy

- The score is not a decision; what counts as the same speaker depends on the model and the data.
- A score identifies nobody by itself, but a table of scores can still link the recordings of one person.
- This is senselab 1.x's cosine similarity, for two vectors of one space: `metrics.cca` and `metrics.cka` compare whole sets instead, and no second cosine task is needed.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain arithmetic, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Score how alike two embeddings of one space are: an `Annotation` labeled `cosine`, scored by their cosine.

The score is a measurement; whether it means the same speaker is the caller's threshold to apply. To compare
embeddings about a mean, give it the outputs of `audio.embedding_centre`.

`senselab.audio.speaker_similarity(...)` runs the task once. `senselab.audio.SpeakerSimilarity(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.speaker_similarity", "inputs": {"left": "<object>", "right": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `left` | `Embedding` | The embedding of one voice. Give the Embedding object as its format schema gives it; a string is not read as a path. |
| `right` | `Embedding` | The embedding of the voice to compare it with, of the same model. Give the Embedding object as its format schema gives it; a string is not read as a path. |

### Settings

Base for a task's params.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.speaker_similarity.json](audio.speaker_similarity.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
