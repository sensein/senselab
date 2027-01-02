# `audio.embedding_centre`

The embedding with the center subtracted.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Removing what all recordings share (microphone, room, model bias) before comparing voices.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-embedding-centre)

</div>

## What you get

### `centred` (Embedding)

- **Units:** None; compare vectors by cosine similarity, never by their raw values.
- **Time resolution:** One vector per input recording or clip.

## Example

```python
import senselab as sl

result = sl.audio.embedding_centre(embedding, centre)  # embedding, centre: values an earlier call returned
centred = result.outputs["centred"]
```

## Limits and accuracy

- The center must come from the same model as the embedding.
- A centered vector can be compared only with vectors centered on the same center, not with vectors that were not centered.
- A vector made from a speaker model's embeddings can identify the person, so treat it as identifying data.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain arithmetic, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Subtract a `centre` of an embedding's space from it: the `centred` embedding, in a space of its own.

The space names the center, so a centered embedding is compared only with others centered on the same one, never
with one that was not centered.

`senselab.audio.embedding_centre(...)` runs the task once. `senselab.audio.EmbeddingCentre(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "audio.embedding_centre", "inputs": {"embedding": "<object>", "centre": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `embedding` | `Embedding` | The embedding to center. Give the Embedding object as its format schema gives it; a string is not read as a path. |
| `centre` | `Embedding` | The embedding to subtract, of the same model, such as the mean of many speakers. Give the Embedding object as its format schema gives it; a string is not read as a path. |

### Settings

Base for a task's params.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.embedding_centre.json](audio.embedding_centre.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
