# `audio.embedding_mean`

The mean of a set of embeddings.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** The center of a set of embeddings, for example of a whole cohort, to subtract with `audio.embedding_centre`.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-audio-embedding-mean)

</div>

## What you get

### `mean` (Embedding)

- **Units:** None; compare vectors by cosine similarity, never by their raw values.
- **Time resolution:** One vector per input recording or clip.

## Example

```python
import senselab as sl

pipeline = sl.Pipeline("pool")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
embedded = pipeline.add(sl.audio.Embeddings(), audio=audio)
pooled = pipeline.add(sl.audio.EmbeddingMean(), embeddings=pipeline.gather(embedded.out.embedding))
pipeline.output(mean=pooled.out.mean)
paths = ["rec1.wav", "rec2.wav"]  # the recordings to pool
dataset = sl.Dataset.from_records([{"id": p, "inputs": {"audio": p}} for p in paths])
results = sl.run(pipeline, dataset)
```

## Limits and accuracy

- Needs at least two embeddings from one model.
- A vector made from a speaker model's embeddings can identify the person, so treat it as identifying data.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain arithmetic, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Average embeddings of one space, as given and not normalized: the `mean`, at least two of them.

`senselab.audio.embedding_mean(...)` runs the task once. `senselab.audio.EmbeddingMean(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `embeddings` | `list[Embedding]` | The embeddings to average, at least two, all of one model. Give a list of Embedding, at least one. |

### Settings

Base for a task's params.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[audio.embedding_mean.json](audio.embedding_mean.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
