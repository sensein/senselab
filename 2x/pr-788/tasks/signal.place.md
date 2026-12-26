# `signal.place`

Results computed on clips, joined back on the original recording's timeline.

Helps answer: [How do I prepare, cut and combine recordings for analysis?](../index.html#preparing-recordings)

## What you get

### `placed` (Timed)

Results computed on clips, joined back on the original recording's timeline.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the original clock.
- **Time resolution:** The coarsest grid of the joined results.




## What it is used for

Analysing pieces separately and reporting times in the whole recording.

## Limits

- Takes the `extents` of `signal.crop`, in order.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain signal processing, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.signal.place(elements, spans)  # elements, spans: values an earlier call returned
placed = result.outputs["placed"]
```

## API details

Join timed results, one per span of `spans`, with each result's times moved by its span's start.

`spans` are the `extents` of `signal.crop`. The `i`th element is placed at the start of the `i`th span and its
times become times on the spans' clock. The
joined result is on the coarsest `time_step_ns` of its elements, of the elements' type: `Intervals`, `Events` or
`Transcript`, whose extent covers every element's. A result with no times is joined as it is.

`senselab.signal.place(...)` runs the task once. `senselab.signal.Place(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.place", "inputs": {"elements": "<object>", "spans": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `elements` | `list[Timed]` | a JSON value |
| `spans` | `Intervals` | the Intervals object as its format schema gives it; a string is not read as a path |

Params. Params of `signal.place`: none.

No params.

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [signal.place.json](signal.place.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
