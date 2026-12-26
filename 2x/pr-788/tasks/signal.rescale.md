# `signal.rescale`

The series converted to other units of the same kind.

Helps answer: [How do I prepare, cut and combine recordings for analysis?](../index.html#preparing-recordings)

## What you get

### `rescaled` (RegularSeries)

The series converted to other units of the same kind.

- **Units:** The series' own units, as the input.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)



## What it is used for

Putting sensor data from different devices into common units.

## Limits

- Only units of one family convert; full-scale audio has no physical unit.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain signal processing, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.signal.rescale("path/to/series", to_units='m/s^2')
rescaled = result.outputs["rescaled"]
```

## API details

Convert every channel of a regularly sampled series to `to_units`, keeping its rate and class.

A channel in the units already is unchanged. A channel whose units are not in the table, or in another family
than `to_units`, is refused. The product is in float64 and the output float32.

`senselab.signal.rescale(...)` runs the task once. `senselab.signal.Rescale(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.rescale", "inputs": {"series": "<path>"}, "params": {"to_units": "m/s^2"}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | a path to a local file, read when the call runs, or the RegularSeries object |

Params. Params of `signal.rescale`: the units `to_units` every channel is converted to.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `to_units` | string | required | A unit of `data/units.yaml`. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [signal.rescale.json](signal.rescale.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
