# `signal.spans`

Intervals combined (union, intersection, subtraction), gaps merged or short ones dropped.

Helps answer: [How do I prepare, cut and combine recordings for analysis?](../index.html#preparing-recordings), [Who is speaking, and when?](../index.html#who-is-speaking-and-when)

## What you get

### `spans` (Intervals)

Intervals combined (union, intersection, subtraction), gaps merged or short ones dropped.

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)



## What it is used for

Combining speaker turns into talk time, removing one speaker's turns, or merging short gaps.

## Limits

- All inputs must be on one clock.

## Choosing a backend

The execution profile picks the backend: by default the first listed that serves the model.

| Backend | Pick it when | Runs in | Devices | GPU memory | Commercial use |
|---|---|---|---|---|---|
| `numpy` | The only backend: plain signal processing, no model. | this Python | cpu | - | yes |

This task loads no model.

## Example

```python
import senselab as sl

result = sl.signal.spans(spans, op='union')  # spans: values an earlier call returned
spans = result.outputs["spans"]
```

## API details

Combine, join or filter intervals on one clock, in integer nanoseconds.

`union`, `intersect` and `subtract` treat each input as the set of times it covers: an empty interval covers
nothing, and the result is in normal form, its intervals sorted and neither overlapping nor touching. `subtract`
removes every input after the first from the first. `merge_gaps` joins intervals apart by at most `gap_s` and keeps
empty ones as points. Each result interval carries the label of the first interval of the first input that
contributed to it, or `label` when given, and no value columns; `min_duration` keeps whole rows with their labels
and values. A gap and a duration are compared exactly. The result is on the inputs' clock at their coarsest
`time_step_ns`; inputs on other clocks are refused, and `merge_gaps` and `min_duration` take one input.

`senselab.signal.spans(...)` runs the task once. `senselab.signal.Spans(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.spans", "inputs": {"spans": "<object>"}, "params": {"op": "union"}, "model": null, "backend_params": {}}`.

Inputs:

| Port | Type | Given as |
|---|---|---|
| `spans` | `list[Intervals]` | a JSON value |

Params. Params of `signal.spans`: the `op`, and for `merge_gaps` the `gap_s`, for `min_duration` the `duration_s`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `op` | `"union"` or `"intersect"` or `"subtract"` or `"merge_gaps"` or `"min_duration"` | required | `union`, `intersect` and `subtract` (the first input less the others) combine the inputs as sets; `merge_gaps` joins intervals apart by at most `gap_s`; `min_duration` keeps those lasting at least `duration_s`. |
| `gap_s` | number (minimum 0) or null | `null` | The widest gap `merge_gaps` closes, in seconds; 0 joins intervals that touch or overlap. |
| `duration_s` | number (minimum 0) or null | `null` | The shortest interval `min_duration` keeps, in seconds. |
| `label` | string or null | `null` | The label of every result row of `union`, `intersect`, `subtract` and `merge_gaps`; with none, the label of the first interval that contributed. `min_duration` keeps its rows' labels and refuses it. |

Backends in detail:

| Backend | Version | Code licence | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

Machine-readable: [signal.spans.json](signal.spans.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
