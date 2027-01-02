# `labels.check_rules`

True when any rule fires, False when none does.

**Helps answer:** [How good is the recording?](../questions/recording-quality/index.html)

**Used for:** Deciding whether a pipeline takes a step, such as asking a person to look at a recording: `answer` can be the gate of a `route`. The rules stand in one place, where you read and change them.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-labels-check-rules)

</div>

## What you get

### `answer` (bool)

True when any rule fires, False when none does.

- **Units:** A boolean.
- **Time resolution:** One value per call.

### `evidence` (Intervals)

Which rules fired, and what each read. A row's label is the whole rule, such as `loud: mean of frames.level > 0.5 [dB]`; `value` is what it read, `threshold` what that was compared with, `fired` and `missing` are 1 or 0, and `missing_count` is how many readings were left out.

- **Units:** `value` and `threshold` in the unit in brackets in the row's label, `s` for durations and none for a `count`; the others have none.
- **Time resolution:** One row per rule, on no recording's clock.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

pipeline = sl.Pipeline("needs_a_person")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
quality = pipeline.add(sl.signal.Qc(measures=("clipped_fraction",), window_s=1.0), series=audio)
turns = pipeline.add(sl.audio.Diarize(), audio=audio)

# The thresholds are made up: choose yours on recordings you have listened to.
rules = (
    {
        "reason": "clipped",
        "measure": "quality",
        "column": "ch0.clipped_fraction",
        "statistic": "max",
        "op": ">",
        "value": 0.01,
        "unit": "1",
        "if_missing": True,
    },
    {
        "reason": "no-speech",
        "measure": "turns",
        "column": None,  # the turns themselves, not a value they carry
        "statistic": "count",
        "op": "==",
        "value": 0,
        "if_missing": True,
    },
)
check = sl.labels.CheckRules(names=("quality", "turns"), rules=rules)
checked = pipeline.add(check, measures=[quality.out.measures, turns.out.turns])
pipeline.output(answer=checked.out.answer, evidence=checked.out.evidence)
results = sl.run(pipeline, sl.Dataset.from_records([{"id": "rec", "inputs": {"audio": "rec.wav"}}]))
print(results.table("evidence"))
```

## Limits and accuracy

- A `Metric`, such as `metrics.wer` gives, is not taken: write its value as one row of an `Intervals`.
- A missing measure, an empty one, or a column in which nothing was measured has no value, and `if_missing` says whether the rule fires. The exception is `count` over a measure that is there, which reads 0.
- In a dB column a reading without power, as in digital silence, is left out of every statistic, `min` too. `missing_count` says how many were, so a recording that is mostly silent is judged on the rest.
- A rule in another unit than its column is refused. Two measures that share a column name and a unit, given in another order than `names`, are not noticed.
- Readings are finite or missing: an `Intervals` holds no infinite value.
- A column that a measure does not carry is an error, also in a measure with no rows; so is a rule on the spans of a measure without times, such as a single value.
- Comparisons are exact, with no tolerance.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Apply written rules to measures and answer yes or no, with the evidence for each rule.

`measures` are `Intervals`, one per entry of `names`, in order. `answer` is true when any rule fires. A rule reads
one statistic of a column, over the readings that `signal.summarize` reads: a missing one (NaN) is left out, and so
is one of a `dB` or `dBFS` column at the floor, which had no power. With no `column` it reads the spans: their
`count`, or their durations in seconds. When its measure is `Absent`, or no reading is left, a rule fires as its
`if_missing` says; a `count` over a measure that is there is always a value, then 0. A column that a measure does
not carry is refused, and so are a rule in another unit than its column and the spans of a measure on the `untimed`
clock, which has none.

`evidence` has one row per rule, in rule order, on the `untimed` clock, labeled with the whole rule, such as
`loud: mean of frames.level > 0.5 [dB]`. Its columns are `value` (NaN when not measured) and `threshold`, both in
the unit the label gives, whether the rule `fired`, whether its value was `missing`, and `missing_count`, how many
readings were left out.

`senselab.labels.check_rules(...)` runs the task once. `senselab.labels.CheckRules(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `measures` | `list[Intervals]` | The measurements to judge, one set per entry of `names`, in that order. Give a list of Intervals, at least one. |

### Settings

Params of `labels.check_rules`: `names`, one for each measure in order, and the `rules` to apply.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `names` | array of string | required | One name for each measure in `measures`, in order. |
| `rules` | array of Rule | required | The rules to apply; `answer` is true when any one fires. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[labels.check_rules.json](labels.check_rules.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
