# `signal.mix`

The sum in one channel, on the timeline of the first input. `gains` go by the position of an input in the list. In a pipeline over the records of each person (`over="person"`), the inputs are in the order of the record ids sorted as text, not in that of the dataset: `take1`, `take10`, `take2`. Name them `take01`, `take02`, `take10` to have them in the order of the takes. For each `group, _` of `results.groups["person"]`, `group.records[position]` is the record at a position of that person's list.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Adding noise to a clean voice at a level you choose, to test how well a tool copes with it.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-mix)

</div>

## What you get

### `mixed` (RegularSeries)

- **Units:** The series' own units, as the input.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.mix(series)  # series: values an earlier call returned
mixed = result.outputs["mixed"]
```

## Limits and accuracy

- A sum of sound can be above full scale. It is kept as it is: `signal.qc` gives the share of such samples, and `write_audio` refuses to write them until you say how.
- `gains` are factors, not a signal-to-noise ratio, which also depends on how loud each input is.
- The first samples are taken as one instant. Inputs whose absolute starts are known and more than half a sample apart are refused: cut them to one start with `signal.crop`, or give them without a start. A file has no known start, nor has a clip of one.
- Inputs of other rates or lengths are refused: use `signal.resample`, and `signal.crop` or `signal.pad`.
- An input of several channels is refused: use `signal.channels` first.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Regularly sampled series, each times its gain, summed into one channel, for example a voice and a noise.

The result has the class, rate and clock of the first series and one channel named `mix`, whose `reference` names
the channels summed by their position in the list: `mix(0:ch0,1:ch0)`. The sum is in float64 and the result
float32. It is never scaled down or cut off, so sound can be above full scale. Sample 0 of every series is taken
as one instant. Series at other rates, of other lengths, or whose known absolute starts are more than half a
sample apart are refused, as are series of several channels or of another type or other units than the first.

`senselab.signal.mix(...)` runs the task once. `senselab.signal.Mix(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `list[RegularSeries]` | The sounds or other evenly sampled series to add up, of one channel each. Give a list of Accelerometry, Audio or RegularRecording, at least one. |

### Settings

Params of `signal.mix`: the `gains`, one for each series.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `gains` | array of number or null | `null` | The factor each series is multiplied by before the sum, one for each in the order of the list. 0.5 is 6 dB lower, and a negative factor turns the sign. None is 1 for each. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["series", "series"], "property": "start"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.mix.json](signal.mix.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
