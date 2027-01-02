# `signal.stack`

One series with every channel of every input. A channel is named by the position of its input in the list and its own name: `1:ch0` is `ch0` of the second. In a pipeline over the records of each person (`over="person"`), the inputs are in the order of the record ids sorted as text, not in that of the dataset: `take1`, `take10`, `take2`. Name them `take01`, `take02`, `take10` to have them in the order of the takes. For each `group, _` of `results.groups["person"]`, `group.records[position]` is the record at a position of that person's list.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html)

**Used for:** Making one recording of several devices, such as one microphone for each speaker.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-stack)

</div>

## What you get

### `stacked` (RegularSeries)

- **Units:** The series' own units, as the input.
- **Time resolution:** Sample by sample.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
import senselab as sl

result = sl.signal.stack(series)  # series: values an earlier call returned
stacked = result.outputs["stacked"]
```

## Limits and accuracy

- The first samples are taken as one instant. Inputs whose absolute starts are known and more than half a sample apart are refused: cut them to one start with `signal.crop`, or give them without a start. A file has no known start, nor has a clip of one.
- Two devices rarely start or run exactly together, and without known starts nothing is refused; `signal.synchronize` measures by how much.
- Inputs of other rates or lengths are refused: use `signal.resample`, and `signal.crop` or `signal.pad`.
- The three axes of two accelerometers cannot be stacked: an accelerometer has one or three channels.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Regularly sampled series as the channels of one series, for example one microphone for each speaker.

The result has the class, rate and clock of the first series, and all channels of all series in list order. A
channel is named `<position>:<name>`: `1:ch0` is the channel `ch0` of the second series of the list. It keeps its
type and units. Sample 0 of every series is taken as one instant. Series at other rates, of other lengths, or
whose known absolute starts are more than half a sample apart are refused, as is a result that the class of the
first series cannot hold, such as six channels of `Accelerometry`. The samples are float32.

`senselab.signal.stack(...)` runs the task once. `senselab.signal.Stack(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `list[RegularSeries]` | The sounds or other evenly sampled series that were recorded together, in the order wanted. Give a list of Accelerometry, Audio or RegularRecording, at least one. |

### Settings

Params of `signal.stack`: none; the order of `series` is the order of the channels.

No params.

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["series", "series"], "property": "start"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.stack.json](signal.stack.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
