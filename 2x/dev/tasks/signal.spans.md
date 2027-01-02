# `signal.spans`

Intervals combined (union, intersection, subtraction), gaps merged or short ones dropped.

**Helps answer:** [How do I prepare, cut and combine recordings for analysis?](../questions/preparing-recordings/index.html), [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Combining speaker turns into talk time, removing one speaker's turns, or merging short gaps.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-spans)

</div>

## What you get

### `spans` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the input's clock.
- **Time resolution:** Sample-exact edges.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

pipeline = sl.Pipeline("speech_from_two_sources")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
turns = pipeline.add(sl.audio.Diarize(), audio=audio)
windows = pipeline.add(sl.signal.Windows(length_s=1.0, hop_s=5.0), series=audio)
union = pipeline.add(sl.signal.Spans(op="union", label="kept"), spans=[turns.out.turns, windows.out.windows])
pipeline.output(spans=union.out.spans)
results = sl.run(pipeline, sl.Dataset.from_records([{"id": "rec", "inputs": {"audio": "rec.wav"}}]))

# Talk time by speaker, from the turns of `audio.diarize`, written out here.
# `audio.diarize` gives them from a recording, with the label of each turn its speaker.
import numpy
from senselab_core.kernel.results import Intervals

turns = Intervals(
    start_ns=numpy.array([0, 2_000_000_000, 2_000_000_000, 3_000_000_000, 6_000_000_000], dtype="int64"),
    end_ns=numpy.array([4_000_000_000, 5_000_000_000, 4_000_000_000, 6_000_000_000, 8_000_000_000], dtype="int64"),
    label=numpy.array(["SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_00", "SPEAKER_01"]),
    clock_id="clock:a",
    time_step_ns=1,
)
# Each speaker's union is the time they spoke, with time they held twice counted once in seconds. Turns are
# the input intervals, so a span held twice still counts as two turns. Overlapped time counts for every
# speaker, so a share is of the sum of the speakers' times, not of the time anyone spoke.
speech = {}
unions = {}
for speaker in dict.fromkeys(turns.label.tolist()):
    own = sl.signal.select_rows(turns, labels=[speaker]).outputs["rows"]
    kept = sl.signal.spans([own], op="union").outputs["spans"]
    unions[speaker] = kept
    speech[speaker] = ((kept.end_ns - kept.start_ns).sum() / 1e9, len(own.start_ns))
total = sum(seconds for seconds, _ in speech.values())
share = {speaker: seconds / total for speaker, (seconds, _) in speech.items()}
largest_share = max(share.values())
# Overlapped time is clock time at least two speakers speak: the union of the intersections of each pair.
pairs = []
speakers = list(unions)
for i, first in enumerate(speakers):
    for second in speakers[i + 1:]:
        pairs.append(sl.signal.spans([unions[first], unions[second]], op="intersect").outputs["spans"])
if pairs:
    overlapped = sl.signal.spans(pairs, op="union").outputs["spans"]
    overlapped_s = (overlapped.end_ns - overlapped.start_ns).sum() / 1e9
else:
    overlapped_s = 0.0
print(speech, share, "largest:", largest_share, "overlapped_s:", overlapped_s)
```

## Limits and accuracy

- All inputs must be times of one recording; `signal.place` moves those found in its clips to it.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Combine, join or filter intervals on one clock, in integer nanoseconds.

`union`, `intersect` and `subtract` treat each input as the set of times it covers: an empty interval covers
nothing, and the result is in normal form, its intervals sorted and neither overlapping nor touching. `subtract`
removes every input after the first from the first. `merge_gaps` joins intervals apart by at most `gap_s` and keeps
empty ones as points. Each result interval carries the label of the first interval of the first input that
contributed to it, or `label` when given, and no value columns; `min_duration` keeps whole rows with their labels
and values. A gap and a duration are compared exactly. The result is on the inputs' clock at their coarsest
`time_step_ns`, and `merge_gaps` and `min_duration` take one input.

Spans of one recording are on one clock, whether found on it or on a track derived from it. Spans of two recordings,
or of a clip and the recording it was cut from, are refused; `signal.place` moves a clip's spans to its recording.
Two clips of the same samples whose start is not known count as one clip, and their spans are combined.

`senselab.signal.spans(...)` runs the task once. `senselab.signal.Spans(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `spans` | `list[Intervals]` | The sets of intervals to combine, all on one clock. Give a list of Intervals, at least one. |

### Settings

Params of `signal.spans`: the `op`, and for `merge_gaps` the `gap_s`, for `min_duration` the `duration_s`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `op` | `"union"` or `"intersect"` or `"subtract"` or `"merge_gaps"` or `"min_duration"` | required | `union`, `intersect` and `subtract` (the first input less the others) combine the inputs as sets; `merge_gaps` joins intervals apart by at most `gap_s`; `min_duration` keeps those lasting at least `duration_s`. |
| `gap_s` | number (minimum 0) or null | `null` | The widest gap `merge_gaps` closes, in seconds; 0 joins intervals that touch or overlap. |
| `duration_s` | number (minimum 0) or null | `null` | The shortest interval `min_duration` keeps, in seconds. |
| `label` | string or null | `null` | The label of every result row of `union`, `intersect`, `subtract` and `merge_gaps`; with none, the label of the first interval that contributed. `min_duration` keeps its rows' labels and refuses it. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["spans", "spans"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.spans.json](signal.spans.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
