# `signal.background_level`

The quietest stretch of each channel of a level track: where it is, its mean level, and how long it is (0 when no stretch could be measured).

**Helps answer:** [How good is the recording?](../questions/recording-quality/index.html), [How is the speech produced: rate, pauses, articulation?](../questions/speech-rate-and-pauses/index.html)

**Used for:** How noisy a recording is when nothing happens, and a level to find sound above: give `signal.activity` an `on_level` some decibels higher.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-background-level)

</div>

## What you get

### `background` (Intervals)

- **Units:** The track's units for `level`, NaN where not measured; `s` for `measured_s`.
- **Time resolution:** One row per channel, labeled by its index.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

level = sl.signal.envelope("rec.wav", method="rms", smooth_s=0.05, units="dbfs").outputs["envelope"]
background = sl.signal.background_level(level, window_s=0.5).outputs["background"]
print(background)

# Outside speech: with the spans of its turns left out.
turns = sl.audio.diarize("rec.wav").outputs["turns"]
print(sl.signal.background_level(level, turns, window_s=0.5).outputs["background"])

# The background of each pause, and the lowest of them in each channel.
one = sl.Pipeline("background_of_pauses")
audio = one.input("audio", "Audio")
level = one.add(sl.signal.Envelope(method="rms", smooth_s=0.05, units="dbfs"), series=audio)
whole = one.add(sl.signal.Windows(length_s=86400.0), series=audio)  # longer than a recording: one window
turns = one.add(sl.audio.Diarize(), audio=audio)
pauses = one.add(sl.signal.Spans(op="subtract"), spans=[whole.out.windows, turns.out.turns])
cut = one.add(sl.signal.Crop(), series=level.out.envelope, spans=pauses.out.spans)
found = one.add(sl.signal.BackgroundLevel(window_s=0.5), series=one.map(cut.out.clips))
placed = one.add(sl.signal.Place(), elements=one.gather(found.out.background), spans=cut.out.extents)
lowest = one.add(sl.signal.Summarize(stats=["min", "count"], over="label"), measures=placed.out.placed)
one.output(by_pause=placed.out.placed, lowest=lowest.out.summary)

batch = sl.Pipeline("background_of_recordings")
each = batch.add(one, audio=batch.map(batch.input("audio", "list[Audio]")))
batch.output(by_pause=each.out.by_pause, lowest=each.out.lowest)
results = sl.run(batch, sl.Dataset.from_records([{"id": "rec", "inputs": {"audio": "rec.wav"}}]))
print(results.outputs("lowest")["rec"])  # a count of 0: no pause was long enough, and min is NaN
```

## Limits and accuracy

- The sound itself is refused: give its level, from `signal.envelope`.
- With no pause as long as `window_s`, it is the level of the quietest speech, not of the background.
- `level` is a mean of decibels, which is at or below the level of the mean power.
- Digital silence is left out only where the track reads the lowest level. Measure the level with `rms`: a `hilbert` envelope reads other low levels there, and they would be taken for the background.
- On a linear track digital silence reads 0.0 and does count as background.
- `signal.summarize` gives the lowest pause with `min`: NaN, with a `count` of 0, when no pause was as long as `window_s`.
- The `rms` level falls within `smooth_s` of digital silence, so keep `smooth_s` well below `window_s`.
- Full-scale dB depends on recording gain; it is not sound pressure level.
- It is one level for the whole recording. Where the noise changes on the way, take `signal.above_background`, which follows it.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

How loud a recording is when nothing happens: the quietest stretch of `window_s` in each channel of its level.

The input is a level track, such as `signal.envelope` with `rms` and `dbfs` gives, so the caller chooses how the
level is measured. The result has a row per channel, labeled by its index: the stretch, for listening to it, its
mean `level` in the track's units, and `measured_s`, its length. The mean of a track in decibels is a mean of
decibels, which is at or below the level of the mean power. Of equally quiet stretches the first is taken.

A `dB` or `dBFS` sample at `FLOOR_DBFS` has no level, and no stretch holds one. On a linear
track digital silence reads 0.0 and does count as background. A channel without a stretch, as in digital silence or
a track shorter than `window_s`, has a `level` of NaN, a `measured_s` of 0 and the whole track as its row. Channels
in several units are refused.
The sound itself (`Audio`) is refused: `signal.envelope` gives its level.

With `leave_out`, spans on the track's clock such as those of speech, no stretch holds a sample inside one of them.
For the background of each pause, cut the level at the pauses with `signal.crop`, measure each clip, and put the
rows back with `signal.place`.

`senselab.signal.background_level(...)` runs the task once. `senselab.signal.BackgroundLevel(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.background_level", "inputs": {"series": "<path>"}, "params": {"window_s": 0.5}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | A level track, such as `signal.envelope` gives with `rms` and `dbfs`. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |
| `leave_out` | `Intervals` | May be left out. Without it, the whole track is searched. Spans to stay out of, such as those of speech. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.background_level`: `window_s`, the length of the stretch.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `window_s` | number (exclusiveMinimum 0) | required | Length of the stretch in seconds, to the nearest sample and at least one: shorter than the pauses of the recording, and long enough that one quiet moment is not taken for the background. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["series", "leave_out"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.background_level.json](signal.background_level.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
