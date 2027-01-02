# `signal.above_background`

How far each sample of a track, such as a level, is above the background around it: the percentile you name of the track within the window you name.

**Helps answer:** [How good is the recording?](../questions/recording-quality/index.html)

**Used for:** How far a sound stands out where the noise changes: give `above` and the spans of the sounds to `signal.track_movement` and read `highest`, or let `signal.activity` find what is some decibels above it. The example measures each sound this way. It also finds short knocks and clicks, but only in quiet recordings without speech: it found 9 in 21 s of conversation without any knock, and 257 in 132 s of a rocket launch.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-above-background)

</div>

## What you get

### `above` (RegularSeries)

- **Units:** `dB` for a level in `dBFS`; else the track's units. A level track stays at its lowest level (about -138.5), which other tools take for no level, where the sound is digital silence.
- **Time resolution:** The rate, length, and channels of the track.
- **Stored as:** `timestamps_ns` (ns), `mtime_ns` (ns), `absolute_start_ns` (ns)

## Example

```python
import senselab as sl

one = sl.Pipeline("what_stands_out")
audio = one.input("audio", "Audio")  # one channel at 16 kHz
whole = one.add(sl.signal.Windows(length_s=86400.0), series=audio)  # longer than a recording: one window

# Sounds that fill less than half of the 4 s around them, and how far each is above the background between them.
voice = one.add(sl.signal.Filter(kind="bandpass", cutoff_hz=[150.0, 7500.0]), series=audio)
level = one.add(sl.signal.Envelope(method="rms", smooth_s=0.04, units="dbfs"), series=voice.out.filtered)
first = one.add(
    sl.signal.AboveBackground(window_s=4.0, percentile=50.0), series=level.out.envelope, within=whole.out.windows
)
sounds = one.add(sl.signal.Activity(on_level=10.0), series=first.out.above)
between = one.add(sl.signal.Spans(op="subtract"), spans=[whole.out.windows, sounds.out.spans])
above = one.add(
    sl.signal.AboveBackground(window_s=4.0, percentile=20.0), series=level.out.envelope, within=between.out.spans
)
heights = one.add(sl.signal.TrackMovement(), track=above.out.above, spans=sounds.out.spans)

# Knocks and clicks: 15 dB above the half second around them, risen within 0.01 s, and over in less than 0.1 s. For
# quiet recordings without speech only: it finds 9 such bursts in 21 s of conversation without a knock, and 257 in
# 132 s of a rocket launch.
high = one.add(sl.signal.Filter(kind="highpass", cutoff_hz=[1000.0]), series=audio)
fast = one.add(sl.signal.Envelope(method="rms", smooth_s=0.002, units="dbfs"), series=high.out.filtered)
sharp = one.add(
    sl.signal.AboveBackground(window_s=0.5, percentile=50.0), series=fast.out.envelope, within=whole.out.windows
)
bursts = one.add(sl.signal.Activity(on_level=15.0, off_level=6.0, min_gap_s=0.03), series=sharp.out.above)
sudden = one.add(sl.signal.SelectRows(column="rise_s", op="<=", value=0.01, unit="s"), rows=bursts.out.spans)
longer = one.add(sl.signal.Spans(op="min_duration", duration_s=0.1), spans=[sudden.out.rows])
knocks = one.add(sl.signal.Spans(op="subtract"), spans=[sudden.out.rows, longer.out.spans])
one.output(heights=heights.out.movement, knocks=knocks.out.spans)

batch = sl.Pipeline("what_stands_out_in_recordings")
each = batch.add(one, audio=batch.map(batch.input("audio", "list[Audio]")))
batch.output(heights=each.out.heights, knocks=each.out.knocks)
results = sl.run(batch, sl.Dataset.from_records([{"id": "rec", "inputs": {"audio": "rec.wav"}}]))
print(results.outputs("heights")["rec"])  # `highest` is the height in dB
print(results.outputs("knocks")["rec"])
```

## Limits and accuracy

- The sound itself is refused: give its level, from `signal.envelope`.
- `within` says where the background is read. With `signal.windows` over the whole recording a sound that fills much of the window becomes its own background and seems low. Take the sounds out with `signal.spans`, as in the example, or make the window several times as long as a sound.
- The background may be in one part of the window only. For the highest value of a sound it is read around its highest moment, not on both sides of its span.
- Nothing holds the background up: in a stretch much quieter than the rest, a faint sound stands far out.
- In a sound longer than the window, the background is a straight line between those before and after it. At the start and the end of the track the window is cut short, so the background rests on fewer samples.
- The percentile is taken over about 200 points of the window. On recordings of speech and of knocking it was within 0.6 dB (root mean square) of that over every sample. Where the background jumps it can be several dB off for a moment.
- A level measured with `rms` falls within its `smooth_s` of digital silence, and those low values do count as background.
- The knocks of the example are sounds that stand out, rise within 0.01 s (`rise_s` of `signal.activity`), and are over within 0.1 s. The three limits are settings: knocks on wood took up to 0.016 s to rise, and bursts of speech, such as a `t`, can be as fast. A knock within `min_gap_s` of another sound joins it and can be lost, and so is one that the recording begins in.
- It subtracts, so a pitch track in Hz gives a difference in Hz, not in semitones.
- For one level for the whole recording, take `signal.background_level`.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

A track less its own running background: at each sample, the `percentile` of the track in the window around it.

`above` has the rate, length, channels, and clock of the track, in `dB` for a level in `dBFS` and else in its units.
The background is read inside the spans `within` alone: the whole recording, or what is left of it without the
events whose height is asked for. Where no sample around is inside them, as in an event longer than the window, the
background is between the nearest ones before and after. At the ends of the track the window has only the samples
there are.

A `dB` or `dBFS` sample at `FLOOR_DBFS` has no level: it is in no background and stays at `FLOOR_DBFS`. A channel
with a level but none inside `within` is refused.
The sound itself (`Audio`) is refused: `signal.envelope` gives its level.

A window of more than `WINDOW_POINTS` samples is read at that many of them, at uneven steps, and the background is
found once in each step and is a straight line in between. A span of `within` shorter than a step can be missed.

`senselab.signal.above_background(...)` runs the task once. `senselab.signal.AboveBackground(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.above_background", "inputs": {"series": "<path>", "within": "<object>"}, "params": {"window_s": 4.0, "percentile": 50.0}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `series` | `RegularSeries` | The evenly sampled track to measure, such as a level in dBFS. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |
| `within` | `Intervals` | The spans in which to read the background: the whole recording, or what is left of it without the events. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.above_background`: the `window_s` and the `percentile` of the background.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `window_s` | number (exclusiveMinimum 0) | required | Length in seconds of the window around each sample that its background is taken from: several times the length of what is to stand out, and shorter than the time in which the background changes. |
| `percentile` | number (minimum 0, maximum 100) | required | The percentile of the window that is its background: 50 for sounds that fill well under half of it; a lower one when they fill more. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["series", "within"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.above_background.json](signal.above_background.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
