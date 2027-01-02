# `signal.track_movement`

How a track, such as a pitch or a level, moves within each span: the largest `rise` from a value to a later one, the largest `fall`, the `largest_step` from one reading to the next, and the `median`, `lowest`, and `highest` value.

**Helps answer:** [How does the voice sound: pitch, loudness, voice quality, breathiness?](../questions/how-the-voice-sounds/index.html)

**Used for:** How a sung or held note goes: how far a glide moves and in which direction, how steady a hold is, and how much of it is voiced. The example finds the holds and the breaks from the level, so a rough or breathy voice is part of them. It also fits a level or a movement sensor.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-track-movement)

</div>

## What you get

### `movement` (Intervals)

How a track, such as a pitch or a level, moves within each span: the largest `rise` from a value to a later one, the largest `fall`, the `largest_step` from one reading to the next, and the `median`, `lowest`, and `highest` value.

- **Units:** The track's units; with `scale='semitones'`, semitones for `rise`, `fall`, and `largest_step`. NaN in a span without a reading.
- **Time resolution:** One row per span, in the order and with the labels of `spans`.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

### `readings` (Intervals)

What the movement rests on: `measured`, the share of the track's times in the span that have a reading, and with `max_step` also `jumps`, the number of steps over it.

- **Units:** `1` for both: a share from 0 to 1, NaN when the track has no time in the span; and a count, NaN in a span without a reading.
- **Time resolution:** One row per span, as `movement`.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import senselab as sl

note = sl.Pipeline("held_note")
audio = note.input("audio", "Audio")  # one channel at 16 kHz
# Holds: the level is 10 dB over the quietest moment. Falls of up to 0.25 s are no break.
band = note.add(sl.signal.Filter(kind="bandpass", cutoff_hz=[80.0, 4000.0]), series=audio)
level = note.add(sl.signal.Envelope(method="rms", smooth_s=0.04, units="dbfs"), series=band.out.filtered)
quiet = {"relative": True, "floor_percentile": 0.0}
holds = note.add(sl.signal.Activity(on_level=10.0, min_gap_s=0.25, **quiet), series=level.out.envelope)
whole = note.add(sl.signal.Spans(op="merge_gaps", gap_s=2.0), id="whole", spans=[holds.out.spans])
breaks = note.add(sl.signal.Spans(op="subtract"), id="breaks", spans=[whole.out.spans, holds.out.spans])
# The pitch within each hold.
pitch = note.add(sl.audio.VoiceFeatures(output="track", features=["f0_hz"]), audio=audio)
moves = note.add(
    sl.signal.TrackMovement(channel="f0_hz", scale="semitones", smooth_s=0.05),
    track=pitch.out.tracks,
    spans=holds.out.spans,
)
note.output(holds=holds.out.spans, breaks=breaks.out.spans, movement=moves.out.movement, readings=moves.out.readings)

batch = sl.Pipeline("held_notes")
each = batch.add(note, audio=batch.map(batch.input("audio", "list[Audio]")))
batch.output(holds=each.out.holds, breaks=each.out.breaks, movement=each.out.movement, readings=each.out.readings)
results = sl.run(batch, sl.Dataset.from_records([{"id": "rec", "inputs": {"audio": "rec.wav"}}]))
print(results.outputs("movement")["rec"])
```

## Limits and accuracy

- The sound itself is refused: give its level, from `signal.envelope`.
- It says how a track moves, not whether that is good or what was meant: a held note and a failed glide can read the same.
- `rise` and `fall` follow the order in time, so they are not the highest less the lowest value. Vibrato rises and falls by its width, however many waves there are.
- A movement across a gap counts, as when a voice breaks off low and goes on high: the readings on both sides follow one another. To leave gaps out, give each stretch between them as a span of its own.
- A pitch tracker can jump by an octave, and that counts as movement: look for a `largest_step` near 12 semitones. `max_step` leaves such steps out and counts them, but also a real leap of the voice, and a step across a gap. A tracker that is an octave off throughout does not show.
- With `max_step`, movements add up across a step that is left out. A voice that sinks by 7 semitones, jumps back up, and sinks again has a `fall` of 14, so `rise` and `fall` can be more than `highest` less `lowest`.
- The example compares the level with the quietest moment, so a note that fills the recording has no hold.
- Without `smooth_s` one wrong reading is a rise and a fall. With it, turns shorter than about half of it are lost, so keep it well under a wave of vibrato, about 0.2 s.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

How far one channel of a track moves up and down within each span, and between which values.

Both outputs have the rows of `spans`, with their times and labels. A reading belongs to a span when its time is
in `[start, end)`. A NaN, and a `dB` or `dBFS` value at `FLOOR_DBFS`, is no reading, and the readings on both sides
of a gap follow one another.

`movement` has `median`, `lowest`, and `highest` in the track's units, and in the unit of `scale` `rise`, the
largest movement from a reading up to a later one, `fall`, the largest down to a later one, and `largest_step`, the
largest from one reading to the next, whichever way. All are of the smoothed readings when `smooth_s` is given, and
NaN in a span without a reading. With `max_step`, a step over it is left out and the movements on both sides of it
add up, so `rise` and `fall` can be more than `highest` less `lowest`. `readings` says what they rest on:
`measured`, the share of the track's times in the span that have a reading (NaN when it holds no time), and with
`max_step` also `jumps`, the steps over it.

The sound itself (`Audio`) is refused: `signal.envelope` gives its level, and `audio.voice_features` its pitch.

`senselab.signal.track_movement(...)` runs the task once. `senselab.signal.TrackMovement(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.track_movement", "inputs": {"track": "<object>", "spans": "<object>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `track` | `Recording` | The track to measure, such as a pitch or a level; a missing reading is NaN. Give the Recording object as its format schema gives it; a string is not read as a path. |
| `spans` | `Intervals` | The spans to measure it in, such as words or turns. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of `signal.track_movement`: the `channel`, the `scale` of a movement, `smooth_s`, and `max_step`.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `channel` | string or null | `null` | The name of the channel measured; None: the only one. |
| `scale` | `"linear"` or `"semitones"` | `"linear"` | `linear`: a movement is a difference, in the track's units; `semitones`: 12 log2 of a ratio, for a track in Hz. |
| `smooth_s` | number (exclusiveMinimum 0) or null | `null` | Window in seconds of a running median over the readings of a span, centered on each; None: no smoothing. It takes out errors shorter than half of it, and movements that are as short. |
| `max_step` | number (exclusiveMinimum 0) or null | `null` | A step from one reading to the next over this, in the unit of `scale`, is counted in `jumps` and left out of `rise` and `fall`, also when it goes across a gap; the movements before and after it add up. None: no step is left out. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["track", "spans"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.track_movement.json](signal.track_movement.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
