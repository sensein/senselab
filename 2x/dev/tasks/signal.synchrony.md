# `signal.synchrony`

The Pearson correlation of `first` with `second` at each lag, over the whole series or in windows, with the mean `|r|` of circular shifts of `second` and the share of them that reach `|r|`. A positive lag means `second` leads `first`: a pattern appearing 3 samples earlier in `second` peaks at lag +3.

**Helps answer:** [How does the voice sound: pitch, loudness, voice quality, breathiness?](../questions/how-the-voice-sounds/index.html), [What emotion or affect is expressed?](../questions/emotion-and-affect/index.html)

**Used for:** How far two speakers' level or movement move together, and by how much one leads the other: read `r` by `lag_s`, against `surrogate_abs_r` and `surrogate_p`, which is not corrected for picking the best lag.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-synchrony)

</div>

## What you get

### `synchrony` (Intervals)

- **Units:** `s` for `lag_s`, `1` for the rest: `lag_samples`, `r`, `surrogate_abs_r`, `surrogate_p`, `surrogates`, `pairs`, and `seed`.
- **Time resolution:** One row per window and per lag from `-max_lag_s` to `max_lag_s`.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

## Example

```python
import numpy
from huggingface_hub import hf_hub_download
from senselab_core.kernel.signals import RegularGroup

import senselab as sl

# A public recording of one speaker, at the pinned commit of the example data.
audio = hf_hub_download(
    "sensein/senselab-examples",
    "audio/read_speech.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
level = sl.signal.envelope(audio, method="rms", smooth_s=0.05).outputs["envelope"]
level = sl.signal.resample(level, target_rate=100).outputs["series"]
# The same level 0.3 s (30 samples) earlier, so the second series leads the first by 0.3 s.
values = numpy.roll(level.group.data, -30, axis=1)
earlier = RegularGroup(channels=level.channels, sampling_rate=level.sampling_rate, data=values)

found = sl.signal.synchrony(level, earlier, max_lag_s=1.0).outputs["synchrony"]
r = found.values[:, found.value_names.index("r")]
print(found.values[numpy.nanargmax(r), found.value_names.index("lag_s")])  # 0.3
```

## Limits and accuracy

- It measures numbers only: no age, language or speaker model, and it runs on the host CPU.
- `surrogate_p` is of one lag: the largest `r` of many lags or windows is often under 0.05 by chance.
- A lag with fewer than 3 pairs or a constant stretch has no value: `r` is NaN, never 0.
- Drift is not handled: two series that both rise have a high `r` and a low `surrogate_p` with no link. Remove slow changes first with `signal.filter` (`detrend` or `highpass`).
- A series with gaps, such as a pitch where unvoiced, is refused: handle the gaps first.
- `n` samples have at most `n - 1` shifts, so `surrogate_p` is never under `1/n`; `surrogates` is the number used.
- Different rates or clocks are refused; `signal.resample` brings rates together.
- A pattern that repeats itself peaks at every repeat of its period.
- The baseline shifts `second` in a circle, joining its end to its start.
- Time grows with the length times the number of shifts: give a level or a movement, not sound at its rate.
- With `window_s`, a last stretch shorter than a window is left out.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain signal processing, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

The correlation of `first` with `second` at each lag, over the whole series or in windows.

A positive lag means `second` leads `first`: at lag `k`, `first[i + k]` is paired with `second[i]`, so a pattern
that appears 3 samples earlier in `second` gives its highest correlation at lag +3, and one that appears later
gives it at a negative lag. `synchrony` has one row per window and per lag from `-max_lag_s` to `max_lag_s`,
labeled by its window, with `lag_s`, `lag_samples`, the Pearson correlation `r` over the pairs at that lag, their
number `pairs`, the `seed`, and three numbers against chance: `second` is shifted in a circle by `n_surrogates`
different amounts, drawn from `seed`; `surrogate_abs_r` is the mean `|r|` of the shifts, `surrogate_p` the share
of them, with the observed one counted, that reach the observed `|r|`, and `surrogates` the number of shifts both
are of. A window of `n` samples has only `n - 1` shifts, all used when `n_surrogates` is larger, so `surrogate_p`
is never under `1/n`. The tool gives no yes or no on whether the series move together.

Drift is not handled: two series that both rise or fall have a high `|r|` and a low `surrogate_p` with no link
between them. Remove slow changes first, with `signal.filter` (`detrend` or `highpass`).

Each `surrogate_p` is of its own lag: it is not corrected for how many lags or windows you read. A lag with fewer
than 3 pairs, or with either paired stretch constant, has no value: `r`, `surrogate_abs_r` and `surrogate_p` are
NaN, never 0. Only the length both series have is used. The series need one channel and one rate, on one clock;
`signal.channels` takes several channels down to one, `signal.resample` brings rates together. Sample 0 of a
series without a clock is taken as the other's sample 0. Both series are held in memory, and the time grows with
their length times the number of shifts, so give a track, such as a level or a movement, not sound at its sampling
rate. Missing values are refused: handle the gaps of a track, such as the unvoiced stretches of a pitch, first.

`senselab.signal.synchrony(...)` runs the task once. `senselab.signal.Synchrony(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "signal.synchrony", "inputs": {"first": "<path>", "second": "<path>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `first` | `RegularSeries` | A one-channel measured track, such as a level or a movement, on the clock the other is on. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |
| `second` | `RegularSeries` | The other one-channel measured track, at the same rate and on the same clock. Give a path to a local file, read when the call runs, or the Accelerometry, Audio or RegularRecording object. |

### Settings

Params of `signal.synchrony`: the `max_lag_s` searched, the `window_s` of each row block, and the shifts.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `max_lag_s` | number (exclusiveMinimum 0) | `1.0` | The largest lag, either way, searched, in seconds. |
| `window_s` | number (exclusiveMinimum 0) or null | `null` | The length of each window, in seconds; None takes the whole series as one window. Windows tile from the start and a shorter last stretch is left out. |
| `n_surrogates` | integer (minimum 0) | `1000` | The most circular shifts of `second` per lag, each used once; 0 gives no baseline. |
| `seed` | integer (minimum 0, maximum 9007199254740992) | `0` | The seed of the circular shifts. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["first", "second"], "property": "clock_id"}`

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.synchrony.json](signal.synchrony.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.
