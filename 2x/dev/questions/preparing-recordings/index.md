# How do I prepare, cut and combine recordings for analysis?

Resampling, channel mixing, filtering, unit conversion, windows and cuts, putting results back on the original timeline, summaries per label, clock synchronization, gap filling and peak detection.

## Tasks

| Task | What it gives |
|---|---|
| [`signal.resample`](../../tasks/signal.resample.html) | The series at a new sampling rate. |
| [`signal.pad`](../../tasks/signal.pad.html) | The series with zeros added at one end, so that it lasts `length_s`. |
| [`signal.concatenate`](../../tasks/signal.concatenate.html) | The series one after another, on a new timeline from zero. |
| [`signal.stack`](../../tasks/signal.stack.html) | One series with every channel of every input. |
| [`signal.mix`](../../tasks/signal.mix.html) | The sum in one channel, on the timeline of the first input. |
| [`signal.channels`](../../tasks/signal.channels.html) | One channel mixed from several (mean or vector magnitude), or re-referenced channels. |
| [`signal.mask_by_label`](../../tasks/signal.mask_by_label.html) | One channel per label: the signal inside that label's spans, silence outside. |
| [`signal.filter`](../../tasks/signal.filter.html) | The series filtered (low-pass, high-pass, band-pass, notch or detrend) without shifting it in time. |
| [`signal.rescale`](../../tasks/signal.rescale.html) | The series converted to other units of the same kind. |
| [`signal.crop`](../../tasks/signal.crop.html) | One piece of the recording or video per interval, each on its own timeline from zero. |
| [`signal.place`](../../tasks/signal.place.html) | Results computed on clips, joined back on the original recording's timeline. |
| [`signal.windows`](../../tasks/signal.windows.html) | Fixed-length windows across a recording or video. |
| [`signal.segment`](../../tasks/signal.segment.html) | Pieces of at most `max_s`, covering the series in order. |
| [`signal.select_rows`](../../tasks/signal.select_rows.html) | The rows that fulfill the rule, whole and in their order, with all their columns. |
| [`signal.not_requested`](../../tasks/signal.not_requested.html) | Nothing: the value is absent, with the cause `not-requested`. |
| [`signal.spans`](../../tasks/signal.spans.html) | Intervals combined (union, intersection, subtraction), gaps merged or short ones dropped. |
| [`signal.summarize`](../../tasks/signal.summarize.html) | Statistics (mean, median, min, max, standard deviation, ...) of each measure, over all rows, per label, such as per speaker, or per value of a column, such as per person's track. |
| [`signal.changes`](../../tasks/signal.changes.html) | Where a value column differs from the row before, labeled by the column, with the values `before` and `after`. |
| [`signal.synchronize`](../../tasks/signal.synchronize.html) | The offset and drift between two recordings of the same event, with its uncertainty. |
| [`signal.impute`](../../tasks/signal.impute.html) | The series with short gaps filled. |
| [`signal.regularize`](../../tasks/signal.regularize.html) | An irregularly timed recording interpolated onto a regular grid. |
| [`signal.detect_peaks`](../../tasks/signal.detect_peaks.html) | The peaks of a signal, such as heartbeats in ECG or steps in accelerometry. |
| [`signal.event_rhythm`](../../tasks/signal.event_rhythm.html) | The interval between the starts of two events in time order. |
| [`audio.augment`](../../tasks/audio.augment.html) | The recording with one change, named by `transform`, at its rate and length. |
| [`audio.reverberate`](../../tasks/audio.reverberate.html) | Each channel convolved with the impulse response, longer by the response's length less one sample. |
| [`video.tiles`](../../tasks/video.tiles.html) | Where each participant's tile is in a recorded video call, where its name label is, and which rule found it. |
| [`audio.normalize_loudness`](../../tasks/audio.normalize_loudness.html) | The audio times one gain, in its rate, length, and clock. |

Also useful here: [`signal.merge_windows`](../../tasks/signal.merge_windows.html), [`video.sample_frames`](../../tasks/video.sample_frames.html).

## Example

_A worked example on a public recording is being prepared._