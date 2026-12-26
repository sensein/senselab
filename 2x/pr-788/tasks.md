# All tasks

Every task senselab declares, by modality and by API name. To start from what you want to know instead, use the
[questions on the home page](index.html#what-do-you-want-to-know-about-a-recording). The same list for machines is
[`tasks.json`](tasks.json).

`signal` tasks work on series of any modality, such as audio or accelerometry. `labels` and `metrics` tasks work
on the outputs of other tasks.

## By modality

### audio

| Task | What it gives |
|---|---|
| [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | What was said: the text, divided into segments and, by default, words, each with its start and end time. Some backends add a per-word confidence. |
| [`audio.align`](tasks/audio.align.html) | The same words, each placed where it is spoken in the audio. |
| [`audio.diarize`](tasks/audio.diarize.html) | Who speaks when: one interval per speaker turn, labelled by an anonymous speaker label. Labels are consistent within a recording, not across recordings. |
| [`audio.embeddings`](tasks/audio.embeddings.html) | A vector that places the recording in the model's space: recordings that sound alike are close. |
| [`audio.classify`](tasks/audio.classify.html) | A score per label of the model, window by window: sound events for AudioSet models, emotion categories for the emotion model. With the default `transformers` activation (softmax) the scores of a window are shares that sum to 1 across labels, so a small score can still rank high; `function_to_apply` selects `sigmoid` (each label from 0 to 1 on its own) or `none` (raw logits). |
| [`audio.speaker_enrollment`](tasks/audio.speaker_enrollment.html) | A vector that places the recording in the model's space: recordings that sound alike are close. |
| [`audio.speaker_similarity`](tasks/audio.speaker_similarity.html) | How alike two voice embeddings are. |
| [`audio.embedding_mean`](tasks/audio.embedding_mean.html) | A vector that places the recording in the model's space: recordings that sound alike are close. |
| [`audio.embedding_centre`](tasks/audio.embedding_centre.html) | A vector that places the recording in the model's space: recordings that sound alike are close. |
| [`audio.enhance`](tasks/audio.enhance.html) | The recording with background noise suppressed. |
| [`audio.scene_quality`](tasks/audio.scene_quality.html) | Frame by frame: the probability that speech is present, the signal-to-noise ratio and the room's clarity (C50, how much reverberation blurs speech). |
| [`audio.voice_features`](tasks/audio.voice_features.html) | Acoustic voice measures over the whole recording: pitch (f0), intensity, jitter, shimmer, harmonics-to-noise ratio, formants, spectral shape; with openSMILE, the 88 eGeMAPS measures, including voiced and unvoiced segment rates and lengths. |
| [`audio.redact`](tasks/audio.redact.html) | The recording with the identifying words silenced or replaced by a tone. |

### video

| Task | What it gives |
|---|---|
| [`video.standardize`](tasks/video.standardize.html) | A copy of the video in one standard format (H.264 and AAC in MP4) that every tool can seek in, with its original timing. |
| [`video.embeddings`](tasks/video.embeddings.html) | A vector that places one video clip in the model's space: clips with similar content and motion are close. |
| [`video.localize_events`](tasks/video.localize_events.html) | When each event of a label set you give occurs in a clip, as a video-language model answers from its frames and sound: one interval per event. |

### text

| Task | What it gives |
|---|---|
| [`text.pii_spans`](tasks/text.pii_spans.html) | The stretches of a text that identify a person (names, places, dates, contact details, ID numbers, organisations, rare conditions), each with its category and a score. |

### multimodal

| Task | What it gives |
|---|---|
| [`multimodal.demux`](tasks/multimodal.demux.html) | The soundtrack of a video. |

### signal

| Task | What it gives |
|---|---|
| [`signal.resample`](tasks/signal.resample.html) | The series at a new sampling rate. |
| [`signal.channels`](tasks/signal.channels.html) | One channel mixed from several (mean or vector magnitude), or re-referenced channels. |
| [`signal.filter`](tasks/signal.filter.html) | The series filtered (low-pass, high-pass, band-pass, notch or detrend) without shifting it in time. |
| [`signal.rescale`](tasks/signal.rescale.html) | The series converted to other units of the same kind. |
| [`signal.crop`](tasks/signal.crop.html) | One piece of the recording or video per interval, each on its own timeline from zero. |
| [`signal.place`](tasks/signal.place.html) | Results computed on clips, joined back on the original recording's timeline. |
| [`signal.merge_windows`](tasks/signal.merge_windows.html) | Intervals or events found in overlapping windows, joined into one result on the whole recording's timeline. Spans of one label that overlap or lie at most `gap_s` apart are chained into one; a chain of events is one event at its first time; a chain shorter than `min_duration_s` is dropped. |
| [`signal.envelope`](tasks/signal.envelope.html) | How loud the signal is over time (Hilbert or RMS envelope), optionally in dB relative to full scale. |
| [`signal.windows`](tasks/signal.windows.html) | Fixed-length windows across a recording or video. |
| [`signal.spectrum`](tasks/signal.spectrum.html) | Spectral measures per window: band power, roll-off, dominant frequency, spectral entropy. |
| [`signal.activity`](tasks/signal.activity.html) | Where a level track (such as an envelope in dB) is above a threshold, with hysteresis, and its peak in each span. |
| [`signal.spans`](tasks/signal.spans.html) | Intervals combined (union, intersection, subtraction), gaps merged or short ones dropped. |
| [`signal.qc`](tasks/signal.qc.html) | Runs where the signal is held at its extreme (clipping). |
| [`signal.summarize`](tasks/signal.summarize.html) | Statistics (mean, median, standard deviation, count, ...) of each measure, over all rows or per label, such as per speaker. |
| [`signal.synchronize`](tasks/signal.synchronize.html) | The offset and drift between two recordings of the same event, with its uncertainty. |
| [`signal.impute`](tasks/signal.impute.html) | The series with short gaps filled. |
| [`signal.regularize`](tasks/signal.regularize.html) | An irregularly timed recording interpolated onto a regular grid. |
| [`signal.detect_peaks`](tasks/signal.detect_peaks.html) | The peaks of a signal, such as heartbeats in ECG or steps in accelerometry. |

### labels

| Task | What it gives |
|---|---|
| [`labels.membership`](tasks/labels.membership.html) | The top labels of each window, from a classifier's scores. |

### metrics

| Task | What it gives |
|---|---|
| [`metrics.wer`](tasks/metrics.wer.html) | Word error rate: substituted, deleted and inserted words over the reference's words. |
| [`metrics.der`](tasks/metrics.der.html) | Diarization error rate: missed speech, false alarm and speaker confusion over the reference's speech time. |
| [`metrics.eer`](tasks/metrics.eer.html) | Equal error rate of same-speaker and different-speaker trials scored by cosine. |
| [`metrics.span_f1`](tasks/metrics.span_f1.html) | Exact-match F1 of found text spans against reference spans. |
| [`metrics.interval_detection`](tasks/metrics.interval_detection.html) | Detection of intervals against reference intervals by temporal overlap. |
| [`metrics.event_detection`](tasks/metrics.event_detection.html) | Detection of point events against reference events within a time tolerance. |
| [`metrics.resample_error`](tasks/metrics.resample_error.html) | Relative RMS error of a resampled series against its reference. |

## By API name

| Task | Function | Class | Backends |
|---|---|---|---|
| [`audio.align`](tasks/audio.align.html) | `senselab.audio.align` | `senselab.audio.Align` | qwen-aligner, mms, pasketti-phonetic |
| [`audio.classify`](tasks/audio.classify.html) | `senselab.audio.classify` | `senselab.audio.Classify` | transformers, yamnet |
| [`audio.diarize`](tasks/audio.diarize.html) | `senselab.audio.diarize` | `senselab.audio.Diarize` | pyannote, sortformer |
| [`audio.embedding_centre`](tasks/audio.embedding_centre.html) | `senselab.audio.embedding_centre` | `senselab.audio.EmbeddingCentre` | numpy |
| [`audio.embedding_mean`](tasks/audio.embedding_mean.html) | `senselab.audio.embedding_mean` | `senselab.audio.EmbeddingMean` | numpy |
| [`audio.embeddings`](tasks/audio.embeddings.html) | `senselab.audio.embeddings` | `senselab.audio.Embeddings` | speechbrain, transformers |
| [`audio.enhance`](tasks/audio.enhance.html) | `senselab.audio.enhance` | `senselab.audio.Enhance` | sepformer |
| [`audio.redact`](tasks/audio.redact.html) | `senselab.audio.redact` | `senselab.audio.Redact` | numpy |
| [`audio.scene_quality`](tasks/audio.scene_quality.html) | `senselab.audio.scene_quality` | `senselab.audio.SceneQuality` | brouhaha |
| [`audio.speaker_enrollment`](tasks/audio.speaker_enrollment.html) | `senselab.audio.speaker_enrollment` | `senselab.audio.SpeakerEnrollment` | numpy |
| [`audio.speaker_similarity`](tasks/audio.speaker_similarity.html) | `senselab.audio.speaker_similarity` | `senselab.audio.SpeakerSimilarity` | numpy |
| [`audio.speech_to_text`](tasks/audio.speech_to_text.html) | `senselab.audio.speech_to_text` | `senselab.audio.SpeechToText` | transformers, crisperwhisper, qwen-asr, canary-qwen |
| [`audio.voice_features`](tasks/audio.voice_features.html) | `senselab.audio.voice_features` | `senselab.audio.VoiceFeatures` | praat, opensmile |
| [`labels.membership`](tasks/labels.membership.html) | `senselab.labels.membership` | `senselab.labels.Membership` | numpy |
| [`metrics.der`](tasks/metrics.der.html) | `senselab.metrics.der` | `senselab.metrics.Der` | numpy-der |
| [`metrics.eer`](tasks/metrics.eer.html) | `senselab.metrics.eer` | `senselab.metrics.Eer` | numpy-eer |
| [`metrics.event_detection`](tasks/metrics.event_detection.html) | `senselab.metrics.event_detection` | `senselab.metrics.EventDetection` | numpy-event-detection |
| [`metrics.interval_detection`](tasks/metrics.interval_detection.html) | `senselab.metrics.interval_detection` | `senselab.metrics.IntervalDetection` | numpy-interval-detection |
| [`metrics.resample_error`](tasks/metrics.resample_error.html) | `senselab.metrics.resample_error` | `senselab.metrics.ResampleError` | numpy-resample-error |
| [`metrics.span_f1`](tasks/metrics.span_f1.html) | `senselab.metrics.span_f1` | `senselab.metrics.SpanF1` | numpy-span-f1 |
| [`metrics.wer`](tasks/metrics.wer.html) | `senselab.metrics.wer` | `senselab.metrics.Wer` | numpy-wer |
| [`multimodal.demux`](tasks/multimodal.demux.html) | `senselab.multimodal.demux` | `senselab.multimodal.Demux` | pyav |
| [`signal.activity`](tasks/signal.activity.html) | `senselab.signal.activity` | `senselab.signal.Activity` | numpy |
| [`signal.channels`](tasks/signal.channels.html) | `senselab.signal.channels` | `senselab.signal.Channels` | numpy |
| [`signal.crop`](tasks/signal.crop.html) | `senselab.signal.crop` | `senselab.signal.Crop` | numpy, pyav |
| [`signal.detect_peaks`](tasks/signal.detect_peaks.html) | `senselab.signal.detect_peaks` | `senselab.signal.DetectPeaks` | numpy |
| [`signal.envelope`](tasks/signal.envelope.html) | `senselab.signal.envelope` | `senselab.signal.Envelope` | numpy |
| [`signal.filter`](tasks/signal.filter.html) | `senselab.signal.filter` | `senselab.signal.Filter` | numpy |
| [`signal.impute`](tasks/signal.impute.html) | `senselab.signal.impute` | `senselab.signal.Impute` | numpy |
| [`signal.merge_windows`](tasks/signal.merge_windows.html) | `senselab.signal.merge_windows` | `senselab.signal.MergeWindows` | numpy |
| [`signal.place`](tasks/signal.place.html) | `senselab.signal.place` | `senselab.signal.Place` | numpy |
| [`signal.qc`](tasks/signal.qc.html) | `senselab.signal.qc` | `senselab.signal.Qc` | numpy |
| [`signal.regularize`](tasks/signal.regularize.html) | `senselab.signal.regularize` | `senselab.signal.Regularize` | numpy |
| [`signal.resample`](tasks/signal.resample.html) | `senselab.signal.resample` | `senselab.signal.Resample` | numpy-sinc |
| [`signal.rescale`](tasks/signal.rescale.html) | `senselab.signal.rescale` | `senselab.signal.Rescale` | numpy |
| [`signal.spans`](tasks/signal.spans.html) | `senselab.signal.spans` | `senselab.signal.Spans` | numpy |
| [`signal.spectrum`](tasks/signal.spectrum.html) | `senselab.signal.spectrum` | `senselab.signal.Spectrum` | numpy |
| [`signal.summarize`](tasks/signal.summarize.html) | `senselab.signal.summarize` | `senselab.signal.Summarize` | numpy |
| [`signal.synchronize`](tasks/signal.synchronize.html) | `senselab.signal.synchronize` | `senselab.signal.Synchronize` | numpy |
| [`signal.windows`](tasks/signal.windows.html) | `senselab.signal.windows` | `senselab.signal.Windows` | numpy, pyav |
| [`text.pii_spans`](tasks/text.pii_spans.html) | `senselab.text.pii_spans` | `senselab.text.PiiSpans` | vllm, transformers |
| [`video.embeddings`](tasks/video.embeddings.html) | `senselab.video.embeddings` | `senselab.video.Embeddings` | transformers |
| [`video.localize_events`](tasks/video.localize_events.html) | `senselab.video.localize_events` | `senselab.video.LocalizeEvents` | vllm |
| [`video.standardize`](tasks/video.standardize.html) | `senselab.video.standardize` | `senselab.video.Standardize` | libx264, nvenc |
