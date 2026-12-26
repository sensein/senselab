# senselab

senselab extracts information from recordings of people: who spoke and when, what they said, how their voice
sounds, how their speech is produced, how good the recording is, and what in it could identify them. You run a
measure on one recording or a whole study's worth, and senselab records exactly which model and settings produced
every number.

senselab 2.x is in development and has no release yet. Start with [Install](install.html) and the
[Quick start](quickstart.html), or pick the question you are asking below.

## What do you want to know about a recording?

Each question lists the tasks and pipelines that answer it. Every task page starts with what you get (what the
output measures, its units and time resolution), what it is used for in research and its limits, then how to
choose a backend; the programming details come last.

<a id="who-is-speaking-and-when"></a>

## Who is speaking, and when?

Speaker turns with start and end times, voice embeddings that tell speakers apart, and scores for comparing a voice with a person's enrolled voice.

- [`audio.diarize`](tasks/audio.diarize.html): Who speaks when: one interval per speaker turn, labelled by an anonymous speaker label. Labels are consistent within a recording, not across recordings.
- [`audio.embeddings`](tasks/audio.embeddings.html): A vector that places the recording in the model's space: recordings that sound alike are close.
- [`audio.speaker_enrollment`](tasks/audio.speaker_enrollment.html): A vector that places the recording in the model's space: recordings that sound alike are close.
- [`audio.speaker_similarity`](tasks/audio.speaker_similarity.html): How alike two voice embeddings are.
- [`audio.embedding_mean`](tasks/audio.embedding_mean.html): A vector that places the recording in the model's space: recordings that sound alike are close.
- [`audio.embedding_centre`](tasks/audio.embedding_centre.html): A vector that places the recording in the model's space: recordings that sound alike are close.
- [`voice_activity` pipeline](pipelines.html#voice_activity): Find where anyone is speaking in a recording, for talk time or to cut out silence.

Also useful here: [`signal.spans`](tasks/signal.spans.html), [`metrics.der`](tasks/metrics.der.html), [`metrics.eer`](tasks/metrics.eer.html).

Example (`docs_site/examples/who-is-speaking-and-when.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""Who is speaking, and when: the speaker turns of a two-person conversation."""
# runs-on: cpu; needs HF_TOKEN (the pyannote model is gated)

from huggingface_hub import hf_hub_download

import senselab as sl

conversation = hf_hub_download(
    "sensein/senselab-examples",
    "audio/conversation_two_speakers.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
reference = hf_hub_download(
    "sensein/senselab-examples",
    "text/conversation_two_speakers.rttm",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
turns = sl.audio.diarize(conversation, num_speakers=2).outputs["turns"]
for label, start, end in zip(turns.label, turns.start_ns, turns.end_ns, strict=True):
    print(f"{label}: {start / 1e9:.2f}-{end / 1e9:.2f} s")
print(open(reference, encoding="utf-8").read())  # the reference turns
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/51925752182) on `2026-12-26T09:09:36+00:00`: senselab `367311cd748f` (built from `78ec37b914df`), dataset revision `427e01a65937`; calls: `audio.diarize` v`2` on `pyannote` v`3` (`cpu`, model `pyannote/speaker-diarization-community-1@3533c8cf8e369892e6b79ff1bf80f7b0286a54ee`, the default). **Note: recorded at another commit than this build (`27fbce1cbe21`).**

```text
SPEAKER_01: 0.03-2.83 s
SPEAKER_00: 4.40-5.43 s
SPEAKER_00: 6.70-9.53 s
SPEAKER_01: 9.67-15.47 s
SPEAKER_00: 17.01-18.95 s
SPEAKER_00: 19.35-20.72 s
SPEAKER_01: 22.05-24.04 s
SPEAKER_00: 24.04-24.08 s
SPEAKER_00: 26.12-27.20 s
SPEAKER_00: 28.18-31.94 s
SPEAKER_01: 32.21-33.27 s
SPEAKER_01: 33.36-35.38 s
SPEAKER_01: 36.11-37.05 s
SPEAKER_00: 38.44-38.96 s
SPEAKER_00: 39.48-41.46 s
SPEAKER conversation_two_speakers 1 0.000 3.275 <NA> <NA> A <NA> <NA>
SPEAKER conversation_two_speakers 1 3.875 5.925 <NA> <NA> B <NA> <NA>
SPEAKER conversation_two_speakers 1 9.300 6.625 <NA> <NA> A <NA> <NA>
SPEAKER conversation_two_speakers 1 16.825 4.410 <NA> <NA> B <NA> <NA>
SPEAKER conversation_two_speakers 1 21.635 2.680 <NA> <NA> A <NA> <NA>
SPEAKER conversation_two_speakers 1 25.515 6.755 <NA> <NA> B <NA> <NA>
SPEAKER conversation_two_speakers 1 31.970 5.215 <NA> <NA> A <NA> <NA>
SPEAKER conversation_two_speakers 1 37.885 4.020 <NA> <NA> B <NA> <NA>
```

<a id="what-was-said"></a>

## What was said, and when?

A transcript divided into segments and words, each with its start and end time, and the word error rate against a reference transcript.

- [`audio.speech_to_text`](tasks/audio.speech_to_text.html): What was said: the text, divided into segments and, by default, words, each with its start and end time. Some backends add a per-word confidence.
- [`audio.align`](tasks/audio.align.html): The same words, each placed where it is spoken in the audio.
- [`speech_pii` pipeline](pipelines.html#speech_pii): Share video or audio recordings of speech with the identifying words removed.

Also useful here: [`metrics.wer`](tasks/metrics.wer.html).

Example (`docs_site/examples/what-was-said.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""What was said: a transcript of read speech, beside its reference text."""
# runs-on: cpu

from huggingface_hub import hf_hub_download

import senselab as sl

speech = hf_hub_download(
    "sensein/senselab-examples",
    "audio/read_speech.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
reference = hf_hub_download(
    "sensein/senselab-examples",
    "text/read_speech.txt",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
transcript = sl.audio.speech_to_text(speech, language="en").outputs["transcript"]
print(transcript.content)
print(open(reference, encoding="utf-8").read())  # the reference
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/51925752182) on `2026-12-26T09:09:05+00:00`: senselab `367311cd748f` (built from `78ec37b914df`), dataset revision `427e01a65937`; calls: `audio.speech_to_text` v`1` on `transformers` v`7` (`cpu`, model `openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9`, the default). **Note: recorded at another commit than this build (`27fbce1cbe21`).**

```text
But there is always a stronger sense of life when the sun is brilliant after rain. And now he is pouring down his beams and making sparkles among the wet straw, and lighting up every patch of vivid green moss on the red tiles of the cow shed, and turning even the muddy water that is hurrying along the channel to the drain into a mirror for the yellow-billed ducks who are seizing the opportunity of getting a drink with as much body in it as possible.
BUT THERE IS ALWAYS A STRONGER SENSE OF LIFE WHEN THE SUN IS BRILLIANT AFTER RAIN AND NOW HE IS POURING DOWN HIS BEAMS AND MAKING SPARKLES AMONG THE WET STRAW AND LIGHTING UP EVERY PATCH OF VIVID GREEN MOSS ON THE RED TILES OF THE COW SHED AND TURNING EVEN THE MUDDY WATER THAT IS HURRYING ALONG THE CHANNEL TO THE DRAIN INTO A MIRROR FOR THE YELLOW BILLED DUCKS WHO ARE SEIZING THE OPPORTUNITY OF GETTING A DRINK WITH AS MUCH BODY IN IT AS POSSIBLE
```

<a id="how-the-voice-sounds"></a>

## How does the voice sound: pitch, loudness, voice quality, breathiness?

Fundamental frequency (pitch), intensity and loudness, jitter and shimmer, harmonics-to-noise ratio, formants, spectral slope and tilt, and openSMILE's eGeMAPS set, over the whole recording or frame by frame.

- [`signal.envelope`](tasks/signal.envelope.html): How loud the signal is over time (Hilbert or RMS envelope), optionally in dB relative to full scale.
- [`signal.spectrum`](tasks/signal.spectrum.html): Spectral measures per window: band power, roll-off, dominant frequency, spectral entropy.
- [`audio.voice_features`](tasks/audio.voice_features.html): Acoustic voice measures over the whole recording: pitch (f0), intensity, jitter, shimmer, harmonics-to-noise ratio, formants, spectral shape; with openSMILE, the 88 eGeMAPS measures, including voiced and unvoiced segment rates and lengths.

Also useful here: [`audio.embeddings`](tasks/audio.embeddings.html), [`signal.summarize`](tasks/signal.summarize.html).

Example (`docs_site/examples/how-the-voice-sounds.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""How the voice sounds: pitch, jitter, shimmer and HNR of a synthetic sustained vowel made at 120 Hz."""
# runs-on: cpu

from huggingface_hub import hf_hub_download

import senselab as sl

vowel_file = hf_hub_download(
    "sensein/senselab-examples",
    "audio/sustained_vowel_synthetic.wav",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
vowel = sl.signal.resample(vowel_file, target_rate=16000).outputs["series"]
measures = ["mean_f0_hertz", "local_jitter", "local_shimmer", "mean_hnr_db"]
features = sl.audio.voice_features(vowel, features=measures).outputs["features"]
for name, unit, value in zip(features.value_names, features.value_units, features.values[0], strict=True):
    print(f"{name}: {value:.4g} {unit}")
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/51925752182) on `2026-12-26T09:08:17+00:00`: senselab `367311cd748f` (built from `78ec37b914df`), dataset revision `427e01a65937`; calls: `signal.resample` v`5` on `numpy-sinc` v`5` (`cpu`); `audio.voice_features` v`1` on `praat` v`5` (`cpu`). **Note: recorded at another commit than this build (`27fbce1cbe21`).**

```text
mean_f0_hertz: 120 Hz
local_jitter: 0.004402 1
local_shimmer: 0.07673 1
mean_hnr_db: 14.49 dB
```

<a id="speech-rate-and-pauses"></a>

## How is the speech produced: rate, pauses, articulation?

The timing of every word and of the gaps between them, the spans where sound is present, voiced and unvoiced segment rates and lengths (eGeMAPS) and formant frequencies. Speaking rate and pause lengths are computed from these; a speech-rate measure in `audio.voice_features` is planned ([#751](https://github.com/sensein/senselab/issues/751)).

- [`signal.activity`](tasks/signal.activity.html): Where a level track (such as an envelope in dB) is above a threshold, with hysteresis, and its peak in each span.
- [`voice_activity` pipeline](pipelines.html#voice_activity): Find where anyone is speaking in a recording, for talk time or to cut out silence.

Also useful here: [`audio.speech_to_text`](tasks/audio.speech_to_text.html), [`audio.align`](tasks/audio.align.html), [`signal.envelope`](tasks/signal.envelope.html), [`audio.voice_features`](tasks/audio.voice_features.html).

Example (`docs_site/examples/speech-rate-and-pauses.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""Speech rate and pauses: words per minute and pauses from the word times of a conversation."""
# runs-on: cpu

from huggingface_hub import hf_hub_download

import senselab as sl

PAUSE_S = 0.25  # the shortest gap between words counted as a pause; choose it for your study

conversation = hf_hub_download(
    "sensein/senselab-examples",
    "audio/conversation_two_speakers.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
transcript = sl.audio.speech_to_text(conversation, language="en").outputs["transcript"]
words = [w for segment in transcript.segments for w in segment.children if w.span is not None]
seconds = (words[-1].span.end_ns - words[0].span.start_ns) / 1e9
gaps = [(b.span.start_ns - a.span.end_ns) / 1e9 for a, b in zip(words, words[1:])]
print(f"{len(words) / seconds * 60:.0f} words per minute over {seconds:.1f} s")
print(f"{sum(g >= PAUSE_S for g in gaps)} pauses of {PAUSE_S * 1000:.0f} ms or more")
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/51925752182) on `2026-12-26T09:08:33+00:00`: senselab `367311cd748f` (built from `78ec37b914df`), dataset revision `427e01a65937`; calls: `audio.speech_to_text` v`1` on `transformers` v`7` (`cpu`, model `openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9`, the default). **Note: recorded at another commit than this build (`27fbce1cbe21`).**

```text
113 words per minute over 41.9 s
11 pauses of 250 ms or more
```

<a id="recording-quality"></a>

## How good is the recording?

Signal-to-noise ratio, room clarity (C50) and speech presence frame by frame, clipping, dropouts, flat stretches and mains hum, the sound events present, and a noise-suppressed copy of the speech.

- [`audio.enhance`](tasks/audio.enhance.html): The recording with background noise suppressed.
- [`audio.scene_quality`](tasks/audio.scene_quality.html): Frame by frame: the probability that speech is present, the signal-to-noise ratio and the room's clarity (C50, how much reverberation blurs speech).
- [`signal.qc`](tasks/signal.qc.html): Runs where the signal is held at its extreme (clipping).

Also useful here: [`audio.classify`](tasks/audio.classify.html), [`labels.membership`](tasks/labels.membership.html), [`signal.spectrum`](tasks/signal.spectrum.html), [`signal.activity`](tasks/signal.activity.html).

Example (`docs_site/examples/recording-quality.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""Recording quality: noise and reverberation of a noisy recording, and the faults of a clipped telephone one."""
# runs-on: cpu; needs HF_TOKEN (the Brouhaha model is gated)

from huggingface_hub import hf_hub_download

import senselab as sl

noisy = hf_hub_download(
    "sensein/senselab-examples",
    "audio/read_speech_noisy.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
telephone = hf_hub_download(
    "sensein/senselab-examples",
    "audio/read_speech_telephone.wav",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
frames = sl.audio.scene_quality(noisy).outputs["frames"]
summary = sl.signal.summarize(frames, stats=["mean"]).outputs["summary"]
for name, unit, value in zip(summary.value_names, summary.value_units, summary.values[0], strict=True):
    print(f"{name}: {value:.2f} {unit}")

faults = sl.signal.qc(telephone).outputs
print(f"{len(faults['clipping'].start_ns)} clipped runs")
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/51925752182) on `2026-12-26T09:08:24+00:00`: senselab `367311cd748f` (built from `78ec37b914df`), dataset revision `427e01a65937`; calls: `audio.scene_quality` v`1` on `brouhaha` v`2` (`cpu`, model `pyannote/brouhaha@c93c9b537732dd50c28c0366c73f560c3a7aeb02`, the default); `signal.summarize` v`1` on `numpy` v`1` (`cpu`); `signal.qc` v`1` on `numpy` v`1` (`cpu`). **Note: recorded at another commit than this build (`27fbce1cbe21`).**

```text
vad.mean: 0.99 1
snr.mean: 5.97 dB
c50.mean: 54.78 dB
71 clipped runs
```

<a id="emotion-and-affect"></a>

## What emotion or affect is expressed?

Scores for categorical emotion labels from a speech emotion model, window by window, and the top labels per window. Voice measures such as pitch and loudness variability are under the voice question.

- [`audio.classify`](tasks/audio.classify.html): A score per label of the model, window by window: sound events for AudioSet models, emotion categories for the emotion model. With the default `transformers` activation (softmax) the scores of a window are shares that sum to 1 across labels, so a small score can still rank high; `function_to_apply` selects `sigmoid` (each label from 0 to 1 on its own) or `none` (raw logits).
- [`labels.membership`](tasks/labels.membership.html): The top labels of each window, from a classifier's scores.



_A worked example on a public recording is being prepared._

<a id="events-in-video"></a>

## What is in the video, and when do events happen?

A video embedding per clip, its soundtrack on the video's clock, sound events in that soundtrack, fixed windows and cuts on the video's timeline, and a standardised copy that every tool can seek in.

- [`signal.merge_windows`](tasks/signal.merge_windows.html): Intervals or events found in overlapping windows, joined into one result on the whole recording's timeline. Spans of one label that overlap or lie at most `gap_s` apart are chained into one; a chain of events is one event at its first time; a chain shorter than `min_duration_s` is dropped.
- [`multimodal.demux`](tasks/multimodal.demux.html): The soundtrack of a video.
- [`video.standardize`](tasks/video.standardize.html): A copy of the video in one standard format (H.264 and AAC in MP4) that every tool can seek in, with its original timing.
- [`video.embeddings`](tasks/video.embeddings.html): A vector that places one video clip in the model's space: clips with similar content and motion are close.
- [`video.localize_events`](tasks/video.localize_events.html): When each event of a label set you give occurs in a clip, as a video-language model answers from its frames and sound: one interval per event.
- [`localize_events` pipeline](pipelines.html#localize_events): Find when the events of a label set written for the study happen across a whole video.

Also useful here: [`audio.classify`](tasks/audio.classify.html), [`signal.crop`](tasks/signal.crop.html), [`signal.windows`](tasks/signal.windows.html), [`signal.synchronize`](tasks/signal.synchronize.html), [`metrics.event_detection`](tasks/metrics.event_detection.html).

Example (`docs_site/examples/events-in-video.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""Events in a video: when the sound events in its soundtrack happen, on the video's timeline."""
# runs-on: cpu

from huggingface_hub import hf_hub_download

import senselab as sl

video = hf_hub_download(
    "sensein/senselab-examples",
    "video/events_synthetic.mkv",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
reference = hf_hub_download(
    "sensein/senselab-examples",
    "text/events_synthetic.json",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
audio = sl.multimodal.demux(video).outputs["audio"]
scores = sl.audio.classify(audio, win_length_s=1.0, hop_length_s=1.0).outputs["scores"]
top = sl.labels.membership(scores, top_k=1).outputs["labels"]
previous = None
for label, start in zip(top.label, top.start_ns, strict=True):
    if label != previous:  # print each change of the top label
        print(f"{start / 1e9:5.1f} s  {label}")
    previous = label
print(open(reference, encoding="utf-8").read())  # the reference event times
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/51925752182) on `2026-12-26T09:06:58+00:00`: senselab `367311cd748f` (built from `78ec37b914df`), dataset revision `427e01a65937`; calls: `multimodal.demux` v`2` on `pyav` v`3` (`cpu`); `audio.classify` v`1` on `transformers` v`1` (`cpu`, model `MIT/ast-finetuned-audioset-10-10-0.4593@f826b80d28226b62986cc218e5cec390b1096902`, the default); `labels.membership` v`1` on `numpy` v`1` (`cpu`). **Note: recorded at another commit than this build (`27fbce1cbe21`).**

```text
  0.0 s  Silence
 11.0 s  Beep, bleep
 14.0 s  Silence
 22.0 s  Beep, bleep
 26.0 s  Silence
 34.0 s  Beep, bleep
 37.0 s  Silence
 46.0 s  Beep, bleep
 51.0 s  Silence
 53.0 s  Beep, bleep
 57.0 s  Silence
{
  "events": [
    {
      "label": "red square with 1 kHz tone",
      "start_s": 11.2,
      "end_s": 13.68
    },
    {
      "label": "red square with 1 kHz tone",
      "start_s": 22.32,
      "end_s": 25.4
    },
    {
      "label": "red square with 1 kHz tone",
      "start_s": 34.56,
      "end_s": 36.6
    },
    {
      "label": "red square with 1 kHz tone",
      "start_s": 46.52,
      "end_s": 50.28
    },
    {
      "label": "red square with 1 kHz tone",
      "start_s": 53.56,
      "end_s": 56.24
    }
  ]
}
```

<a id="private-information"></a>

## What private information is present, and how is it removed?

The spans of a transcript that identify a person, by category, and a copy of the audio with those words silenced or bleeped, with the masked intervals.

- [`text.pii_spans`](tasks/text.pii_spans.html): The stretches of a text that identify a person (names, places, dates, contact details, ID numbers, organisations, rare conditions), each with its category and a score.
- [`audio.redact`](tasks/audio.redact.html): The recording with the identifying words silenced or replaced by a tone.
- [`speech_pii` pipeline](pipelines.html#speech_pii): Share video or audio recordings of speech with the identifying words removed.

Also useful here: [`metrics.span_f1`](tasks/metrics.span_f1.html).

Example (`docs_site/examples/private-information.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""Private information: the identifying spans of a fictional clinical note."""
# runs-on: gpu (about 43 GB of GPU memory)

from huggingface_hub import hf_hub_download

import senselab as sl

note_file = hf_hub_download(
    "sensein/senselab-examples",
    "text/pii_synthetic_note.txt",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
reference = hf_hub_download(
    "sensein/senselab-examples",
    "text/pii_synthetic_note.json",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
note = open(note_file, encoding="utf-8").read()
spans = sl.text.pii_spans(note).outputs["spans"]
print(spans)
print(open(reference, encoding="utf-8").read())  # the reference spans
```

_Its output has not been recorded in this build._

<a id="preparing-recordings"></a>

## How do I prepare, cut and combine recordings for analysis?

Resampling, channel mixing, filtering, unit conversion, windows and cuts, putting results back on the original timeline, summaries per label, clock synchronisation, gap filling and peak detection.

- [`signal.resample`](tasks/signal.resample.html): The series at a new sampling rate.
- [`signal.channels`](tasks/signal.channels.html): One channel mixed from several (mean or vector magnitude), or re-referenced channels.
- [`signal.filter`](tasks/signal.filter.html): The series filtered (low-pass, high-pass, band-pass, notch or detrend) without shifting it in time.
- [`signal.rescale`](tasks/signal.rescale.html): The series converted to other units of the same kind.
- [`signal.crop`](tasks/signal.crop.html): One piece of the recording or video per interval, each on its own timeline from zero.
- [`signal.place`](tasks/signal.place.html): Results computed on clips, joined back on the original recording's timeline.
- [`signal.windows`](tasks/signal.windows.html): Fixed-length windows across a recording or video.
- [`signal.spans`](tasks/signal.spans.html): Intervals combined (union, intersection, subtraction), gaps merged or short ones dropped.
- [`signal.summarize`](tasks/signal.summarize.html): Statistics (mean, median, standard deviation, count, ...) of each measure, over all rows or per label, such as per speaker.
- [`signal.synchronize`](tasks/signal.synchronize.html): The offset and drift between two recordings of the same event, with its uncertainty.
- [`signal.impute`](tasks/signal.impute.html): The series with short gaps filled.
- [`signal.regularize`](tasks/signal.regularize.html): An irregularly timed recording interpolated onto a regular grid.
- [`signal.detect_peaks`](tasks/signal.detect_peaks.html): The peaks of a signal, such as heartbeats in ECG or steps in accelerometry.

Also useful here: [`signal.merge_windows`](tasks/signal.merge_windows.html).

_A worked example on a public recording is being prepared._

<a id="evaluating-models"></a>

## How well does a model do on my data?

Standard error measures against a reference: word error rate, diarization error rate, equal error rate, span F1 and interval and event detection scores.

- [`metrics.wer`](tasks/metrics.wer.html): Word error rate: substituted, deleted and inserted words over the reference's words.
- [`metrics.der`](tasks/metrics.der.html): Diarization error rate: missed speech, false alarm and speaker confusion over the reference's speech time.
- [`metrics.eer`](tasks/metrics.eer.html): Equal error rate of same-speaker and different-speaker trials scored by cosine.
- [`metrics.span_f1`](tasks/metrics.span_f1.html): Exact-match F1 of found text spans against reference spans.
- [`metrics.interval_detection`](tasks/metrics.interval_detection.html): Detection of intervals against reference intervals by temporal overlap.
- [`metrics.event_detection`](tasks/metrics.event_detection.html): Detection of point events against reference events within a time tolerance.
- [`metrics.resample_error`](tasks/metrics.resample_error.html): Relative RMS error of a resampled series against its reference.



_A worked example on a public recording is being prepared._

## Why senselab

- **Every number is traceable.** Each result records the input's content, the task, its settings and the exact
  model commit that produced it, so an analysis can be rerun and checked years later.
- **Results are cached by content.** Rerun an analysis and senselab reads stored results instead of recomputing
  them; renaming or moving a file does not change its identity.
- **Missing values are explicit.** A measure that cannot be computed, for example pitch in a recording with no
  voice, is marked absent with its cause, not silently dropped or set to zero.
- **Licences are visible.** Each page says which models and tools allow commercial use, and a run can refuse the
  licences you cannot accept.
- **Any dataset.** senselab reads a folder of recordings, a table or Hugging Face rows; nothing in it is tied to one
  study.

## More

- [Concepts](concepts.html): runs, caching, timelines, absent values and licences, in plain language.
- [Pipelines](pipelines.html): ready-made workflows for common research needs.
- [All tasks](tasks.html), by modality and by API name.
- [Coming from senselab 1.x](from_1x.html): where each 1.x audio task is in 2.x.
- [API reference](api/senselab.html) and [Developer reference](dev/index.html).

## For agents and scripts

The same content is published for machines. [`llms.txt`](llms.txt) indexes the pages by question,
[`llms-full.txt`](llms-full.txt) holds them all in one file, and [`tasks.json`](tasks.json) lists every question,
task and pipeline with what each output measures, its units and time resolution, the backends with their licences
and hardware, and an example call. In Python, `sl.tasks()` and `sl.describe("<task>")` return the call schemas.
