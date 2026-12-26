# Pipelines

A pipeline is a ready-made workflow for a research need: it chains tasks so that the output of one step is the
input of the next, and runs over every recording in a dataset. Each step is cached on its own, so changing a late
step never reruns the early ones.

<a id="localize_events"></a>

## `localize_events`

**Research need:** Find when the events of a label set written for the study happen across a whole video.

Standardises the video, takes its soundtrack, cuts the video into overlapping windows, asks the video-language model for the events in each window, and joins the answers on the video's timeline.

Helps answer: [What is in the video, and when do events happen?](index.html#events-in-video)

Input: `video` (Video).

| Output | What it measures | Units |
|---|---|---|
| `segments` (Intervals) | When each labelled event occurs over the whole video. | `start_ns`/`end_ns`, integer nanoseconds on the video's clock. |
| `points` (Events) | The instants of the labels declared as points; instants of one label at most `gap_s` apart become one, at the first. | `time_ns`, integer nanoseconds on the video's clock. |

```python
import senselab as sl
from senselab_core.runtime.layers import load_profile
from senselab.pipelines import localize_events

pipeline = localize_events.build(load_profile("run", "default", overrides={'pipelines': {'localize_events': {'instruction': 'List every interval in which one of the labels below occurs.', 'labels': {'red square': 'a red square is on the screen'}}}}))
results = sl.run(pipeline, sl.Dataset.layout("path/to/recordings"))
segments = results.outputs("segments")  # one value per recording, by record id
```

The graph it builds:

```text
pipeline localize_events
  input video: Video
  node standardize: video.standardize v2 params {"audio_channels": null, "audio_rate": null, "fps": null, "profile": "transient", "resolution": null, "resolution_mode": "fit", "resolution_multiple": null}
    video <- input.video
  node demux: multimodal.demux v2 params {"stream": null}
    video <- standardize.video
  node mono: signal.channels v1 params {"channels": [], "op": "mean"}
    series <- demux.audio
  node rate: signal.resample v5 params {"target_rate": 16000}
    series <- mono.channels
  node windows: signal.windows v2 params {"align": "time", "hop_s": 20, "length_s": 30, "min_tail_s": 0, "tail": "pin"}
    series <- standardize.video
  node clips: signal.crop v4 params {"pad_s": 0}
    series <- standardize.video
    spans <- windows.windows
  node localize_events: video.localize_events v1 params {"audio_tolerance_s": 0.05, "fps": "2", "instruction": "List every interval in which one of the labels below occurs.", "labels": [{"definition": "a red square is on the screen", "name": "red square"}], "max_new_tokens": 2048, "min_window_s": 4, "point_labels": [], "prompt": {"head": "You are watching {win} seconds of a recording, with its soundtrack. Time in this clip starts at 0.0 seconds and ends at {win} seconds.", "head_without_audio": "You are watching {win} seconds of a silent recording. Time in this clip starts at 0.0 seconds and ends at {win} seconds.", "points": "Except: {points} are instants, not intervals. Report each occurrence of them as one item whose start_s equals its end_s, the moment it happens, for example {{\"label\": \"{point}\", \"start_s\": 0.4, \"end_s\": 0.4}}.", "rules": "Rules:\n- Report every separate occurrence as its own item; the same label may occur several times, and different labels may occur in the same clip.\n- start_s and end_s are seconds from the start of this clip, between 0.0 and {win}, with one decimal; end_s is after start_s.\n- Use only the labels listed above, spelled exactly.\n- Any stream may be absent, silent, frozen or distorted in part or all of this clip; judge each label only from the evidence actually present in the stream it refers to, what is seen for something visible and what is heard for a sound.\n- If nothing from the list occurs in this clip, reply with an empty list: []\nReply with only a JSON list and no other text, for example [{{\"label\": \"{example}\", \"start_s\": 2.5, \"end_s\": 6.0}}]", "version": 3}, "reply_resolution_s": 0.1, "strict": false}
    video <- map clips.clips
    audio <- rate.series
  node segments: signal.merge_windows v1 params {"gap_s": 1, "min_duration_s": 0}
    elements <- gather localize_events.segments
    windows <- clips.extents
  node points: signal.merge_windows v1 params {"gap_s": 1, "min_duration_s": 0}
    elements <- gather localize_events.points
    windows <- clips.extents
  output segments <- segments.merged
  output points <- points.merged
```

<a id="speech_pii"></a>

## `speech_pii`

**Research need:** Share video or audio recordings of speech with the identifying words removed.

Takes the soundtrack of each video, transcribes it, places every word in time, finds the words that identify a person, and silences them. Needs a GPU for the identifier model.

Helps answer: [What private information is present, and how is it removed?](index.html#private-information), [What was said, and when?](index.html#what-was-said)

Input: `video` (Video).

| Output | What it measures | Units |
|---|---|---|
| `audio` (Audio) | The soundtrack with identifying words masked. | Audio samples. |
| `masked` (Intervals) | Where the soundtrack was masked, by category. | `start_ns`/`end_ns`, integer nanoseconds. |
| `spans` (TextSpans) | The identifying spans of the transcript. | Character offsets. |
| `transcript` (Transcript) | What was said, word by word on the video's timeline. | Text; each word has a span, `start_ns`/`end_ns`, integer nanoseconds. |

```python
import senselab as sl
from senselab_core.runtime.layers import load_profile
from senselab.pipelines import speech_pii

pipeline = speech_pii.build(load_profile("run", "default", overrides={'pipelines': {'speech_pii': {'pad_s': 0.0, 'fill': 'silence'}}}))
results = sl.run(pipeline, sl.Dataset.layout("path/to/recordings"))
audio = results.outputs("audio")  # one value per recording, by record id
```

The graph it builds:

```text
pipeline speech_pii
  input video: Video
  node demux: multimodal.demux v2 params {"stream": null}
    video <- input.video
  node mono: signal.channels v1 params {"channels": [], "op": "mean"}
    series <- demux.audio
  node rate: signal.resample v5 params {"target_rate": 16000}
    series <- mono.channels
  node asr: audio.speech_to_text v1 params {"language": null, "timestamps": "segment"}
    audio <- rate.series
  node align: audio.align v1 model Qwen/Qwen3-ForcedAligner-0.6B@c7cbfc2048c462b0d63a45797104fc9db3ad62b7 params {"language": null}
    audio <- rate.series
    transcript <- asr.transcript
  node pii: text.pii_spans v1 params {"family": null, "profile": {"categories": [{"description": "A name of a person, the speaker or anyone else.", "name": "PERSON"}, {"description": "A place smaller than a state: address, city, county, ZIP code.", "name": "LOCATION"}, {"description": "A date element related to a person, or an age over 89.", "name": "DATE_TIME"}, {"description": "A telephone or fax number, an email address, a web address or an IP address.", "name": "CONTACT"}, {"description": "An account, record, licence, vehicle, device or other identifying number.", "name": "ID"}, {"description": "A named employer, school or institution that could single a person out.", "name": "ORGANIZATION"}, {"description": "A health condition rare enough to single a person out.", "name": "CONDITION"}, {"description": "Any other unique identifying characteristic or code.", "name": "OTHER"}], "families": [{"guidance": "The speaker is given a target word and says what it means. The target word, its inflections and everything that explains its meaning are the task's own content and identify nobody: do not mark them. An anecdote of the speaker's own inside the answer is marked as it would be anywhere.", "names": ["productive-vocabulary"]}, {"guidance": "The speaker describes a picture. People, animals and objects in the picture, and any name given to a figure in it, are the task's own content: do not mark them. What the speaker says about their own life is marked as usual.", "names": ["picture-description"]}, {"guidance": "The speaker retells a story they were given. The story's characters, places, ages, dates and events are the task's own content, told exactly or not: do not mark them. What the speaker adds about their own life is marked as usual.", "names": ["cinderella-story", "story-recall"]}, {"guidance": "The speaker reads a given text aloud. Every word of that text, said correctly or not, is the task's own content: do not mark it. Only what the speaker adds of their own is marked.", "names": ["rainbow-passage", "caterpillar-passage", "harvard-sentences", "cape-v-sentences"]}, {"guidance": "The speaker answers an open question about their own life. The question's own words are the task's content; the answer is about the speaker and is marked as usual, places, people and dates included.", "names": ["open-response-questions"]}], "instruction": "Mark every span of the text that identifies a person, the speaker or anyone named, under the HIPAA Safe Harbor standard: names; places smaller than a state; dates and ages over 89; telephone and fax numbers; email addresses; web addresses; IP addresses; account, record, licence, vehicle and device numbers; and anything else that, with the rest of the text, could single a person out, such as a rare role, a family detail or a rare condition. A state or a country alone, a year alone and an age of 89 or under identify nobody. Quote each span exactly as it appears in the text, once per distinct string, as short as it can be while holding the identifying words."}}
    text <- align.transcript
  node redact: audio.redact v2 params {"bleep_hz": null, "fill": "silence", "pad_s": 0}
    audio <- demux.audio
    spans <- pii.spans
    transcript <- align.transcript
  output audio <- redact.audio
  output masked <- redact.masked
  output spans <- pii.spans
  output transcript <- align.transcript
```

<a id="voice_activity"></a>

## `voice_activity`

**Research need:** Find where anyone is speaking in a recording, for talk time or to cut out silence.

Diarizes each recording and merges every speaker's turns into one track of voice.

Helps answer: [Who is speaking, and when?](index.html#who-is-speaking-and-when), [How is the speech produced: rate, pauses, articulation?](index.html#speech-rate-and-pauses)

Input: `audio` (Audio).

| Output | What it measures | Units |
|---|---|---|
| `voice` (Intervals) | Where any voice is present: the union of all speaker turns. | `start_ns`/`end_ns`, integer nanoseconds. |

```python
import senselab as sl
from senselab.pipelines import voice_activity

pipeline = voice_activity.build()
results = sl.run(pipeline, sl.Dataset.layout("path/to/recordings"))
voice = results.outputs("voice")  # one value per recording, by record id
```

The graph it builds:

```text
pipeline voice_activity
  input audio: Audio
  node diarize: audio.diarize v2 params {"max_speakers": null, "min_speakers": null, "num_speakers": null}
    audio <- input.audio
  node spans: signal.spans v2 params {"duration_s": null, "gap_s": null, "label": "voice", "op": "union"}
    spans <- [diarize.turns]
  output voice <- spans.spans
```

## Building your own

`sl.Pipeline` chains any tasks. This one resamples each recording to 16 kHz and transcribes it:

```python
import senselab as sl

pipeline = sl.Pipeline("transcribe_at_16k")
audio = pipeline.input("audio", "Audio")
rated = pipeline.add(sl.signal.Resample(target_rate=16000), series=audio)
asr = pipeline.add(sl.audio.SpeechToText(), audio=rated.out.series)
pipeline.output(transcript=asr.out.transcript)
assert not sl.validate(pipeline)
results = sl.run(pipeline, sl.Dataset.layout("path/to/recordings"))
```

`sl.validate(pipeline)` checks the graph, port types included, without running anything.
