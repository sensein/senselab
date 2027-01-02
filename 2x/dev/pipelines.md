# Pipelines

A pipeline is a ready-made workflow for a research need: it chains tasks so that the output of one step is the
input of the next, and runs over every recording in a dataset. Each step is cached on its own, so changing a late
step never reruns the early ones.

<a id="localize_events"></a>

## `localize_events`

**Research need:** Experimental, not for event times: list the events of a label set written for the study that a model finds in a whole video.

Standardizes the video, takes its soundtrack, cuts the video into overlapping windows, asks the video-language model for the events in each window, and joins the answers on the video's timeline.

<div class="side-by-side" markdown="1">
<div markdown="1">

**The plan**

```mermaid
flowchart TB
  accTitle: The steps of localize_events
  s0(["Your video"])
  s1["Bring the video to one format"]
  s2["Take the soundtrack"]
  s3["Mix it to one channel, at the rate the models take"]
  s4["Cut it into pieces"]
  s5["Ask the model which events each piece shows"]
  s6["Join the answers on the video's timeline"]
  s7(["Events with a start and an end"])
  s8(["Events at one instant"])
  s9(["Pieces that got no answer"])
  s0 --> s1
  s1 --> s2
  s2 --> s3
  s1 --> s4
  s4 -->|for each piece| s5
  s3 --> s5
  s5 --> s6
  s6 --> s7
  s6 --> s8
  s6 --> s9
```

</div>
<div markdown="1">

**What ran**, from the provenance of the run below

```mermaid
flowchart TB
  accTitle: What one run of localize_events did
  s0(["Your video"])
  s1["Bring the video to one format<br/><small>video.standardize</small>"]
  s2["Take the soundtrack<br/><small>multimodal.demux</small>"]
  s3["Mix it to one channel, at the rate the models take<br/><small>signal.channels</small><br/><small>signal.resample</small>"]
  s4["Cut it into pieces<br/><small>signal.windows</small><br/><small>signal.crop</small>"]
  s5["Ask the model which events each piece shows<br/><small>video.localize_events, 3 times</small><br/><small>Qwen3-Omni-30B-A3B-Instruct</small>"]
  s6["Join the answers on the video's timeline<br/><small>signal.merge_windows</small>"]
  s7(["Events with a start and an end"])
  s8(["Events at one instant"])
  s9(["Pieces that got no answer"])
  s0 --> s1
  s1 --> s2
  s2 --> s3
  s1 --> s4
  s3 --> s5
  s4 --> s5
  s5 --> s6
  s6 --> s7
  s6 --> s8
  s6 --> s9
```

</div>
</div>

**Tasks it uses:** [`video.standardize`](tasks/video.standardize.html), [`multimodal.demux`](tasks/multimodal.demux.html), [`signal.channels`](tasks/signal.channels.html), [`signal.resample`](tasks/signal.resample.html), [`signal.windows`](tasks/signal.windows.html), [`signal.crop`](tasks/signal.crop.html), [`video.localize_events`](tasks/video.localize_events.html), [`signal.merge_windows`](tasks/signal.merge_windows.html)

**Helps answer:** [What is in the video, and when do events happen?](questions/events-in-video/index.html)

### One run of `localize_events`

When a red square is on the screen of a made-up video, as the model of `localize_events` answers.

**Note: recorded with another `numpy` environment lock; recorded with another `numpy-sinc` environment lock.**

```text
The model found:
 11.0 to  13.0 s  red square
 22.5 to  26.0 s  red square
 33.8 to  38.0 s  red square
 45.1 to  50.0 s  red square
 51.7 to  55.1 s  red square
The square was drawn:
 11.2 to  13.7 s
 22.3 to  25.4 s
 34.6 to  36.6 s
 46.5 to  50.3 s
 53.6 to  56.2 s
```

<details markdown="1">
<summary>The code of this run</summary>

Example (`docs_site/examples/pipeline_localize_events.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""When a red square is on the screen of a made-up video, as the model of `localize_events` answers."""
# runs-on: gpu

import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from senselab.pipelines import localize_events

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
asked = {
    "instruction": "List every interval in which one of the labels below occurs.",
    "labels": {"red square": "a red square is on the screen"},
}
sl.use(config=sl.RunConfig(settings={"pipelines": {"localize_events": asked}}))
results = sl.run(localize_events.build(), sl.Dataset.from_records([{"id": "clip", "inputs": {"video": Path(video)}}]))
found = results.outputs("segments")["clip"]
print("The model found:")
for label, start, end in zip(found.label, found.start_ns, found.end_ns, strict=True):
    print(f"{start / 1e9:5.1f} to {end / 1e9:5.1f} s  {label}")
print("The square was drawn:")
for event in json.loads(Path(reference).read_text("utf-8"))["events"]:
    print(f"{event['start_s']:5.1f} to {event['end_s']:5.1f} s")
```

Output, recorded by a run on `Linux` on `2026-12-30T22:32:33+00:00`: senselab `598fcbb4372d` (built from `598fcbb4372d`), dataset revision `427e01a65937`; calls: `signal.merge_windows` v`2` on `numpy` v`2` (`cpu`); `video.localize_events` v`1` on `vllm` v`7` (`cuda`, model `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695`); `signal.resample` v`5` on `numpy-sinc` v`5` (`cpu`); `signal.channels` v`2` on `numpy` v`3` (`cpu`); `multimodal.demux` v`2` on `pyav` v`4` (`cpu`); `video.standardize` v`2` on `libx264` v`4` (`cpu`); `signal.crop` v`4` on `pyav` v`4` (`cpu`); `signal.windows` v`2` on `pyav` v`2` (`cpu`).

</details>

### What `localize_events` gives

Input: `video` (Video).

| Output | What it measures | Units |
|---|---|---|
| `segments` (Intervals) | Experimental, not for event times: the labeled events the model finds over the whole video. Many events are missed and times are rough. | `start_ns`/`end_ns`, integer nanoseconds on the video's clock. |
| `points` (Events) | Experimental, not for event times: the model's instants of the labels declared as points; instants of one label at most `gap_s` apart become one, at the first. | `time_ns`, integer nanoseconds on the video's clock. |
| `failed` (Intervals) | The windows without a result, each labeled with why, such as a clip too long for the model; empty when every window has one. A window whose answer could not be read is not in it: its events are missing. The run warns with the number of such windows, and `unread_windows(results)` of `senselab.pipelines.localize_events` names each. The answer is stored, so the same window gets it again: look at it yourself, or run with another `length_s` or `hop_s`, which cuts others. A segment can span a window in `failed` when `gap_s` is wider than the hole the window leaves. | `start_ns`/`end_ns`, integer nanoseconds on the video's clock. |

### Running `localize_events` over a folder

```python
from pathlib import Path

import senselab as sl
from senselab.pipelines import localize_events

batch = sl.Pipeline("localize_events_over_files")
small = batch.add(sl.video.Standardize(profile="transient", resolution=640), video=batch.map(batch.input("video", "list[Video]")))
found = batch.add(localize_events.build(sl.RunConfig(settings={'pipelines': {'localize_events': {'instruction': 'List every interval in which one of the labels below occurs.', 'labels': {'red square': 'a red square is on the screen'}}}})), video=small.out.video)
batch.output(segments=found.out.segments, points=found.out.points, failed=found.out.failed)
files = sorted(Path("videos").glob("*.mp4"))
dataset = sl.Dataset.from_records([{"id": p.stem, "inputs": {"video": str(p)}} for p in files])
results = sl.run(batch, dataset)
segments = results.outputs("segments")  # by record id; a fault stands in for a record that failed
```

### Limits of `localize_events`

- The answers come from a language model: check them against human annotation before use.
- With the default model, in 54 public landscape clips at 640x360, 43 of 140 starts were within a second (17 to 19 by chance), 54 events had no answer, and 7 of 66 answers were made up: they neither start within a second of an event nor touch one. The start of a clip's first event was found in 26 of 54 clips, a later one's 17 of 86 times. The run says nothing on whether the model reports events that are absent, and the model may have been trained on these clips ([#883](https://github.com/sensein/senselab/issues/883)). These are the pipeline's results, which join answers up to `gap_s` apart; `video.localize_events` has the model's own.
- The pipeline keeps the source size: its `Standardize` step gets no `resolution`, and its config cannot set one. In made-up landscape clips of 7 and 14 seconds, far fewer starts were right at 960x540 than at 640x360, so a larger video can be reduced first with `sl.video.standardize(video, profile="transient", resolution=640)`. Real clips did not show this: at 960x540 slightly more events had both edges within a second.
- Also measured on made-up clips only: in long windows, what is seen late in a window is placed too early, by a few seconds; the packaged rate and window length were not measured for this.

<details markdown="1">
<summary>For developers: the exact graph</summary>

```text
pipeline localize_events
  input video: Video
  node standardize: video.standardize v2 params {"audio_channels": null, "audio_rate": null, "fps": null, "profile": "transient", "resolution": null, "resolution_mode": "fit", "resolution_multiple": null}
    video <- input.video
  node demux: multimodal.demux v2 params {"stream": null}
    video <- standardize.video
  node mono: signal.channels v2 params {"channels": [], "op": "mean"}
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
  node segments: signal.merge_windows v2 params {"gap_s": 1, "min_duration_s": 0, "score": null}
    elements <- gather localize_events.segments
    windows <- clips.extents
  node points: signal.merge_windows v2 params {"gap_s": 1, "min_duration_s": 0, "score": null}
    elements <- gather localize_events.points
    windows <- clips.extents
  output segments <- segments.merged
  output points <- points.merged
  output failed <- segments.absent
```

</details>

<a id="speech_pii"></a>

## `speech_pii`

**Research need:** Share video or audio recordings of speech with the words that identify a person removed. **It does not remove every name.** A word that the recognizer does not write is not searched. In three meetings of four people that was 21 % of the words spoken. The pipeline also silences speech with no written word near it and speech of several people at once, whatever is said there, and even so 60 % of the unwritten words stayed audible. The identifier, Gemma 4 31B (`google/gemma-4-31B-it-qat-w4a16-ct`) with its packaged instruction, is asked for what the HIPAA Safe Harbor rule lists: names of people, places smaller than a state, dates, ages over 89, contact details, ID numbers, employers, schools, and institutions, rare conditions, and other things that single a person out. It can miss a person. Countries and states are left in on purpose; other companies and characters of fiction are not asked for.

Takes the soundtrack of each video, transcribes it, places every word in time, finds the words that identify a person, and silences them. Finds who speaks when, and silences speech that was not written. Needs a GPU for the identifier model.

<div class="side-by-side" markdown="1">
<div markdown="1">

**The plan**

```mermaid
flowchart TB
  accTitle: The steps of speech_pii
  s0(["Your video"])
  s1["Take the soundtrack"]
  s2["Mix it to one channel, at the rate the models take"]
  s3["Write down what is said"]
  s4["Find when each word is said"]
  s5["Find the words that identify a person"]
  s6["Silence both in the soundtrack"]
  s7["Find who speaks when"]
  s8["Find speech that was not written down"]
  s9(["The soundtrack with that speech silenced"])
  s10(["Where it was silenced"])
  s11(["The identifying words that were found"])
  s12(["What was said, word by word"])
  s13(["Speech that was not written down, and people talking at once"])
  s0 --> s1
  s1 --> s2
  s2 --> s3
  s3 --> s4
  s4 --> s5
  s5 --> s6
  s2 --> s7
  s7 --> s8
  s4 --> s8
  s8 --> s6
  s6 --> s9
  s6 --> s10
  s5 --> s11
  s4 --> s12
  s8 --> s13
```

</div>
<div markdown="1">

**What ran**, from the provenance of the run below

```mermaid
flowchart TB
  accTitle: What one run of speech_pii did
  s0(["Your video"])
  s1["Take the soundtrack<br/><small>multimodal.demux</small>"]
  s2["Mix it to one channel, at the rate the models take<br/><small>signal.channels</small><br/><small>signal.resample</small>"]
  s3["Write down what is said<br/><small>audio.speech_to_text</small><br/><small>whisper-large-v3-turbo</small>"]
  s4["Find when each word is said<br/><small>audio.align</small><br/><small>Qwen3-ForcedAligner-0.6B</small>"]
  s5["Find the words that identify a person<br/><small>text.pii_spans</small><br/><small>gemma-4-31B-it-qat-w4a16-ct</small>"]
  s6["Find who speaks when<br/><small>audio.diarize</small><br/><small>diar_streaming_sortformer_4spk-v2</small>"]
  s7["Find speech that was not written down<br/><small>audio.unwritten_speech</small>"]
  s8["Silence both in the soundtrack<br/><small>audio.redact</small><br/><small>audio.mask_spans</small>"]
  s9(["The soundtrack with that speech silenced"])
  s10(["Where it was silenced"])
  s11(["The identifying words that were found"])
  s12(["What was said, word by word"])
  s13(["Speech that was not written down, and people talking at once"])
  s0 --> s1
  s1 --> s2
  s2 --> s3
  s3 --> s4
  s4 --> s5
  s2 --> s6
  s4 --> s7
  s6 --> s7
  s5 --> s8
  s7 --> s8
  s8 --> s9
  s8 --> s10
  s5 --> s11
  s4 --> s12
  s7 --> s13
```

</div>
</div>

**Tasks it uses:** [`multimodal.demux`](tasks/multimodal.demux.html), [`signal.channels`](tasks/signal.channels.html), [`signal.resample`](tasks/signal.resample.html), [`audio.speech_to_text`](tasks/audio.speech_to_text.html), [`audio.align`](tasks/audio.align.html), [`text.pii_spans`](tasks/text.pii_spans.html), [`audio.redact`](tasks/audio.redact.html), [`audio.diarize`](tasks/audio.diarize.html), [`audio.unwritten_speech`](tasks/audio.unwritten_speech.html), [`audio.mask_spans`](tasks/audio.mask_spans.html)

**Helps answer:** [What private information is present, and how is it removed?](questions/private-information/index.html), [What was said, and when?](questions/what-was-said/index.html)

### One run of `speech_pii`

A public video in which a man says his name: what is found, and where the sound is silenced.

**Note: recorded with another `numpy` environment lock; recorded with another `numpy-sinc` environment lock; recorded with backend `transformers` v`13`; this build has v`14`; recorded with another `transformers` environment lock.**

```text
Hi, my name is [PERSON], as of Cumberland descent. Now, the Cumberland dialect is a sort of mixture of all Norse, all English, various Celtic languages like Cumberland and Pictish, things like that. And you can draw a lot of parallels between it and modern nordic languages like norwegian so we say ganyan where in english you would say go home but modern norwegian you'd say go again um so today i was going to read the a couple of entries from my diary from four or five years ago which harked back to an older time in my life when i was a lyle burn so
  0.0 to   2.9 s  silenced: PERSON
```

<details markdown="1">
<summary>The code of this run</summary>

Example (`docs_site/examples/pipeline_speech_pii.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""A public video in which a man says his name: what is found, and where the sound is silenced."""
# runs-on: gpu (about 43 GB of GPU memory)

from pathlib import Path

from huggingface_hub import hf_hub_download
from senselab.pipelines import speech_pii

import senselab as sl

video = hf_hub_download(
    "sensein/senselab-examples",
    "video/wikitongues_simon_45s.mp4",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
results = sl.run(speech_pii.build(), sl.Dataset.from_records([{"id": "talk", "inputs": {"video": Path(video)}}]))
text = results.outputs("transcript")["talk"].content
spans = results.outputs("spans")["talk"]
for label, start, end in sorted(zip(spans.label, spans.start, spans.end, strict=True), key=lambda s: -s[1]):
    text = f"{text[:start]}[{label}]{text[end:]}"  # from the last to the first, so that the places stay right
print(text)
masked = results.outputs("masked")["talk"]
for label, start, end in zip(masked.label, masked.start_ns, masked.end_ns, strict=True):
    print(f"{start / 1e9:5.1f} to {end / 1e9:5.1f} s  silenced: {label}")
```

Output, recorded by a run on `Linux` on `2026-12-30T22:32:45+00:00`: senselab `598fcbb4372d` (built from `598fcbb4372d`), dataset revision `427e01a65937`; calls: `audio.mask_spans` v`1` on `numpy` v`1` (`cpu`); `multimodal.demux` v`2` on `pyav` v`4` (`cpu`); `audio.redact` v`3` on `numpy` v`3` (`cpu`); `text.pii_spans` v`1` on `vllm` v`3` (`cuda`, model `google/gemma-4-31B-it-qat-w4a16-ct@52f3f65bc7a02d555763bc923bd1d9094898219d`); `audio.align` v`1` on `qwen-aligner` v`6` (`cuda`, model `Qwen/Qwen3-ForcedAligner-0.6B@c7cbfc2048c462b0d63a45797104fc9db3ad62b7`); `signal.resample` v`5` on `numpy-sinc` v`5` (`cpu`); `signal.channels` v`2` on `numpy` v`3` (`cpu`); `audio.speech_to_text` v`1` on `transformers` v`13` (`cuda`, model `openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9`); `audio.unwritten_speech` v`1` on `numpy` v`1` (`cpu`); `audio.diarize` v`2` on `sortformer` v`2` (`cuda`, model `nvidia/diar_streaming_sortformer_4spk-v2@84edd514b8ef68004c10086918cd62f2148cbd59`).

</details>

### What `speech_pii` gives

Input: `video` (Video).

| Output | What it measures | Units |
|---|---|---|
| `audio` (Audio) | The soundtrack with identifying words masked. | Audio samples. |
| `masked` (Intervals) | Where the soundtrack was masked, by category. | `start_ns`/`end_ns`, integer nanoseconds. |
| `spans` (TextSpans) | The identifying spans of the transcript. | Character offsets. |
| `transcript` (Transcript) | What was said, word by word on the video's timeline. | Text; each word has a span, `start_ns`/`end_ns`, integer nanoseconds. |
| `gaps` (Intervals) | Where someone speaks and no word was written (`UNRECOGNIZED_SPEECH`), whether masked or not. Absent (`not-requested`) with `mask_unwritten: none`: such speech was then not looked for. | `start_ns`/`end_ns`, integer nanoseconds; `duration_s` in s. |
| `overlaps` (Intervals) | Where several people speak at once (`OVERLAPPED_SPEECH`), whether masked or not. Absent as `gaps` is. | `start_ns`/`end_ns`, integer nanoseconds; `duration_s` in s. |

### Running `speech_pii` over a folder

```python
from pathlib import Path

import senselab as sl
from senselab.pipelines import speech_pii

batch = sl.Pipeline("speech_pii_over_files")
small = batch.add(sl.video.Standardize(profile="transient", resolution=640), video=batch.map(batch.input("video", "list[Video]")))
found = batch.add(speech_pii.build(), video=small.out.video)
batch.output(audio=found.out.audio, masked=found.out.masked, spans=found.out.spans, transcript=found.out.transcript, gaps=found.out.gaps, overlaps=found.out.overlaps)
files = sorted(Path("videos").glob("*.mp4"))
dataset = sl.Dataset.from_records([{"id": p.stem, "inputs": {"video": str(p)}} for p in files])
results = sl.run(batch, dataset)
audio = results.outputs("audio")  # by record id; a fault stands in for a record that failed
```

### Limits of `speech_pii`

- When the recognizer hears nothing, nothing is searched. All speech that the diarizer finds is then in `gaps`, and is silenced unless `mask_unwritten` leaves it. When the diarizer finds none either, the sound comes back as it was. The run warns of each recording in which nothing was silenced, and has an `unplaced` event of the alignment step: `no word to place`.
- Empty `gaps` and `overlaps` do not say that nothing is left: they hold what the diarizer heard, and it misses speech too.
- The diarizer is `nvidia/diar_streaming_sortformer_4spk-v2`: anyone can download it, and commercial use is allowed. It was chosen for that, not as the best. It tells at most four people apart; what it does with more was not measured here. `diarize_model` names another, as `pyannote/speaker-diarization-community-1`, which needs a sign-up: accept its terms on the Hugging Face Hub and give your token as `HF_TOKEN`, or the run stops before any work.
- The two diarizers in four recordings of two meetings (78 minutes, four people): Sortformer silenced 41 % of the unwritten words and pyannote 40 %; in one meeting 63 and 57 %, in the other 24 and 27 %. With the names, 11.6 and 10.2 % of the written words were silenced. Two meetings do not say which is better, and Sortformer was trained on meetings of the same collection. Neither was measured here on children, disordered voices, or recordings at home.
- An `align_model` that writes the words it hears in place of the recognizer's, such as `pasketti-phonetic`, is refused before the run: names would not be found in them.
- A recording with words whose language could not be told is refused. The language is a setting of the whole run, `pipelines.speech_pii.language` in the run config: run the refused recordings alone, with that set. About one in four single short sentences of children was refused when this was measured; set it from the start when all recordings are in one language you know.
- A recording whose transcript was cut off at the model's limit is refused, as words in the missing part would not be masked. No setting accepts it: shorten the audio.
- The mask is wide on purpose, as the time of a word can be wrong. It runs from the end of the word before to the start of the word after, whoever speaks (`expand_to_neighbors`), and 0.3 s further on both sides (`pad_s`).
- The wide mask costs other words. In meetings at a table microphone, with 2 % of the words masked, it silenced 19 % of the others, against 15 % without `expand_to_neighbors`. With segments of 30 s and not 10 s it was 32 and 29 %.
- A word that the aligner gives no time silences its whole segment. That was 2 % of the words of read English and 34 % in those meetings, most often short words and where people talk at once. A long segment with one such name is silent as a whole: of a public video of 182 s, 83 s were silenced for 8 finds, some of them no names, 55 of the 83 for one segment of 57 s.
- Some of a masked word can stay audible. In those meetings 2.4 % of the masked words did so in part, and 0.7 % were wholly outside the mask; with segments of 30 s 3.8 and 1.5 %. Of 9,467 words of read English none did. These numbers are for right transcripts with right segments.
- A word that the recognizer does not write is not searched. In three whole meetings, each recorded in two ways, 14,236 words were spoken. For 2,959 (21 %) the default recognizer wrote nothing: 1,512 of them were spoken while someone else spoke, and 1,022 were neither that nor a sound such as `mm` or `yeah`. For 865 (6 %) it wrote another word, which can still be marked, such as `Fransana` for Francina.
- `mask_unwritten` silences speech that was not written: `gaps` is speech with no word within 0.3 s (`unwritten_margin_s`), `overlaps` is speech of several people at once, and `both` is the default. Silenced for at least half of their length were 14 % of the unwritten words by `gaps`, 28 % by `overlaps`, and 40 % by both. Most of the others lie under a word that was written. It costs 765 s of 6,788, about 15 % of all speech, and 9 % of the written words. The diarizer found half of the time in which people spoke at once. These numbers are with pyannote as the diarizer, and the margin was chosen on these meetings.
- With `mask_unwritten: none` no diarizer runs or is needed, and nobody looks for speech that was not written: `gaps` and `overlaps` say so (`not-requested`), and are not empty lists.
- Of the 8,880 words of those meetings that were compared, all of them written as they were said, 117 (1.3 %) would stay audible at least in part if they were masked, and 68 (0.8 %) wholly: the aligner put 27 at another place in the segment, 7 were spoken outside it, and for 34 the same word was said by someone at the masked place, so the count may be wrong for them.
- In those meetings people in the room were named 12 times. In both recordings of each, 10 were silent, and 2 were audible in part in one of the two. Two countries and a company were named once each and stayed audible, as did characters (Garfield three times, a T-Rex once) in 7 of their 8 places. No person outside the room was named, so how often such a name is missed was not measured. A person should listen to the result before it is shared.
- No setting of the pipeline marks more kinds: `family` only names a speech task whose own words are left in. To mark all places and companies, call `text.pii_spans` with a `profile` of your own on the `transcript`, and `audio.redact` with its spans. That was not measured.
- A small part of what the recognizer left out is masked all the same: where more than 5 s as loud as speech are in no segment, they are masked whole, labeled `UNRECOGNIZED_SPEECH`. A name in a segment too short for its text, or out of order with a neighbor, is masked from the segment before to the one after. `mask_doubtful_times` turns both off. In those meetings they silenced 58 s more of 6,788, 12 of them speech. A segment with a wrong time that is long enough for its text is not found.
- [A run config](#settings) changes the mask: `expand_to_neighbors: False` masks a word only at its own times, widened by `pad_s`, which left 10 % of the masked words in those meetings audible in part. `pad_s`, `fill` (`silence` or `bleep`, with `bleep_hz`) and `align_model` are set there too. The lineage of the `audio` holds what was used.

<details markdown="1">
<summary>For developers: the exact graph</summary>

```text
pipeline speech_pii
  input video: Video
  node demux: multimodal.demux v2 params {"stream": null}
    video <- input.video
  node mono: signal.channels v2 params {"channels": [], "op": "mean"}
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
  node redact: audio.redact v3 params {"bleep_hz": null, "expand_to_neighbors": true, "fill": "silence", "mask_doubtful_times": true, "pad_s": 0.3}
    audio <- demux.audio
    spans <- pii.spans
    transcript <- align.transcript
  node turns: audio.diarize v2 model nvidia/diar_streaming_sortformer_4spk-v2@84edd514b8ef68004c10086918cd62f2148cbd59 params {"max_speakers": null, "min_speakers": null, "num_speakers": null}
    audio <- rate.series
  node unwritten: audio.unwritten_speech v1 params {"margin_s": 0.3}
    turns <- turns.turns
    transcript <- align.transcript
  node mask: audio.mask_spans v1 params {"bleep_hz": null, "fill": "silence", "pad_s": 0}
    audio <- demux.audio
    spans <- [redact.masked, unwritten.gaps, unwritten.overlaps]
  output audio <- mask.audio
  output masked <- mask.masked
  output spans <- pii.spans
  output transcript <- align.transcript
  output gaps <- unwritten.gaps
  output overlaps <- unwritten.overlaps
```

</details>

<a id="sweep_events"></a>

## `sweep_events`

**Research need:** Experimental, not for event times: look for the events you can see with a larger model than `localize_events` uses. What `glimmer` adds over guessing is fewer made-up answers, hardly more starts.

Cuts the video into windows of 14 s, asks Muse Glimmer 1.5 for the events in each, from 4 pictures a second and without the sound, and joins the answers on the video's timeline.

<div class="side-by-side" markdown="1">
<div markdown="1">

**The plan**

```mermaid
flowchart TB
  accTitle: The steps of sweep_events
  s0(["Your video"])
  s1["Take the soundtrack (this model does not use it)"]
  s2["Cut it into pieces"]
  s3["Ask the model which events each piece shows"]
  s4["Join the answers on the video's timeline"]
  s5["Place each answer on the video's timeline"]
  s6(["Events with a start and an end"])
  s7(["Events at one instant"])
  s8(["Each piece's own answers"])
  s9(["Pieces that got no answer"])
  s0 --> s1
  s0 --> s2
  s2 -->|for each piece| s3
  s1 --> s3
  s3 --> s4
  s3 --> s5
  s4 --> s6
  s4 --> s7
  s5 --> s8
  s4 --> s9
```

</div>
<div markdown="1">

**What ran**, from the provenance of the run below

```mermaid
flowchart TB
  accTitle: What one run of sweep_events did
  s0(["Your video"])
  s1["Take the soundtrack (this model does not use it)<br/><small>multimodal.demux</small>"]
  s2["Cut it into pieces<br/><small>signal.windows</small><br/><small>signal.crop</small>"]
  s3["Ask the model which events each piece shows<br/><small>video.localize_events, 5 times</small><br/><small>Muse-Glimmer-1.5-30B</small>"]
  s4["Join the answers on the video's timeline<br/><small>signal.merge_windows</small>"]
  s5["Place each answer on the video's timeline<br/><small>signal.place</small>"]
  s6(["Events with a start and an end"])
  s7(["Events at one instant"])
  s8(["Each piece's own answers"])
  s9(["Pieces that got no answer"])
  s0 --> s1
  s0 --> s2
  s1 --> s3
  s2 --> s3
  s3 --> s4
  s3 --> s5
  s4 --> s6
  s4 --> s7
  s5 --> s8
  s4 --> s9
```

</div>
</div>

**Tasks it uses:** [`multimodal.demux`](tasks/multimodal.demux.html), [`signal.windows`](tasks/signal.windows.html), [`signal.crop`](tasks/signal.crop.html), [`video.localize_events`](tasks/video.localize_events.html), [`signal.merge_windows`](tasks/signal.merge_windows.html), [`signal.place`](tasks/signal.place.html)

**Helps answer:** [What is in the video, and when do events happen?](questions/events-in-video/index.html)

### One run of `sweep_events`

When a red square is on the screen of a made-up video, as Muse Glimmer 1.5 answers.

**Note: recorded with another `numpy` environment lock.**

```text
The model found:
 11.3 to  13.5 s  red square
 22.5 to  25.3 s  red square
 34.8 to  36.8 s  red square
 46.5 to  50.0 s  red square
 53.8 to  56.0 s  red square
The square was drawn:
 11.2 to  13.7 s
 22.3 to  25.4 s
 34.6 to  36.6 s
 46.5 to  50.3 s
 53.6 to  56.2 s
```

<details markdown="1">
<summary>The code of this run</summary>

Example (`docs_site/examples/pipeline_sweep_events.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""When a red square is on the screen of a made-up video, as Muse Glimmer 1.5 answers."""
# runs-on: gpu

import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from senselab.pipelines import sweep_events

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
asked = {
    "instruction": "List every interval in which one of the labels below occurs.",
    "labels": {"red square": "a red square is on the screen"},
}
sl.use(config=sl.RunConfig(settings={"pipelines": {"sweep_events": asked}}))
results = sl.run(sweep_events.build(), sl.Dataset.from_records([{"id": "clip", "inputs": {"video": Path(video)}}]))
found = results.outputs("segments")["clip"]
print("The model found:")
for label, start, end in zip(found.label, found.start_ns, found.end_ns, strict=True):
    print(f"{start / 1e9:5.1f} to {end / 1e9:5.1f} s  {label}")
print("The square was drawn:")
for event in json.loads(Path(reference).read_text("utf-8"))["events"]:
    print(f"{event['start_s']:5.1f} to {event['end_s']:5.1f} s")
```

Output, recorded by a run on `Linux` on `2026-12-30T22:26:56+00:00`: senselab `598fcbb4372d` (built from `598fcbb4372d`), dataset revision `427e01a65937`; calls: `signal.merge_windows` v`2` on `numpy` v`2` (`cpu`); `video.localize_events` v`1` on `glimmer` v`1` (`cuda`, model `meta-models/Muse-Glimmer-1.5-30B@4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`); `multimodal.demux` v`2` on `pyav` v`4` (`cpu`); `signal.crop` v`4` on `pyav` v`4` (`cpu`); `signal.windows` v`2` on `pyav` v`2` (`cpu`); `signal.place` v`3` on `numpy` v`3` (`cpu`).

</details>

### What `sweep_events` gives

Input: `video` (Video).

| Output | What it measures | Units |
|---|---|---|
| `segments` (Intervals) | Experimental, not for event times: the labeled events the model finds over the whole video; answers of one label up to `gap_s` apart are joined. A window in `failed` adds none. | `start_ns`/`end_ns`, integer nanoseconds on the video's clock. |
| `points` (Events) | Experimental, not for event times: the model's instants of the labels declared as points. | `time_ns`, integer nanoseconds on the video's clock. |
| `unjoined` (Intervals) | The model's segments of every window, before joining. | As `segments`. |
| `failed` (Intervals) | The windows without a valid answer, each labeled with the cause. Nothing is known about events in them. A segment can span a window in `failed` when `gap_s` is wider than the hole the window leaves. | `start_ns`/`end_ns`, integer nanoseconds on the video's clock. |

### Running `sweep_events` over a folder

```python
from pathlib import Path

import senselab as sl
from senselab.pipelines import sweep_events

batch = sl.Pipeline("sweep_events_over_files")
small = batch.add(sl.video.Standardize(profile="transient", resolution=640), video=batch.map(batch.input("video", "list[Video]")))
found = batch.add(sweep_events.build(sl.RunConfig(settings={'pipelines': {'sweep_events': {'instruction': 'List every interval in which one of the labels below occurs.', 'labels': {'red square': 'a red square is on the screen'}}}})), video=small.out.video)
batch.output(segments=found.out.segments, points=found.out.points, unjoined=found.out.unjoined, failed=found.out.failed)
files = sorted(Path("videos").glob("*.mp4"))
dataset = sl.Dataset.from_records([{"id": p.stem, "inputs": {"video": str(p)}} for p in files])
results = sl.run(batch, dataset)
segments = results.outputs("segments")  # by record id; a fault stands in for a record that failed
```

### Limits of `sweep_events`

- The answers come from a language model: check them against human annotation before use.
- What `glimmer` adds over guessing is fewer made-up answers, hardly more starts. On 24 short public videos with 59 events, a guess every four seconds without looking gets 35 starts within a second, but 64 of its 122 answers are made up. `glimmer` got 32 to 39 in four runs that differ only in `seed`, with 12 to 19 of 64 to 70 made up. The default backend got 19, with 3 of 31 made up, and 26, with 6 of 51, in the windows of `sweep_events`. Less the share that as many evenly spaced answers get, that is 14 points for the guess, 30 to 41 for `glimmer`, and 20 and 24 for the default backend.
- Do not use the `glimmer` backend for event counts or times without checking them. It was tested on those 24 videos only (17 to 29 seconds, one label each, some of them from the train split), not on long recordings, clinic or lab video, or `points`.
- The `glimmer` backend hears no sound and is slow. In `sweep_events` it is asked about one window at a time: 49 GPU seconds for a window of 14 seconds, about 3.5 GPU minutes for a minute of video (default backend: 6 seconds), and up to two minutes to start.
- The same video can give clearly different events with another `seed`: only 12 of the 24 videos got the same answers in all four runs. 26 of the 59 starts were found in every run, 18 in some and 15 in none, and 9 of the 25 places where an event was made up came back in every run. A second run finds a few more, and what both give can still be made up.
- The `glimmer` backend needs a GPU with about 79 GB of memory, such as an H100, and an NVIDIA driver for CUDA 13 (580 or later; tested with 620 only). A smaller GPU is refused. It uses a development build of vLLM; if its environment can no longer be built, see [#995](https://github.com/sensein/senselab/issues/995).
- Muse Glimmer comes with a use policy besides its license: read the model's entry in the catalogue first.
- An event that crosses the edge of two windows can come back as two.
- Use `localize_events` for events that are heard, or for a first look at many recordings.

<details markdown="1">
<summary>For developers: the exact graph</summary>

```text
pipeline sweep_events
  input video: Video
  node demux: multimodal.demux v2 params {"stream": null}
    video <- input.video
  node windows: signal.windows v2 params {"align": "time", "hop_s": null, "length_s": 14, "min_tail_s": 0, "tail": "pin"}
    series <- input.video
  node clips: signal.crop v4 params {"pad_s": 0}
    series <- input.video
    spans <- windows.windows
  node localize_events: video.localize_events v1 model meta-models/Muse-Glimmer-1.5-30B@4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa params {"audio_tolerance_s": 0.05, "fps": "4", "instruction": "List every interval in which one of the labels below occurs.", "labels": [{"definition": "a red square is on the screen", "name": "red square"}], "max_new_tokens": 2048, "min_window_s": 4, "point_labels": [], "prompt": {"head": "You are watching {win} seconds of a recording, with its soundtrack. Time in this clip starts at 0.0 seconds and ends at {win} seconds.", "head_without_audio": "You are watching {win} seconds of a silent recording. Time in this clip starts at 0.0 seconds and ends at {win} seconds.", "points": "Except: {points} are instants, not intervals. Report each occurrence of them as one item whose start_s equals its end_s, the moment it happens, for example {{\"label\": \"{point}\", \"start_s\": 0.4, \"end_s\": 0.4}}.", "rules": "Rules:\n- Report every separate occurrence as its own item; the same label may occur several times, and different labels may occur in the same clip.\n- start_s and end_s are seconds from the start of this clip, between 0.0 and {win}, with one decimal; end_s is after start_s.\n- Use only the labels listed above, spelled exactly.\n- Any stream may be absent, silent, frozen or distorted in part or all of this clip; judge each label only from the evidence actually present in the stream it refers to, what is seen for something visible and what is heard for a sound.\n- If nothing from the list occurs in this clip, reply with an empty list: []\nReply with only a JSON list and no other text, for example [{{\"label\": \"{example}\", \"start_s\": 2.5, \"end_s\": 6.0}}]", "version": 3}, "reply_resolution_s": 0.1, "strict": false}
    video <- map clips.clips
    audio <- demux.audio
  node segments: signal.merge_windows v2 params {"gap_s": 0, "min_duration_s": 0, "score": null}
    elements <- gather localize_events.segments
    windows <- clips.extents
  node points: signal.merge_windows v2 params {"gap_s": 0, "min_duration_s": 0, "score": null}
    elements <- gather localize_events.points
    windows <- clips.extents
  node place: signal.place v3
    elements <- gather localize_events.segments
    spans <- clips.extents
  output segments <- segments.merged
  output points <- points.merged
  output unjoined <- place.placed
  output failed <- segments.absent
```

</details>

<a id="voice_activity"></a>

## `voice_activity`

**Research need:** Find where anyone is speaking in a recording, for talk time or to cut out silence.

Averages the channels of each recording and resamples it to the rate the diarization takes, whatever form it has. Then it diarizes it and merges every speaker's turns into one track of voice.

<div class="side-by-side" markdown="1">
<div markdown="1">

**The plan**

```mermaid
flowchart TB
  accTitle: The steps of voice_activity
  s0(["Your recording"])
  s1["Mix it to one channel, at the rate the models take"]
  s2["Find who speaks when"]
  s3["Join all speakers' turns"]
  s4(["Where anyone is speaking"])
  s0 --> s1
  s1 --> s2
  s2 --> s3
  s3 --> s4
```

</div>
<div markdown="1">

**What ran**, from the provenance of the run below

```mermaid
flowchart TB
  accTitle: What one run of voice_activity did
  s0(["Your recording"])
  s1["Mix it to one channel, at the rate the models take<br/><small>signal.channels</small><br/><small>signal.resample</small>"]
  s2["Find who speaks when<br/><small>audio.diarize</small><br/><small>diar_streaming_sortformer_4spk-v2</small>"]
  s3["Join all speakers' turns<br/><small>signal.spans</small>"]
  s4(["Where anyone is speaking"])
  s0 --> s1
  s1 --> s2
  s2 --> s3
  s3 --> s4
```

</div>
</div>

**Tasks it uses:** [`signal.channels`](tasks/signal.channels.html), [`signal.resample`](tasks/signal.resample.html), [`audio.diarize`](tasks/audio.diarize.html), [`signal.spans`](tasks/signal.spans.html)

**Helps answer:** [Who is speaking, and when?](questions/who-is-speaking-and-when/index.html), [How is the speech produced: rate, pauses, articulation?](questions/speech-rate-and-pauses/index.html)

### One run of `voice_activity`

Where anyone is speaking in a conversation of two people.

```text
  0.4 to   2.9 s  someone speaks
  4.5 to   5.5 s  someone speaks
  6.7 to   9.6 s  someone speaks
  9.8 to  15.5 s  someone speaks
 17.0 to  17.8 s  someone speaks
 18.2 to  18.9 s  someone speaks
 19.5 to  20.8 s  someone speaks
 22.1 to  24.2 s  someone speaks
 26.2 to  27.2 s  someone speaks
 28.2 to  31.9 s  someone speaks
 32.2 to  33.3 s  someone speaks
 33.4 to  35.4 s  someone speaks
 36.2 to  37.1 s  someone speaks
 38.5 to  39.0 s  someone speaks
 39.6 to  41.4 s  someone speaks
28.2 s of speech
```

<details markdown="1">
<summary>The code of this run</summary>

Example (`docs_site/examples/pipeline_voice_activity.py`), reading the public [sensein/senselab-examples](https://huggingface.co/datasets/sensein/senselab-examples) dataset at a pinned commit:

```python
"""Where anyone is speaking in a conversation of two people."""
# runs-on: cpu

from pathlib import Path

from huggingface_hub import hf_hub_download
from senselab.pipelines import voice_activity

import senselab as sl

conversation = hf_hub_download(
    "sensein/senselab-examples",
    "audio/conversation_two_speakers.flac",
    repo_type="dataset",
    revision="427e01a65937e8b0996a038afb9178a8ea3b8332",
)
recordings = sl.Dataset.from_records([{"id": "conversation", "inputs": {"audio": Path(conversation)}}])
results = sl.run(voice_activity.build(), recordings)
voice = results.outputs("voice")["conversation"]
for start, end in zip(voice.start_ns, voice.end_ns, strict=True):
    print(f"{start / 1e9:5.1f} to {end / 1e9:5.1f} s  someone speaks")
print(f"{sum(voice.end_ns - voice.start_ns) / 1e9:.1f} s of speech")
```

Output, recorded by [CI run](https://github.com/sensein/senselab/actions/runs/53281290186) on `2027-01-02T09:59:02+00:00`: senselab `fef9474bce5c` (built from `fef9474bce5c`), dataset revision `427e01a65937`; calls: `signal.spans` v`2` on `numpy` v`1` (`cpu`); `audio.diarize` v`2` on `sortformer` v`2` (`cpu`, model `nvidia/diar_streaming_sortformer_4spk-v2@84edd514b8ef68004c10086918cd62f2148cbd59`); `signal.resample` v`5` on `numpy-sinc` v`5` (`cpu`); `signal.channels` v`2` on `numpy` v`3` (`cpu`).

</details>

### What `voice_activity` gives

Input: `audio` (Audio).

| Output | What it measures | Units |
|---|---|---|
| `voice` (Intervals) | Where any voice is present: the union of all speaker turns. | `start_ns`/`end_ns`, integer nanoseconds. |

### Running `voice_activity` over a folder

```python
from pathlib import Path

import senselab as sl
from senselab.pipelines import voice_activity

batch = sl.Pipeline("voice_activity_over_files")
mono = batch.add(sl.signal.Channels(op="mean"), series=batch.map(batch.input("audio", "list[Audio]")))
rated = batch.add(sl.signal.Resample(target_rate=16000), series=mono.out.channels)
found = batch.add(voice_activity.build(), audio=rated.out.series)
batch.output(voice=found.out.voice)
files = sorted(Path("recordings").glob("*.wav"))
dataset = sl.Dataset.from_records([{"id": p.stem, "inputs": {"audio": str(p)}} for p in files])
results = sl.run(batch, dataset)
voice = results.outputs("voice")  # by record id; a fault stands in for a record that failed
```

### Limits of `voice_activity`

- Refuses a recording whose channels cancel each other, as their average is silence.

<details markdown="1">
<summary>For developers: the exact graph</summary>

```text
pipeline voice_activity
  input audio: Audio
  node mono: signal.channels v2 params {"channels": [], "op": "mean"}
    series <- input.audio
  node rate: signal.resample v5 params {"target_rate": 16000}
    series <- mono.channels
  node diarize: audio.diarize v2 params {"max_speakers": null, "min_speakers": null, "num_speakers": null}
    audio <- rate.series
  node spans: signal.spans v2 params {"duration_s": null, "gap_s": null, "label": "voice", "op": "union"}
    spans <- [diarize.turns]
  output voice <- spans.spans
```

</details>

<a id="settings"></a>

## Changing a pipeline's settings

A run config holds them under the pipeline's name:

```python
import senselab as sl
from senselab.pipelines import speech_pii

mask = {"pad_s": 0.5, "expand_to_neighbors": False}
sl.use(config=sl.RunConfig(settings={"pipelines": {"speech_pii": mask}}))
results = sl.run(speech_pii.build(), sl.Dataset.files("videos", kind="video"))
```

`build` reads the settings, so call it after `sl.use`, or give it the run config: `speech_pii.build(config)`. A setting
the pipeline does not have is refused, and so is a run whose run config gives a pipeline in it other settings than it
was built with. A run config without settings of the pipeline leaves it as it was built. The lineage of a result has the
values that were used.

## Building your own

`sl.Pipeline` chains any tasks. This one mixes each recording to mono,
resamples it to 16 kHz and transcribes it. It is written for one recording, and `sl.run` over a dataset runs it once for
each:

```python
import senselab as sl

pipeline = sl.Pipeline("transcribe_at_16k")
audio = pipeline.input("audio", "Audio")
mono = pipeline.add(sl.signal.Channels(op="mean"), series=audio)
rated = pipeline.add(sl.signal.Resample(target_rate=16000), series=mono.out.channels)
asr = pipeline.add(sl.audio.SpeechToText(), audio=rated.out.series)
pipeline.output(transcript=asr.out.transcript)
assert not sl.validate(pipeline)
results = sl.run(pipeline, sl.Dataset.files("recordings"))
```

`sl.validate(pipeline)` checks the graph, port types included, without running anything.

A pipeline with more than one input says which of them come from the records: declare those as lists and wrap them,
`pipeline.map(pipeline.input("audio", "list[Audio]"))`. Every other input is one value for all records, given as
`sl.run(pipeline, recordings, inputs={"name": value})`.
