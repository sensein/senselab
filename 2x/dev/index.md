# senselab

senselab extracts information from sound and video of people: who spoke and when, what they said, and how their voice
sounds; how their face and body move, and what happens around them; how good the recording is, and what in it could
identify them. You run a measure on one recording or a whole study's worth, and senselab records exactly which model
and settings produced every number.

<div class="start" markdown="1">

- [Install](install.html)
- [Quick start](quickstart.html)
- [All tasks](tasks.html)
- [Comparisons](comparisons.html)

</div>

## A first result

Install a test build into a new folder (you need [uv](https://docs.astral.sh/uv/); [Install](install.html) has the
other ways):

```bash
uv venv --python 3.13
uv pip install "senselab[torch]>=2.0.0.dev0"
```

Then print what is said in a public recording. The first run downloads the recording and the model:

```python
from huggingface_hub import hf_hub_download

import senselab as sl

audio = hf_hub_download("sensein/senselab-examples", "audio/read_speech.flac", repo_type="dataset", revision="427e01a65937e8b0996a038afb9178a8ea3b8332")
result = sl.audio.speech_to_text(audio)
transcript = result.outputs["transcript"]
print(transcript.content)
```

For a file of your own, give its path. This model takes one channel at 16 kHz; the
[quick start](quickstart.html#the-same-pattern-for-every-task) shows how to bring other recordings to that form.

## What do you want to know about a recording?

Pick a question. Its page lists the tasks that answer it, with an example. A task page then says what you get and in
which units, where the task fails, and which models you can choose, with their licenses.

<div class="grid cards" markdown="1">

-   <a id="who-is-speaking-and-when"></a>[**Who is speaking, and when?**](questions/who-is-speaking-and-when/index.html)

    Speaker turns with start and end times, voice embeddings that tell speakers apart, and scores for comparing a voice with a person's enrolled voice.

-   <a id="what-was-said"></a>[**What was said, and when?**](questions/what-was-said/index.html)

    A transcript divided into segments and words, each with its start and end time, and the word error rate against a reference transcript, or how far two recognizers' transcripts agree when there is none.

-   <a id="how-the-voice-sounds"></a>[**How does the voice sound: pitch, loudness, voice quality, breathiness?**](questions/how-the-voice-sounds/index.html)

    Fundamental frequency (pitch), intensity and loudness, jitter and shimmer, harmonics-to-noise ratio, formants, spectral slope and tilt, and openSMILE's eGeMAPS set, over the whole recording or frame by frame.

-   <a id="speech-rate-and-pauses"></a>[**How is the speech produced: rate, pauses, articulation?**](questions/speech-rate-and-pauses/index.html)

    The timing of every word and of the gaps between them, the spans where sound is present, voiced and unvoiced segment rates and lengths (eGeMAPS), formant frequencies, and in a conversation the disfluencies, the gaps and overlaps between speakers.

-   <a id="recording-quality"></a>[**How good is the recording?**](questions/recording-quality/index.html)

    Signal-to-noise ratio, room clarity (C50) and speech presence frame by frame, clipping, dropouts, flat stretches and mains hum, the sound events present, and a noise-suppressed copy of the speech.

-   <a id="emotion-and-affect"></a>[**What emotion or affect is expressed?**](questions/emotion-and-affect/index.html)

    Scores for categorical emotion labels from a speech emotion model, window by window, and the top labels per window; from a transcript's words, sentiment or emotion scores and a signed valence; from a face in a video, emotions, valence, arousal and action units; from how a voice sounds, valence, arousal, and dominance.

-   <a id="events-in-video"></a>[**What is in the video, and when do events happen?**](questions/events-in-video/index.html)

    A video embedding per clip, its soundtrack on the video's clock, sound events in that soundtrack, fixed windows and cuts on the video's timeline, still frames at scene cuts, each participant's tile in a recorded call with head pose, gaze and face movement, a description of the visible environment in a frame, and a standardized copy that every tool can seek in.

-   <a id="private-information"></a>[**What private information is present, and how is it removed?**](questions/private-information/index.html)

    The spans of a transcript that identify a person, by category, and a copy of the audio with those words silenced or bleeped, with the masked intervals.

-   <a id="preparing-recordings"></a>[**How do I prepare, cut and combine recordings for analysis?**](questions/preparing-recordings/index.html)

    Resampling, channel mixing, filtering, unit conversion, windows and cuts, putting results back on the original timeline, summaries per label, clock synchronization, gap filling and peak detection.

-   <a id="evaluating-models"></a>[**How well does a model do on my data?**](questions/evaluating-models/index.html)

    Standard error measures against a reference: word error rate, diarization error rate, equal error rate, span F1 and interval and event detection scores.

</div>

## How well does it work?

- [Comparisons](comparisons.html): how the tools for a task did on the same public data.
- [Runs on](runs_on.html): which recordings each tool ran on, and which it refused.
- [Pipelines](pipelines.html): ready-made workflows for common research needs, with their limits.

## Why senselab

- **Every number is traceable.** Each result records the input's content, the task, its settings and the exact
  model commit that produced it, so an analysis can be rerun and checked years later.
- **Results are cached by content.** Rerun an analysis and senselab reads stored results instead of recomputing
  them; renaming or moving a file does not change its identity.
- **Missing values are explicit.** A measure that cannot be computed, for example pitch in a recording with no
  voice, is marked absent with its cause, not silently dropped or set to zero.
- **Licenses are visible.** Each page says which models and tools allow commercial use. A run refuses those with
  non-commercial or unclear terms until you allow them.
- **Any dataset.** senselab reads a list of files, a table, Hugging Face rows or a BIDS-like folder tree; nothing in
  it is tied to one study.

## More

- [Concepts](concepts.html): runs, caching, timelines, absent values and licenses, in plain language.
- [What senselab sends and downloads](network.html): no usage reports; packages and models when they are needed.
- [Asking for help without sending your data](sharing_errors.html): what to send when a step fails, and what never.
- [Coming from senselab 1.x](from_1x.html): where each 1.x audio task is in 2.x.
- [API reference](api/senselab.html) and [Developer reference](dev/index.html).

## For agents and scripts

The same content is published for machines. [`llms.txt`](llms.txt) indexes the pages by question,
[`llms-full.txt`](llms-full.txt) holds them all in one file, and [`tasks.json`](tasks.json) lists every question,
task and pipeline with what each output measures, its units and time resolution, the backends with their licenses
and hardware, and an example call. In Python, `sl.tasks()` and `sl.describe("<task>")` return the call schemas.
