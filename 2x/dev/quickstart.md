# Quick start

This script writes a one-second tone, resamples it from 16 kHz to 8 kHz with one call, then runs the same task
over a one-record dataset. It needs no model download and no GPU. CI runs this exact file on every pull request.

```python
"""Quick start: resample one recording, then run the same task over a dataset."""

import math
import struct
import tempfile
import wave
from pathlib import Path

import senselab as sl

# A one-second 440 Hz tone at 16 kHz, written with the standard library.
folder = tempfile.TemporaryDirectory()  # deleted when Python ends
tone = Path(folder.name) / "tone.wav"
with wave.open(str(tone), "wb") as out:
    out.setnchannels(1)
    out.setsampwidth(2)
    out.setframerate(16000)
    out.writeframes(
        b"".join(struct.pack("<h", round(8000 * math.sin(2 * math.pi * 440 * n / 16000))) for n in range(16000))
    )

# One call. The result holds the outputs, their identity and where the call ran.
result = sl.signal.resample(tone, target_rate=8000)
audio = result.outputs["series"]
print(audio.sampling_rate, audio.read().shape)  # 8000.0 (1, 8000)

# The same task over a dataset: one job per record, its results in a ResultSet.
dataset = sl.Dataset.from_records([{"id": "tone", "inputs": {"series": str(tone)}}])
results = sl.signal.Resample(target_rate=8000).map(dataset)
again = results.outputs("series")["tone"]  # read from the store, as the call gave it
print(again.identity == audio.identity)  # True: the same content has the same identity
```

Run it from a checkout with `uv run python docs_site/quickstart.py`. The first call takes longer than the rest,
because senselab starts its worker. `result.reused` says whether a call's result came from the store.

## The same pattern for every task

Every task is called the same way: inputs first, then params by keyword, then optionally `model=` and
`backend_params=`. A path to a file is read for you.

```python
import senselab as sl

transcript = sl.audio.speech_to_text("interview.wav", language="en").outputs["transcript"]
turns = sl.audio.diarize("interview.wav").outputs["turns"]
```

These two download their models on first use, and neither needs a sign-up.

Both of these models take mono audio at 16 kHz. Bring another recording to that form first:

```python
import senselab as sl

mono = sl.signal.channels("interview_stereo.wav", op="mean").outputs["channels"]
audio = sl.signal.resample(mono, target_rate=16000).outputs["series"]
transcript = sl.audio.speech_to_text(audio, language="en").outputs["transcript"]
```

## Which models a tool has

A tool with models lists them by name. An editor completes the names, and `model=` takes one:

```python
import senselab as sl

print(sl.audio.speech_to_text.models)
chosen = sl.audio.speech_to_text.models.Qwen3ASR
transcript = sl.audio.speech_to_text("interview.wav", model=chosen).outputs["transcript"]
```

The first line prints:

```text
name                  default  license                                sign-up  GPU       what it gives
--------------------  -------  -------------------------------------  -------  --------  --------------------------------------------
WhisperLargeV3Turbo   yes      MIT                                    no       optional  text in many languages, with times
CrisperWhisper2Turbo           nyra-health-non-commercial-research *  no       optional  verbatim text that keeps fillers and
                                                                                         repetitions, with word times
CanaryQwen                     CC-BY-4.0 AND Apache-2.0               no       optional  English text without word times, from at
                                                                                         most 40 s
Qwen3ASR                       Apache-2.0                             no       optional  text in many languages, with word times
PaskettiWord                   bigcode-openrail-m *                   no       optional  English text of children's speech, with word
                                                                                         times

The default is WhisperLargeV3Turbo. A default model is chosen because most people can use it, not
for best performance. Why this one: Its license is MIT, it needs no sign-up, and it runs on a CPU or
an NVIDIA GPU. No more accurate model is recorded here.

* A run refuses it until you accept the terms:
  CrisperWhisper2Turbo: sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"nyralabs/CrisperWhisper2.0_turbo"})))
  PaskettiWord: sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"drivendata/pasketti-word"})))

To take one: model=sl.audio.speech_to_text.models.<name>
```

A name stands for the model at one commit, so a later release of senselab may give another commit for it. To name a model
that is not in the table, write its id and commit: `model="org/name@<commit>"`. `sl.models("audio.speech_to_text")`
prints the same table and is a list of records for a program; `sl.models()` has the models of every tool.

## Look at what came out

`senselab.plotting` draws values one under the other on one time axis. It needs an extra:
`pip install 'senselab[plot]'`.

```python
import senselab as sl
from senselab.plotting import play, plot_aligned

mono = sl.signal.channels("interview.wav", op="mean").outputs["channels"]
sound = sl.signal.resample(mono, target_rate=16000).outputs["series"]
turns = sl.audio.diarize(sound).outputs["turns"]
figure = plot_aligned({"sound": sound, "who speaks": turns})
figure.savefig("interview.png")
play(sound)  # in a notebook
```

## Many recordings

This gives a table of who spoke when in every recording of a folder, whatever channels and rate each has:

```python
import senselab as sl

recordings = sl.Dataset.files("recordings")

pipeline = sl.Pipeline("who_speaks")
audio = pipeline.input("audio", "Audio")
mono = pipeline.add(sl.signal.Channels(op="mean"), series=audio)
rated = pipeline.add(sl.signal.Resample(target_rate=16000), series=mono.out.channels)
turns = pipeline.add(sl.audio.Diarize(), audio=rated.out.series)
pipeline.output(turns=turns.out.turns)
results = sl.run(pipeline, recordings)
results.table("turns").to_csv("turns.csv")
```

`turns.csv` has a line for each turn, with the recording, its start and end in seconds and the speaker.

The model takes mono sound at 16 kHz. The first two steps average the channels of each recording and resample it; a
recording that is mono at 16 kHz already comes out as it is stored. If each channel of your recordings holds
one speaker, do not average them: take them one by one, with `sl.signal.Channels(op="select", channels=("ch0",))` and
then `ch1`. A recording whose channels cancel each other completely is refused. If they cancel in part, the average is
only quieter, and nothing says so ([#1069](https://github.com/sensein/senselab/issues/1069)).

One step alone runs over a folder with `sl.audio.Diarize().map(recordings)`. A recording in a form the model does not
take then fails by itself: `results.failures` says what it has, what the model takes and which steps bring it there.

`sl.Dataset.files` takes the sound files of a folder at all levels. It takes a pattern (`"recordings/**/*.wav"`) or a list of files too, and `kind="video"` takes videos. A file is known by
its content, so a text file or a picture beside the recordings does no harm. A message says how many files were taken
and left out, and `recordings.ignored` names the ones left out. If a sound file cannot be opened, the run is refused and
names it; `sl.run(pipeline, recordings, allow_ignored=True)` goes on without it. A linked folder is not entered and stops
the run in the same way; a linked file is read. Sound in M4A, as phones record it, stops it
too, unless you ask for it:

```python
import senselab as sl

recordings = sl.Dataset.files("recordings", demux=True)
results = sl.audio.Diarize().map(recordings)
```

senselab then takes the sound out of M4A, AAC, WMA, AMR, and MKA files first, in a run of its own with `multimodal.demux`,
and one dataset holds them beside the WAV files. What is made from such a file names it: `results.lineage(...)` goes back
through `multimodal.demux`, which says the sound track that was read and the decoder, to the digest of the file. The next
time only new and changed files are decoded.

- **Several sound tracks:** the first is taken. For another one, use `kind="video"` and `sl.multimodal.Demux(stream=...)`.
- **A picture beside the sound:** it is left out. A file with a picture alone has no sound, and stops the run.
- **A broken file:** it stops the run and is named, as a broken WAV file does; `allow_ignored=True` goes on without it.
- **`.mp4` and `.webm`:** they are taken for videos, also those with sound alone: use `kind="video"`.

A tree laid out like [BIDS](https://bids.neuroimaging.io), such as `study/sub-01/audio/sub-01_task-read_audio.wav`,
has its own reader: `sl.Dataset.layout(Path("study"))` gives each file its subject and task. It reads only that
shape (`sub-<label>/`, an optional `ses-<label>/`, a datatype folder, then `key-value_suffix.ext`), so a plain folder
is refused. The file's suffix (`_audio`, `_video`) names the input, and only `.wav` and `.flac` are read unless
you pass `extensions=`, such as `extensions=(".mp4",)` for video.

## Reading the results

`results.table("turns")` gives an output of all recordings as rows: the record's id, times in seconds, then what the
output has, such as a label and scores. Each interval, event, text span or segment of a transcript is a row; sound and
embeddings have none. A table is a list of mappings, `to_csv` writes it and `pandas.DataFrame` takes it. A recording
that failed has no row, and a warning counts those. A recording without speech has no row either.

Sound that senselab stores keeps 24 bits below its peak; source files are never changed. The provenance of a step says how
far a sample of its sound moved, and so does `lineage()` of a result.

`sl.write_audios(results, "cleaned")` writes the sounds a run gave to a folder, one FLAC file each, such as
`cleaned/visit1.wav_audio.flac` for the output `audio` of the record `visit1.wav`. `sl.write_audio` writes one sound, of
a single call or of a run. Samples of a 16-bit file read back equal; others are rounded to 24 bits, or to 16 with
`bits=16`, and the report says by how much they moved. Sound above full scale is refused unless you pass `out_of_range="normalize"` or `"warn"`.

`results.outputs("turns")` gives the whole output of each record by its id, as a single call gives it: turns are an
`Intervals`, a transcript is a `Transcript`, and sound is an `Audio`. So does a loop, `for record, given in results`,
in `given.outputs["turns"]`. A value is read from the store when you ask for it, so a loop over long recordings holds
one at a time. `results.json_forms("turns")` gives the same outputs as JSON, which tasks take as inputs too.

You can read the results of a colleague's run, or of an older release, also where a task of it is not declared or has
another name now. Two limits are left. To start such a run again, first import the module that declares the task. And
what a group was computed without may name a recording whose absent value such a task had taken as it was. A record
that failed has a fault in place of its output, and `results.failures` lists them. It also lists a group that was
computed without one of its records, or without one element of it such as a single clip, because a value could not be
made at that time (`ComputedWithout`). Keep such a result: `results.groups` and `results.outputs` hold it like any
other. To take the value in, start the same run again once the cause is gone; only what is missing is computed, and the
group is computed anew if there is a value now. Two cases are not listed yet, and only the lineage shows them: a step
before the group that takes an absent value itself and gives a result for the recording, and a second step over the same
group that takes the first one's absent result.

`results.outputs` always gives a mapping, and its keys say what each value is of:

| The step runs | Such as | Read it with |
|---|---|---|
| once for each recording | `sl.audio.Diarize()` over a folder | `results.outputs("turns")["visit1.wav"]`, by the record's id |
| once for each group | `sl.signal.GroupEmbeddings(...)` added with `over="family"` | `results.outputs("groups")["f1"]`, by the group's value |
| once for all recordings | a step that gathers the outputs of every recording, such as `sl.audio.EmbeddingMean()` with `pipeline.gather(...)` | `results.outputs("mean")["all records"]` |

A step that gathers the pieces of one recording, such as its clips, runs once for each recording. `results.table` has the
same keys in its first column. A name the run does not have raises an error that lists the outputs there are.

A video file that cannot be read as one is no failure: its record has an `Absent` output with the cause `unreadable`,
which is stored. `results.left_out` lists each such file by record and input, for any pipeline, with what each group
went without; where a step reads several files of a record and cannot tell which it was, the line says "an input". The
printed `results` say how many records have such a file.

A wav, mp4, mov, mkv or webm file says in its header how long it is. When one ends before that, as after a copy that
stopped, its result is of the part that is there. The step that reads the file notes this with its result: the run warns
once at its end, and `results.cut_inputs` lists each such file by record and input, with the bytes it states and holds.
Not seen are: a cut mpegts, avi or other file, a live webm or a streamed wav that states no length, a fragmented mp4 that
ends between two parts, and a wav that lacks only a few hundred bytes and holds other data before its samples. An mp4 cut
before its index cannot be read at all, and is in `results.left_out`.

```python
import senselab as sl

results = sl.audio.Diarize().map(sl.Dataset.files("recordings"))
for turn in results.table("turns"):
    print(turn["record"], turn["start_s"], turn["end_s"], turn["label"])

for failed, fault in results.failures:
    if fault.type == "ComputedWithout":  # a group that has its result
        print(fault.message)
    else:  # a record, or a group that has none
        print("failed", getattr(failed, "id", failed), fault.message)
for gone in results.left_out:  # such as "input 'video' of 'visit1': unreadable (tiles[0].tiles)"
    print(gone)
```

Next: the [task list](tasks.html), or [Concepts](concepts.html) for what happens underneath.
