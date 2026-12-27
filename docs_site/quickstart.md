# Quick start

This script writes a one-second tone, resamples it from 16 kHz to 8 kHz with one call, then runs the same task
over a one-record dataset. It needs no model download and no GPU. CI runs this exact file on every pull request.

<!-- generated: quickstart -->

Run it from a checkout with `uv run python docs_site/quickstart.py`. The first call takes longer than the rest,
because senselab starts its worker. `result.reused` says whether a call's result came from the store.

## The same pattern for every task

Every task is called the same way: inputs first, then params by keyword, then optionally `model=` and
`backend_params=`. A path to a file is read for you.

```python
import senselab as sl

transcript = sl.audio.speech_to_text("interview.wav", language="en").outputs["transcript"]
turns = sl.audio.diarize("interview.wav", num_speakers=2).outputs["turns"]
```

These two download their models on first use; `audio.diarize`'s default model is gated (see [Install](install.html)).

Both of these models take mono audio at 16 kHz. Convert another recording first:

```python
import senselab as sl

mono = sl.signal.channels("interview_stereo.wav", op="mean").outputs["channels"]
audio = sl.signal.resample(mono, target_rate=16000).outputs["series"]
transcript = sl.audio.speech_to_text(audio, language="en").outputs["transcript"]
```

## Many recordings

This gives a table of who spoke when in every recording of a folder:

```python
import senselab as sl

recordings = sl.Dataset.files("recordings")
results = sl.audio.Diarize().map(recordings, convert=True)
results.table("turns").to_csv("turns.csv")
```

`turns.csv` has a line for each turn, with the recording, its start and end in seconds and the speaker.

The model takes mono sound at 16 kHz. **`convert=True` averages the channels of each recording and resamples it.** Without
it, a run with a stereo recording or another rate is refused before anything starts, and the error counts the forms it
found. It is never done unasked, because two channels may be two speakers. If each channel of your recordings holds one
speaker, take the channels one by one instead, with `sl.signal.Channels(op="select", channels=("ch0",))` and then `ch1`.
A recording whose channels cancel each other completely is refused. If they cancel in part, the average is only quieter,
and nothing says so ([#1069](https://github.com/sensein/senselab/issues/1069)).

If one recording needs it, all go through the same two steps. A recording that is mono at 16 kHz comes out with every
sample unchanged, but it counts as a new input: add a stereo file to a folder you have already run, and the others are
computed once more. If no recording needs it, `convert=True` changes nothing. `convert=True` is for one task over sound
files; it is refused for a model whose rate senselab does not know. It is not for `audio.turn_taking`, which needs one
speaker in each of two channels. `sl.evaluation.compare` takes `convert=True` too, and converts to what each model takes.

A pipeline runs several tasks over each recording. Here the same two steps are written out, and share their stored
results with the run above:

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
```

A pipeline without these steps is refused in the same way when its first step reads a recording that its model does not
take. Not seen before the run is sound that a step makes, such as the sound of a video: there each recording fails by
itself, and `results.failures` says why.

`sl.Dataset.files` takes the sound files of a folder at all levels. It takes a pattern (`"recordings/**/*.wav"`) or a list of files too, and `kind="video"` takes videos. A file is known by
its content, so a text file or a picture beside the recordings does no harm. A message says how many files were taken
and left out, and `recordings.ignored` names the ones left out. If a sound file cannot be opened, the run is refused and
names it; `sl.run(pipeline, recordings, allow_ignored=True)` goes on without it. A linked folder is not entered and stops
the run in the same way; a linked file is read. Sound in M4A, as phones record it, is not read directly yet
([#1051](https://github.com/sensein/senselab/issues/1051)): take it with `kind="video"`, and `multimodal.demux` gives
the sound. A folder with both WAV and M4A needs two runs for now.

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

`results.outputs("turns")` gives the whole output of each record by its id, held as JSON, unlike a single call's, which
are objects ([#791](https://github.com/sensein/senselab/issues/791)). A record
that failed has a fault in place of its output, and `results.failures` lists them. It also lists a group that was
computed without one of its records, or without one element of it such as a single clip, because a value could not be
made at that time (`ComputedWithout`). Keep such a result: `results.groups` and `results.outputs` hold it like any
other. To take the value in, start the same run again once the cause is gone; only what is missing is computed, and the
group is computed anew if there is a value now. Two cases are not listed yet, and only the lineage shows them: a step
before the group that takes an absent value itself and gives a result for the recording, and a second step over the same
group that takes the first one's absent result.

A video file that cannot be read as one is no failure: its record has an `Absent` output with the cause `unreadable`,
which is stored. `results.left_out` lists each such file by record and input, for any pipeline, with what each group
went without; where a step reads several files of a record and cannot tell which it was, the line says "an input". The
printed `results` say how many records have such a file.

A wav, mp4, mov, mkv or webm file says in its header how long it is. When one ends before that, as after a copy that
stopped, its result is of the part that is there: the run warns once, and `results.cut_inputs` lists each such file by
record and input, with the bytes it states and holds. Not seen are: a cut mpegts, avi or other file, a live webm or a
streamed wav that states no length, a fragmented mp4 that ends between two parts, and a wav that lacks only a few
hundred bytes and holds other data before its samples. An mp4 cut before its index cannot be read at all, and is in
`results.left_out`. A run opened again from its directory looks at the files as they are now, and does not list one that
is gone, was moved or was replaced. Recordings opened in Python are not listed after a run is opened again. The run's
warning names only the first three and counts the rest, so for the whole list ask for `results.cut_inputs` in the same
session.

```python
import senselab as sl

results = sl.audio.Diarize().map(sl.Dataset.files("recordings"), convert=True)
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
