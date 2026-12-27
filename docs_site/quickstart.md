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

The models here take mono 16 kHz audio. Convert another recording first:

```python
import senselab as sl

mono = sl.signal.channels("interview_stereo.wav", op="mean").outputs["channels"]
audio = sl.signal.resample(mono, target_rate=16000).outputs["series"]
transcript = sl.audio.speech_to_text(audio, language="en").outputs["transcript"]
```

## Many recordings

`sl.Dataset.files` takes the sound files of a folder at all levels, and a pipeline runs over them. It mixes each
recording to mono and resamples it to 16 kHz before `audio.diarize`, so stereo and 44.1 kHz files work:

```python
import senselab as sl

dataset = sl.Dataset.files("recordings")

pipeline = sl.Pipeline("who_speaks")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
mono = pipeline.add(sl.signal.Channels(op="mean"), series=audio)
rated = pipeline.add(sl.signal.Resample(target_rate=16000), series=mono.out.channels)
turns = pipeline.add(sl.audio.Diarize(), audio=rated.out.series)
pipeline.output(turns=turns.out.turns)
results = sl.run(pipeline, dataset)
```

It takes a pattern (`"recordings/**/*.wav"`) or a list of files too, and `kind="video"` takes videos. A file is known by
its content, so a text file or a picture beside the recordings does no harm. A message says how many files were taken
and left out, and `dataset.ignored` names the ones left out. If a sound file cannot be opened, the run is refused and
names it; `sl.run(pipeline, dataset, allow_ignored=True)` goes on without it. A linked folder is not entered and stops
the run in the same way; a linked file is read. Sound in M4A, as phones record it, is not read directly yet
([#1051](https://github.com/sensein/senselab/issues/1051)): take it with `kind="video"`, and `multimodal.demux` gives
the sound. A folder with both WAV and M4A needs two runs for now.

A tree laid out like [BIDS](https://bids.neuroimaging.io), such as `study/sub-01/audio/sub-01_task-read_audio.wav`,
has its own reader: `sl.Dataset.layout(Path("study"))` gives each file its subject and task. It reads only that
shape (`sub-<label>/`, an optional `ses-<label>/`, a datatype folder, then `key-value_suffix.ext`), so a plain folder
is refused. The file's suffix (`_audio`, `_video`) names the input, and only `.wav` and `.flac` are read unless
you pass `extensions=`, such as `extensions=(".mp4",)` for video.

## Reading the results

A run's outputs are keyed by record id and held as JSON, unlike a single call's, which are objects
([#791](https://github.com/sensein/senselab/issues/791)); `from_wire_form` turns one back into an object. A record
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
import csv
from collections.abc import Mapping

from senselab_core.kernel.wire import from_wire_form

import senselab as sl

dataset = sl.Dataset.files("recordings")

pipeline = sl.Pipeline("who_speaks")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
mono = pipeline.add(sl.signal.Channels(op="mean"), series=audio)
rated = pipeline.add(sl.signal.Resample(target_rate=16000), series=mono.out.channels)
turns = pipeline.add(sl.audio.Diarize(), audio=rated.out.series)
pipeline.output(turns=turns.out.turns)
results = sl.run(pipeline, dataset)

with open("turns.csv", "w", newline="") as out:
    rows = csv.writer(out)
    rows.writerow(["recording", "start_s", "end_s", "speaker"])
    for recording, output in results.outputs("turns").items():
        if not isinstance(output, Mapping):  # a fault, listed in results.failures
            continue
        turns = from_wire_form(output)
        for start, end, speaker in zip(turns.start_ns, turns.end_ns, turns.label, strict=True):
            rows.writerow([recording, start / 1e9, end / 1e9, speaker])

for failed, fault in results.failures:
    if fault.type == "ComputedWithout":  # a group that has its result
        print(fault.message)
    else:  # a record, or a group that has none
        print("failed", getattr(failed, "id", failed), fault.message)
for gone in results.left_out:  # such as "input 'video' of 'visit1': unreadable (tiles[0].tiles)"
    print(gone)
```

Next: the [task list](tasks.html), or [Concepts](concepts.html) for what happens underneath.
