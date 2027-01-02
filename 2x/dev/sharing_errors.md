# Asking for help without sending your data

When a step fails on recordings you may not share, send the output of `sl.safe_summary` and nothing else.

```python
import senselab as sl

recordings = sl.Dataset.from_mapping({"first": {"series": "rec.wav"}, "second": {"series": "rec2.wav"}})
try:
    results = sl.signal.Envelope().map(recordings)
    print(sl.safe_summary(results))
except Exception as error:
    print(sl.safe_summary(error))
```

It takes the results of a run, the run, its plan, the plan's hash, or an error. A longer pipeline can print:

```text
senselab 2.0.0: done; records: 8; attempts: 1
step 1, own tool 1: 6 done, 2 failed
step 2, signal.summarize: 6 done, 2 blocked
content fault in step 1, own tool 1: python/json.decoder.JSONDecodeError at python/json.decoder:raw_decode:361 < own code; attempt 1, Slurm job 4321; records 2, 5
```

## What you can send

`sl.safe_summary` holds the version of senselab, counts, the number of each step and record, the kind of each fault, the
place in the code that raised it, and the number of the Slurm job. It names only what is published: the tasks of
senselab, and the code of senselab, of the packages it installs, and of Python, each compared with the installed files.
Your own tools read `own tool 1`, and your own functions, modules, and error classes read `own code`. If you work in a
checkout of senselab, its own code reads `senselab` without the place, as it can hold changes of yours.

The number of a record is drawn at random for the run. Which record each number stands for is in
`private/record_numbers.json` in the run's folder, so you can look up which recording failed. Keep that file.

Two things a summary does tell:

- **How many recordings you have.** Do not send it when the size of the study is itself private.
- **That something failed.** When the run was of one recording, or everyone knows which one you ran, the fault is about
  that recording.

## What you should never send

Each of these can hold a name, a text, or a path from your data:

- An error message, a traceback, or a screenshot of one.
- `results.failures`, `run.status()`, and what `senselab status` and `senselab explain` print.
- A log, a warning, or the output of a cluster job.
- The folder of a run, or any file in it. It also holds the names of the records and the inputs.
- The hash of a run or a file: someone who has a guess at the file could check it.

senselab replaces most folders in a stored message with `<path>` and most access tokens and passwords with `<secret>`, but
not a file's name or a text. That is no protection.
