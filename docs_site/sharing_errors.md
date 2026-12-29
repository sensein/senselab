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
place in the code that raised it, and the number of the Slurm job. Names come from fixed lists: the tasks of senselab,
and the code of senselab, of the packages it installs, and of Python. Your own tools read `own tool 1`, and your own
functions, modules, and error classes read `own code`.

Record 2 is `results[2]`. It is also row 2, counted from 0, of `manifest` in `plan.json` in the run's folder, so you can
look up which recording it was. Whoever gets the summary cannot.

## What you should never send

Each of these can hold a name, a text, or a path from your data:

- An error message, a traceback, or a screenshot of one.
- `results.failures`, `run.status()`, and what `senselab status` and `senselab explain` print.
- A log, a warning, or the output of a cluster job.
- The folder of a run, or any file in it. It also holds the names of the records and the inputs.
- The hash of a run or a file: someone who has a guess at the file could check it.

senselab replaces most folders in a stored message with `<path>`, but not a file's name or a text. That is no protection.
