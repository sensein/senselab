# Evaluation in 2.x: comparing tools, and the port of #645

Design note for #912, #907, #908 and the classification half of #898. **State: designed, not built.** Sources: PR #645 at 3efb00c04,
`2x/phase-4` at c246897f7, and `2x/pitch-benchmark` at 9c4d47798 (unmerged).

## 1. Decision in short
- One new package, `senselab.evaluation`: plain functions, no new task, backend or kernel type. An evaluation needs all
  rows at once, joined to labels from outside the run; a task would need a new kernel type to store seconds of work.
- The first function is `compare`: several tools of one task, the user's recordings, a metric. The rest of #645 follows.
- Tools and per-recording metrics still run as tasks, so both are stored and recorded as usual. The comparison itself is
  not in the store or in `sl.tasks()`; its result records settings, seed, versions, tools and a digest of its rows.

## 2. Comparing tools (#912)
```python
result = sl.evaluation.compare(
    {
        "whisper": sl.audio.SpeechToText(),
        "crisper": sl.audio.SpeechToText("hf:nyralabs/CrisperWhisper2.0_turbo"),
        "mine": my_function,                 # called with the record's inputs, returns a Transcript
        "vendor": {"rec-01": transcript_1},  # outputs already computed, by record id
    },
    recordings,                              # any Dataset
    metric=sl.metrics.Wer(),
    references=transcripts,                  # {record id: Transcript}; None: agreement only
    group="speaker",
)  # .scores, .differences, .disagreements, .items
```

`by`, `bind`, `port` and the interval settings go in one `CompareSettings`. References and function outputs are put on
the recording's clock, which `metrics.der` and others require to agree.

**A tool** is one of three things, so a tool needs no packaging to be judged:

| tool | how it runs | what is known of it |
|---|---|---|
| a configured task (packaged, or a registered outside backend) | one `sl.run` per tool | store, provenance, faults, time |
| a Python function | in the caller's process, record by record; an exception is that record's fault | faults, wall time |
| a mapping of outputs | not run | outputs only |

A call cannot name its backend today: it follows from the model, or from the execution profile's stack preference. For
two backends that take no model, `Tool(task, stack="opensmile")` runs that tool under a copy of the session's profile
with that one preference. No kernel change.

**A metric** is a configured `metrics.*` task with ports `reference`, `hypothesis` and `metric` (WER, DER, event,
interval and span scores have them), or a function `(reference, output) -> Metric | float`. `metrics.eer` and class
labels (section 4) are not scored per recording, so they are refused here, naming what to use instead.

**What comes back**

- `scores`: per tool, the pooled value, its interval, items, groups, and the counts below. A metric with a numerator and
  denominator is pooled as the ratio of sums, as `benchmarks/harness.py` does; any other is the mean over items.
- `differences`: per pair of tools, on the items both scored, resampling whole groups with the same draws for both. The
  number of items left out is a column. No p-value here; #908 adds it, with Holm for several pairs.
- `disagreements`: items ordered by the metric between the tools' own outputs, averaged over pairs and both directions.
  It needs no reference, so it is also the list of recordings to listen to first.
- `items`: one row per tool and item: group, condition, value, numerator, denominator, outcome, seconds.

**Failures are never dropped.** Each row's outcome is `scored`, `failed`, `refused`, `absent`, `not_run` or `missing`
(no output given). All are counted per tool, with the fault class. A tool refused as a whole (license, no device) has
every item `refused` and does not stop the others. `scores` covers a tool's own scored items, so the counts stand beside
the value. `failure_value=1.0` gives failed items a value the user states; it is never assumed.

**Time and memory** come from the run. Seconds per item are the job's `started` to `finished` events; a stored result is
marked `reused` and has no time. A run's closing record gives wall time (model loading included), and on a cluster also
GPU hours and peak device memory. Host memory is not in a run's events. What is not recorded reads `None`; `compare`
does not measure again. Batches share time, so per-item seconds are for orientation.

### By recording condition
`by="setting"` names an entity or a sidecar field of the record (setting, device, age band) and repeats scores and
differences within each value, with item and group counts. A numeric column needs the user's own `edges`; senselab ships
no default bins. A measured column is a run like any other:

- `signal.qc(measures=["snr_db", "clipped_fraction"])` gives one value per recording, needs no model, and is coarse: its
  SNR is the mean frame power over that of a quiet frame.
- `audio.scene_quality` gives frames of speech activity, SNR and C50. Its model is gated.
- `evaluation.column(results, port, name, statistic)` turns either into `{record id: value}`, which `by` also takes.

People and conditions are often confounded (the noisy recordings may be the older speakers'). The result says how many
groups appear in more than one condition, and does not test one condition against another.

### Without reference labels
- **Agreement**: `references=None` gives the metric between each pair of tools, with the same intervals and counts.
- **Stability**: `stability(tools, clean, altered={"10 dB": noisy_10, ...}, metric=...)` scores each tool's output on an
  altered copy against its own output on the clean one, matched by record id. #901 will make the copies (noise,
  reverberation, level); `signal.resample` and `signal.filter` make some today, and any `Dataset` works.
- Both results are named `agreement` and `stability`, never `score`, and their text says: *agreement is not accuracy;
  tools can agree and be wrong, and a tool that always answers the same is perfectly stable.* Added noise is also not a
  recording made in the wild, where people speak differently. Only labeled recordings from there settle that.

### What is reused, and what is public
| have | use |
|---|---|
| `metrics.*` | the per-item scores, unchanged |
| `ResultSet`, run events | outputs, faults, `Absent`, time |
| `benchmarks/harness.py`, suites, manifests | stay in the repo: suites are fixed, one tool per entry, with adapters per corpus, for tracking senselab itself. Its rule for pooling moves to `senselab.evaluation` and the harness imports it, so there is one |
| calibration, `runtime/compare.py`, `tasks.json` | not used: placement cost; whether two outputs are the same; a list of tasks, on the unmerged docs branch only |
| `2x/pitch-benchmark` | its error counts become `metrics.pitch_error`; the 13-tracker study stays in the repo |

Public: `compare`, `Tool`, `column`, `stability` and the functions of section 3. Repo only: harness, suites, manifests.

### Bringing in a backend from outside today (#913)
For a first look, a function or a mapping is enough. A backend is worth writing when the tool should be stored, batched,
placed on a GPU or used in a pipeline:

1. Choose an existing task; the output must be its kernel type.
2. Write a worker module: `load(init)` builds the state, `handle(state, items, params)` returns outputs or typed faults.
3. Declare it with `@backend(task=, name=, version=, stack=, env=, devices=, worker=, requirements=, ...)`.
4. Expose `register(registry) -> None` as an entry point in the group `senselab.packages`, and install the package.
5. Choose it by its stack preference (`Tool(..., stack=)`).

What is hard: (a) an isolated environment is read only from senselab's own `data/env_locks/`, so an outside backend can
only use the host environment; (b) license records and catalog models also come only from senselab, and a second
package that returns a `Packaged` is refused; (c) there is no recipe or template, and none for running the contract
tests of `senselab_core.testing` outside. So a tool whose dependencies clash with senselab's cannot be an outside
backend yet. That is #913's work; `compare` does not wait for it, because it takes functions and mappings.

### Worked example: fundamental frequency
- **Tools.** Packaged: `audio.VoiceFeatures(features=("f0_hz",), output="track")`, whose track is FCPE's. Praat's own
  pitch track is not packaged (the `praat` backend takes pitch from FCPE), so Praat enters as a function calling
  parselmouth, which also shows the outside-tool path. parselmouth is GPL-3.0-or-later: the example's own requirement,
  not senselab's. torchaudio's estimator joins with #818.
- **Metric.** 2.x has none for pitch. `metrics.pitch_error` takes two tracks and one `measure`: `gross` (off by more
  than 20 %, over frames voiced in both), `fine` (mean absolute cents), `voicing`, `octave`. A frame the tool leaves
  unvoiced is not in `gross`, so the example always shows `voicing` beside it.
- **Lab recordings.** PTDB-TUG: 20 speakers, microphone and laryngograph, with a reference track; Open Database License,
  contents under the Database Contents License (read on its page, 2026-12-26). The example downloads a few sentences per
  speaker, not the 3.9 GB archive, and commits none. It warns that the reference is itself an estimate (RAPT on the
  laryngograph), and that senselab's voicing threshold for FCPE was chosen on this corpus, which flatters its voicing
  error. Keele was held out from that choice, but its Zenodo record says "Other (Non-Commercial)": a repo check only.
- **Noisy recordings.** No public in-the-wild set with reference pitch is known to me (not searched thoroughly). The
  example adds generated noise at stated levels to the same sentences, where the reference still holds, and says so. It
  then shows agreement, without labels, on the reader's own recordings.

## 3. The functions of #645
| #645 | 2.x |
|---|---|
| `score_classification`, `metrics` | `classification_report(table, protocol=)`; a class without examples is NaN, not None. Confusion functions are private, shared with #910 |
| `score_splits`, `EvaluationReport` | dropped: a loop over folds, and the CLI's report |
| `cluster_bootstrap_ci` | `bootstrap(table, metric, settings)` |
| paired cluster bootstrap | `bootstrap_difference(a, b, metric, settings)`, paired by item, with p |
| `holm` | `holm`; a NaN p is refused |
| `delong_test` | `delong(a, b)`; assumes independent rows, so repeated groups are refused, naming `bootstrap_difference` |
| `grouped_splits`, `nested_grouped_splits` | `make_splits(table, outer, inner=None, seed=)` with `KFold`, `Holdout`, `LeaveOneGroupOut` |
| `check_split`, `check_protocol` | `Splits.from_table(table, protocol)` |
| `tune_threshold` | `tune_thresholds(table, splits, objective)`; the grid is in `evaluation.yaml` |
| `linear_probe` | `linear_probe(table, features, splits)`; features are `{item: Embedding or vector}` |
| `event_f1` | shipped `metrics.event_detection`. Results can differ: on references at 1.0 and 1.95 s, predictions at 0.9 and 1.0 s and 1 s tolerance, #645 counts 2 hits and 2.x counts 1. Tolerance is in frames, and two empty sides score 1.0 |
| `segment_map`; events types | #910; kernel `Events` and `Intervals` |
| `AnnotationSchema`, `events_io`, `to_reproduce`, `reproduce_metrics`, `legacy_*`, CLI | dropped: 2.x has no such consumer, no CLI and no 1.x names |

Text similarity (the rest of #898) scores one record at a time, so it is an ordinary `metrics.*` task in its own PR.

## 4. The table
`Table.of(data, item=, group=, label=, score= or predicted=, split=, fold=, positive=, stratum=)` reads named columns of
a data frame, a mapping of columns or a list of rows. It is immutable, has a digest, and never guesses a column.

- `Table.from_results(results, port, labels, group)` reads `audio.classify` and `text.classify` output. Failed or absent
  items stay in the table as misses and are counted. An item with several windows is refused: the user reduces it first.
- `compare`'s `items` hold metric values, not labels, so they are a separate result with the same resampler and
  grouping.

## 5. Splits and leaks
`Splits` holds, per fold, each row's role (`train`, `val`, `test`), the inner splits, the protocol (`unseen_group` or
`seen_group`, no default), the seed and the digest of the table it was made from.

| when | refused |
|---|---|
| splits are made or read | a group on two sides under `unseen_group`; an empty side or a class missing from training; inner rows from outside the outer training part |
| `tune_thresholds`, `linear_probe` | another table's splits (digest); splits with no inner part. They read inner rows only and refit on the outer training part, so a caller cannot pass test rows to selection |
| `classification_report` | a `protocol` the table's split column does not meet; without a split column it is reported as `declared`, not `checked` |

Errors give counts, never group ids. One limit goes in the docs: senselab cannot know whether an outside model was
trained on the test people.

## 6. Seeds, few groups, and evidence
- Splits and probe require a seed; the bootstrap defaults to seed 0 and 2000 draws (`evaluation.yaml`). All are
  recorded.
- #645's coverage of a nominal 95 % interval was .659 with 8 groups at prevalence .25, .713 with 12 and .895 with 40, so
  a narrow interval from few groups misleads. Bounds (and p) are NaN with a reason below a minimum number of groups, or
  when over 5 % of draws have no value. For tables the count is of groups holding the rarest class. The minimum is the
  smallest number whose measured coverage reaches .90, measured in the PR that adds each kind of metric. A user can
  lower it, and the result says so.
- **Match with #645**: a script in `benchmarks/` runs #645 under its own lock and writes small golden files from its
  synthetic inputs. Counts, folds, thresholds and resampled rows must be equal; floats agree to a stated tolerance.
  Resampling in one batch draws the same rows as #645's loop (checked for 2, 37 and 1000 groups).
- Risk, checked first: scikit-learn 1.8.0 (#645) and 1.9.1 may give different folds. If so, only what follows from
  #645's folds is compared.
- Carried as fast tests: metrics, splits, protocol, thresholds, probe, Holm, DeLong, small bootstraps. Slow, run on a
  cluster: null coverage (1000 datasets of 2000 draws) and coverage by number of groups. Not carried: legacy, CLI,
  export and column-guessing tests.

## 7. Dependencies
`compare`, bootstrap, Holm and DeLong need numpy and scipy, already present. Splits, probe and AUROC need scikit-learn
`>=1.8` (BSD-3-Clause; joblib and threadpoolctl BSD-3-Clause, narwhals MIT; wheels for Linux, macOS and Windows). It is
a normal dependency of `senselab`, not of the core or worker, and is imported on use. 1.7 is excluded because its
shuffled grouped folds are faulty. It arrives with PR 3, not PR 1.

## 8. Pull requests
Lines are estimates (code + tests and docs). PR 3 needs only PR 1's resampler, so it can overlap PR 2.

| PR | content | lines | a user can then |
|---|---|---|---|
| 1 | `compare`: three kinds of tool, per-item metrics, outcomes, group intervals, paired differences, agreement, disagreements, time; pooling shared with the harness | 550 + 500 | compare two or more tools on their own recordings, packaged or not, labeled or not |
| 2 | `by`, `column`, `metrics.pitch_error`, the pitch example | 400 + 400 | see where each tool fails, by setting, device or measured noise |
| 3 | `Table`, split check, `classification_report` (#898, first half) | 550 + 450 | score a classifier's results, or their own table, with leaks refused |
| 4 | `bootstrap`, `bootstrap_difference`, `holm`, `delong`; closes #908 | 350 + 400 | say whether one classifier beats another |
| 5 | `make_splits`, unseen groups, nested | 450 + 450 | make splits that cannot leak a person |
| 6 | `tune_thresholds`, `linear_probe`, `Table.from_results` | 400 + 400 | tune and probe inside the training part |
| 7 | `seen_group` and several labels per item; closes #907 | 300 + 300 | judge a model on people it knows, said as such |
| 8 | `stability`, after #901; closes #912 | 200 + 250 | see how far each tool moves with noise, echo or level |

PR 1 also corrects the migration ledger line that leaves #645 on 1.x. #898's text should say that classification is a
function over a table, not a declared task. #913 is separate and can run beside all of these.

## 9. Choices that are easy to change
Three: comparisons are not stored; intervals are withheld with too few
groups; DeLong is refused on repeated people.
