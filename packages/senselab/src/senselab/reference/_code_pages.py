"""Markdown of the plan, run, executor, dataset-object and profile reference pages and the LibriSpeech example.

Every entry is read from the code: signatures and docstrings through `inspect`, profile keys from the packaged
profiles, the example's dataset terms from the benchmark manifest and its model from the packaged catalogue.
"""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, get_args

from senselab_core.kernel.dataset import Dataset as DatasetProtocol
from senselab_core.kernel.dataset import InputManifest, Record
from senselab_core.kernel.plan import LogicalPlan, plan_hash
from senselab_core.runtime import planner, sound_files
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.execution import results as results_module
from senselab_core.runtime.execution import run as run_module
from senselab_core.runtime.execution.events import RunStatus
from senselab_core.runtime.execution.warm import PoolSession, worker_classes
from senselab_core.runtime.execution.warm import substrate_of as pool_substrate
from senselab_core.runtime.fetch import DataManifest
from senselab_core.runtime.layers import packaged_file
from senselab_core.runtime.profiles import ExecutionProfile, packaged_profiles
from senselab_core.runtime.site_placement import PlacementAnswer, PlacementRequest

import senselab
from senselab import evaluation
from senselab._api import facade, safe_summary
from senselab._api.packaged import CATALOGUE
from senselab._api.sound_files import write_audios
from senselab.evaluation.conditions import Kind
from senselab.evaluation.plausibility import FlagRow
from senselab.evaluation.resampling import DEFAULTS, rare_failures
from senselab.evaluation.results import AGREEMENT_CAVEAT, DisagreementRow, Estimate, ItemRow, PairRow, ScoreRow
from senselab.evaluation.robustness import RUNS_CAVEAT, CheckRow
from senselab.evaluation.tools import ToolRow
from senselab.reference import _api
from senselab.reference._render import BADGES, _require_root, exit_checks, table

PLAN_REFERENCE = "plans.html"
"""The page of the plan reference, which the other pages link to."""


def plans_page() -> str:
    """Return the plan reference: `plan`, `Plan`, `Plan.run`, `Plan.explain`, `resume` and the logical plan."""
    return f"""{BADGES["2x"]}

{_api.module_summary(planner)}

A plan has two parts. The logical plan is the graph with every resolution it runs under: pinned models, profile
slices, the input manifest, the input binding and the reuse policy. It holds nothing about where or how it runs, and
its hash is the run id, the same on every host. The placement is where each node runs under an execution profile on
this host: backend, stack, env, device, batch size and resource class. Two plans of one task over one dataset under
different profiles have one hash and differ in their placement alone.

## Planning

{_api.entry("senselab.plan", facade.plan)}
{_api.entry("senselab_core.runtime.planner.plan", planner.plan)}
## `Plan`

{_api.doc(planner.Plan)}

Fields: {_api.field_names(planner.Plan)}.

{_api.members(planner.Plan, ("run", "explain"))}
## Resuming

{_api.entry("senselab.resume", facade.resume)}
{_api.entry("senselab_core.runtime.planner.resume", planner.resume)}
## The logical plan

{_api.doc(LogicalPlan)}

Fields: {_api.field_names(LogicalPlan)}.

{_api.entry("plan_hash", plan_hash, level=3)}
The input manifest a plan holds:

{_api.doc(InputManifest)}

Fields: {_api.field_names(InputManifest)}.
"""


def _results_text() -> str:
    """Return the reference of what `compare` returns."""
    return "\n".join(
        f"### `{result.__name__}`\n\n{_api.doc(result)}\n\n{_api.members(result, ('to_dict', 'to_frame'))}"
        for result in (evaluation.Comparison, evaluation.Comparisons)
    )


def _comparison_text() -> str:
    """Return the reference of `compare`, its settings and its result."""
    rows = "\n".join(
        f"### `{row.__name__}`\n\n{_api.doc(row)}\n\nFields: {_api.field_names(row)}.\n"
        for row in (ScoreRow, Estimate, PairRow, DisagreementRow, ItemRow, ToolRow)
    )
    settings = evaluation.Resampling()
    return f"""## Comparing tools

How well a tool does what it says changes with the recordings. `senselab.evaluation.compare` runs several tools on your
own recordings and says how each did, how sure that is, and what became of every recording.

```python
import senselab as sl

recordings = sl.Dataset.from_records(
    {{"id": name, "entities": {{"speaker": speaker}}, "inputs": {{"audio": path}}}} for name, speaker, path in my_files
)
result = sl.evaluation.compare(
    {{
        "whisper": sl.audio.SpeechToText(),  # a packaged task
        "mine": my_function,                 # called with the path of each recording; returns its text
        "vendor": {{"rec-01": "good morning"}},  # outputs you already have, by record id
    }},
    recordings,
    metric=sl.metrics.Wer(),
    references={{"rec-01": "good morning", "rec-02": "how are you"}},
    group="speaker",
)
print(result)
result.to_frame("disagreements")  # the recordings to listen to first
```

Without `references` the tools are compared with each other only. {AGREEMENT_CAVEAT}

`group` names the person of each recording. An interval says how far the value could move with other people, so without
`group` there is none; if every recording is of a different person, say `group=sl.evaluation.ONE_RECORDING_EACH`.
There is none either for fewer than {settings.min_groups} people, or when fewer than {settings.min_differing} of them
have another value than the rest.

An interval cannot know of people who are not in your data. {rare_failures()}
That was measured with small errors on everybody else, for a tool's value and for its difference from a tool that does
not fail on those people. Look at `largest group` in the print: it is the part of a tool's errors (of its correct finds,
for a metric such as F1), or of the difference between two tools, that one person makes.

A function is called with the recording's inputs: one in place, several by name. When its arguments have other names,
say which input each reads: `sl.evaluation.Tool(my_function, bind={{"path": "audio"}})`. It runs in your own process,
one recording at a time, on a copy of the inputs. A tool that fails on a recording, or that this host cannot run, is
counted beside its value and does not stop the others. A function that never returns cannot be stopped from outside:
give it a time limit of its own, or press Ctrl-C, which ends the comparison.

A failed recording is left out of a tool's value, so values over different recordings cannot be compared; the print
says how many each value leaves out. To compare two tools, read their row in `differences`, which is over the recordings
both scored. `shared` is over those all the tools scored, and one tool that fails often leaves few of them. To count a
failure as an empty output instead, set `sl.evaluation.CompareSettings(failed="nothing_found")`.

To compare by several metrics on the same outputs, give them by name, such as
`metric={{"recall": sl.metrics.SpanF1(measure="recall"), "precision": sl.metrics.SpanF1(measure="precision")}}`. The
tools run once, and the result is a `Comparisons`.

What a metric does not show is for you to look at. `Wer` divides by the words of the reference, so it has no value for a
recording where nobody speaks: words a tool invents on silence are not in it.

The print shows the types of errors, not their messages, which can hold paths or text; those are in `items`. The outputs
are in `outputs`. When the metric is a task, the references and outputs it read are also written as plain text under
`runs/<hash>/private/` in the senselab cache, in a directory only you can open, whatever `store` is set to.

The time in `tools` is that of computing, without loading a task's model, and depends on how many recordings were
computed at once. It is not a speed test.

{_api.entry("senselab.evaluation.compare", evaluation.compare)}
### `CompareSettings`

{_api.doc(evaluation.CompareSettings)}

By default nothing is bound, `port` is the one output the metric can take, and `between_tools` is on without
`references` and off with them.

### `Resampling`

{_api.doc(evaluation.Resampling)}

Defaults: {", ".join(f"`{name}` {value}" for name, value in settings)}.

### `ONE_RECORDING_EACH`

Given as `group`: every recording is of a different person.

### `Tool`

{_api.doc(evaluation.Tool)}

{_results_text()}
{rows}
"""


def _robustness_text() -> str:
    """Return the reference of `check_robustness`, its recordings, its settings and its result."""
    rows = "\n".join(
        f"### `{row.__name__}`\n\n{_api.doc(row)}\n\nFields: {_api.field_names(row)}.\n" for row in (CheckRow, FlagRow)
    )
    made = "\n\n".join(
        table(["condition", "what it is"], [(f"`{c.name}`", c.about) for c in evaluation.conditions(kind)])
        for kind in get_args(Kind)
    )
    defaults = ", ".join(f"`{n}` {v}" for n, v in evaluation.CheckSettings() if not isinstance(v, Mapping))
    return f"""## Checking that tools run

`senselab.evaluation.check_robustness` runs each tool on recordings of many kinds and says on which it ran, refused,
gave an absent result, failed, or did not end in time. {RUNS_CAVEAT} For that, use `compare`.

```python
import senselab as sl

result = sl.evaluation.check_robustness({{"qc": sl.signal.Qc(), "mine": my_function}}, "audio")
print(result)
result.to_frame("items")  # one row per tool and recording, with the reason in full
```

`"audio"` and `"video"` stand for the recordings below, which are generated when the check runs. The voices are only
like speech and the videos show no person: a tool may well find nothing in them. To try your own recordings, give a
dataset as for `compare`. To add one, such as a file to download or another language, give a list:
`[*sl.evaluation.conditions("audio"), sl.evaluation.Condition("mine", "my microphone", "audio", make)]`, where `make` is
called with a directory and returns the path of the file. One whose `make` fails is `not_run`, and the others are tried.
A task whose input is a list needs a dataset whose records hold a list; on one value it is refused before any tool runs.

{made}

`stereo` and `six_channels` hold copies of one channel. The Ogg file holds the same sound each time, but not the same
bytes, as the format numbers each stream at random.

A tool refuses a recording when its error says so: a function does it by raising
`senselab_worker.faults.ContentFault("why")`. Any other error is `failed`. When one recording breaks a task for the
others, they are run again without it, on a new worker, so they keep their results. The recording is found by halves,
and each new worker loads the model again: about 6 times for one such recording in 16, and 30 when most are. Errors
never end a tool early; one that runs into the time limit, or whose worker dies, `end_after` times is given up. The
print says `too slow` for the status `stopped` and `not tried` for `not_run`.

Every tool runs twice, and the second run computes everything again, but for recordings that were stopped or broke the
worker. `differs` is no fault in a tool that draws random numbers. Two outputs whose numbers are within `same_rel` of
the largest are the `same`.

A flag is a hint to look at an output, and does not say it is wrong. It comes from the type of the output: a time
outside the recording, a value outside the range of its unit or of `ranges`, a number that is missing without a reason,
no reason for no result, or the same answer for every recording. Finding nothing or zeros in all of them, or one label
for all, such as a language, is not flagged. A tool without flags can still be wrong.

A task's call that never returns is ended by stopping its worker, about a minute after the time limit on this host.
A function is stopped in this process, on the main thread; one that waits inside compiled code is
stopped when that returns, and one that catches every error and starts over is never stopped.

On recordings of your own, a `Condition` you made among them, the print shows the types of errors, not their messages,
which can hold paths or text; those are in `items`. The outputs and the records of the runs are not kept unless you give
a `directory`.

{_api.entry("senselab.evaluation.check_robustness", evaluation.check_robustness)}
{_api.entry("senselab.evaluation.conditions", evaluation.conditions)}
### `Condition`

{_api.doc(evaluation.Condition)}

### `SoundRecipe`

{_api.doc(evaluation.SoundRecipe)}

### `PictureRecipe`

{_api.doc(evaluation.PictureRecipe)}

### `CheckSettings`

{_api.doc(evaluation.CheckSettings)}

Defaults: {defaults}.

### `RobustnessCheck`

{_api.doc(evaluation.RobustnessCheck)}

{_api.members(evaluation.RobustnessCheck, ("to_dict", "to_frame"))}
{rows}
"""


def _few_of_a_label() -> str:
    """Return the table of how often an interval of a classifier misses, by the people of the rarer label."""
    measured = DEFAULTS["few_of_a_label"]
    areas = [f"AUROC {area:.2f}" for area in measured["auroc"]]
    header = [
        "people of the rarer label",
        *(f"{what}, {a}" for what in ("one classifier", "difference") for a in areas),
    ]
    return table(
        header,
        [
            [str(people), *(f"{100 * share:.1f}" for share in (*one, *measured["difference"][people]))]
            for people, one in measured["one"].items()
        ],
    )


def _delong_missed() -> str:
    """Return the table of how often DeLong's bounds miss, by the rows of the rarer label."""
    rows = [[str(n), *(f"{100 * s:.1f}" for s in shares)] for n, shares in DEFAULTS["delong"]["missed"].items()]
    return table(["rows of the rarer label", "AUROCs up to 0.97", "one AUROC of 0.99"], rows)


def _delong_and_holm_text() -> str:
    """Return the reference of DeLong's comparison and of Holm's adjustment."""
    return f"""{_api.entry("senselab.evaluation.delong", evaluation.delong)}
### `DeLongSettings`

{_api.doc(evaluation.DeLongSettings)}

Defaults: {", ".join(f"`{name}` {value}" for name, value in evaluation.DeLongSettings())}. With fewer rows of a label
the bounds are too narrow. This is how often, in %, nominal 95 % bounds missed the true difference on made-up data, at
worst; it should be 5 %:

{_delong_missed()}

Even with {evaluation.DeLongSettings().min_each} or more rows of each label, 95 % bounds can miss the true difference in
about 8 % of cases rather than 5 %. That holds up to a true AUROC of 0.97. At 0.99 against 0.95 it was about 12 %.
Nearer to 1 it was not measured and is likely more.

### `DeLong`

{_api.doc(evaluation.DeLong)}

{_api.properties(evaluation.DeLong, ("notes",))}

{_api.members(evaluation.DeLong, ("to_dict",))}
## Several comparisons

{_api.entry("senselab.evaluation.holm", evaluation.holm)}
### `HolmAdjustment`

{_api.doc(evaluation.HolmAdjustment)}

{_api.members(evaluation.HolmAdjustment, ("to_dict",))}
"""


def _predictions_text() -> str:
    """Return the reference of the table, the split check, the classification report and the comparison of two."""
    settings = evaluation.Resampling()
    return f"""## The table

### `Table`

{_api.doc(evaluation.Table)}

{_api.members(evaluation.Table, ("of",))}
## The split

### `Splits`

{_api.doc(evaluation.Splits)}

{_api.members(evaluation.Splits, ("from_table", "rows"))}
### `SplitViolation`

{_api.doc(evaluation.SplitViolation)}

## Classification

{_api.entry("senselab.evaluation.classification_report", evaluation.classification_report)}
### `ClassificationReport`

{_api.doc(evaluation.ClassificationReport)}

{_api.properties(evaluation.ClassificationReport, ("notes",))}

{_api.members(evaluation.ClassificationReport, ("to_dict", "to_frame"))}
### `Score`

{_api.doc(evaluation.Score)}

{_api.properties(evaluation.Score, ("lift", "normalized_lift"))}

### `LabelScore`

{_api.doc(evaluation.LabelScore)}

## Two classifiers

An interval in `classification_report` or `compare_classifiers` is for the chance in who was in the test set. It says
how far the value could move with other people and the same predictions, not with a model trained again. In a
cross-validation every model is trained on most of the same people, so the folds are not independent: an interval over
several folds can be too narrow and its p-value too small. The settings are those of `Resampling`.

There is no interval below {settings.min_groups} people, or {settings.min_label_groups} with rows of the rarest label. A
person with rows of two labels counts for both. The value itself is always given. With fewer people of a label an
interval is too narrow, the more so the better the classifier. This is how often, in %, a nominal 95 % interval missed
the true value on made-up data with two labels, for the metric with the most misses; it should be 5 %:

{_few_of_a_label()}

Even with {settings.min_label_groups} or more people of each label, a 95 % interval of one classifier can miss the true
value in about 9 % of cases rather than 5 %, and that of a difference in about 7 % of cases rather than 5 %. That holds
up to a true AUROC of 0.97. For one classifier at 0.99 it was about 15 % with 40 people and 11 % with 60; for a
difference at 0.99 it was about 9 %. AUROC misses most often, then balanced accuracy and PR-AUC. Nearer to 1 it was not
measured and is likely more.

To get an interval with fewer people, such as 25 of a label, give
`intervals=sl.evaluation.Resampling(min_label_groups=25)` and report the error of the table with it. That the minimum of
{settings.min_groups} people in all is enough was measured for error rates, and more than two labels were not measured.

{_api.entry("senselab.evaluation.compare_classifiers", evaluation.compare_classifiers)}
### `ClassifierComparison`

{_api.doc(evaluation.ClassifierComparison)}

{_api.properties(evaluation.ClassifierComparison, ("notes",))}

{_api.members(evaluation.ClassifierComparison, ("to_dict", "to_frame"))}
### `Difference`

{_api.doc(evaluation.Difference)}

{_delong_and_holm_text()}"""


def _detection_text() -> str:
    """Return the reference of `detection_report`, its settings and its result."""
    return f"""## Detected events

`metrics.interval_detection` and `metrics.event_detection` score one recording. `detection_report` scores a dataset.

{_api.entry("senselab.evaluation.detection_report", evaluation.detection_report)}
### `DetectionReport`

{_api.doc(evaluation.DetectionReport)}

{_api.properties(evaluation.DetectionReport, ("notes",))}

{_api.members(evaluation.DetectionReport, ("to_dict", "to_frame"))}
### `DetectionScore`

{_api.doc(evaluation.DetectionScore)}

### `PresenceScore`

{_api.doc(evaluation.PresenceScore)}

### `DetectionSettings`

{_api.doc(evaluation.DetectionSettings)}
"""


def _boxes_text() -> str:
    """Return the reference of `box_report` and its result."""
    return f"""## Boxes in pictures

`metrics.box_detection` scores one recording, and `compare` tools by it. `box_report` scores one tool on a dataset, with
its average precision (from 0 to 1, higher is better), for a tool whose boxes have scores.

{_api.entry("senselab.evaluation.box_report", evaluation.box_report)}
### `BoxReport`

{_api.doc(evaluation.BoxReport)}

{_api.properties(evaluation.BoxReport, ("notes",))}

{_api.members(evaluation.BoxReport, ("to_dict", "to_frame"))}"""


def _band_text() -> str:
    """Return the reference of the band suggested for `signal.group_embeddings`."""
    return f"""## The band of a grouping

{_api.entry("senselab.evaluation.choose_band", evaluation.choose_band)}
### `BandChoice`

{_api.doc(evaluation.BandChoice)}

{_api.properties(evaluation.BandChoice, ("reason", "notes"))}

{_api.members(evaluation.BandChoice, ("to_dict", "to_frame"))}
### `KnownPerson`

{_api.doc(evaluation.KnownPerson)}

### `ToCheck`

{_api.doc(evaluation.ToCheck)}
"""


def evaluation_page() -> str:
    """Return the evaluation reference: comparing and checking tools, tables of predictions, then a grouping's band."""
    return f"""{BADGES["2x"]}

`senselab.evaluation.compare` compares tools on your own recordings, and `check_robustness` says whether they run at
all on recordings of many kinds. `Table`, `Splits`, `classification_report` and `compare_classifiers` judge predictions
made anywhere.
`detection_report` scores detected events, `box_report` boxes such as those of faces. `choose_band` suggests the
setting of `signal.group_embeddings` from people you know.

{_comparison_text()}
{_robustness_text()}
{_predictions_text()}
{_detection_text()}
{_boxes_text()}
{_band_text()}"""


def runs_page() -> str:
    """Return the run reference: `run`, `Run`, `RunStatus` and `ResultSet`."""
    return f"""{BADGES["2x"]}

{_api.module_summary(run_module)}

A run is the execution of a plan, started by `Plan.run` or `senselab.run`. It runs in the background and writes
everything it does under its run directory, named by the plan hash: its plan, its input sources, its event log and its
placements. Any process can open that directory with `Run(run_dir)`, read the status, wait for the run and read its
results, whether or not it started the run.

Running a plan compiles it to a workflow of the pydra copy `senselab-core` carries; planning, `explain` and `describe`
compile nothing.

## Running

{_api.entry("senselab.run", facade.run)}
{_api.entry("senselab.use", facade.use)}
## Telling what failed

{_api.entry("senselab.safe_summary", safe_summary.safe_summary)}
{_api.doc(safe_summary.SafeSummary)}
{_api.doc(safe_summary.SafeStep)}
{_api.doc(safe_summary.SafeFault)}

## Writing sound to files

{_api.entry("senselab.write_audio", sound_files.write_audio)}
{_api.entry("senselab.write_audios", write_audios)}
{_api.doc(sound_files.AudioWriteReport)}

## `Run`

{_api.doc(run_module.Run)}

{_api.members(run_module.Run, ("wait", "results", "cancel", "status", "events", "manifest"))}
Properties:

{_api.properties(run_module.Run, ("plan", "cancelled"))}

## `RunStatus`

{_api.doc(RunStatus)}

Fields: {_api.field_names(RunStatus)}.

## `ResultSet`

{_api.doc(results_module.ResultSet)}

{_api.members(results_module.ResultSet, ("outputs", "table", "to_frame"))}
Properties:

{_api.properties(results_module.ResultSet, ("failures", "left_out", "cut_inputs", "shared", "groups"))}

## `Group`

{_api.doc(results_module.Group)}

## `OnceJob`

{_api.doc(results_module.OnceJob)}

## Resuming a run

`senselab.resume` starts a run again from its run directory by its plan hash; see the
[plan reference](plans.html#resuming).
"""


def executors_page() -> str:
    """Return the execution reference: `PoolSession`, how a profile becomes pydra worker classes and a substrate."""
    return f"""{BADGES["2x"]}

A plan runs on pydra's warm worker pool (`pydra.workers.pool.WarmPool`): long-running workers, started by a
substrate, load a backend's model once and run job after job. `Plan.run` takes a `PoolSession` its caller owns and
closes, whose workers and models stay resident from one run to the next; the session default is set with
`senselab.use(pool=..., store=...)`. With none, runs and calls use the process's default session for their profile
and store, opened on first use and closed when the process exits, so a model loaded by one call stays resident for the
next one through the profile's idle window (`pool.idle_polls` polls of `pool.poll_s`; five minutes on `laptop`).
A profile's `local` substrate starts workers as processes on this host; a `slurm` one submits one `sbatch` per
worker, with typed GPUs and never a QOS.

{_api.entry("PoolSession", PoolSession, level=2)}
{_api.entry("worker_classes", worker_classes, level=3)}
{_api.entry("substrate_of", pool_substrate, level=3)}
## Site placement

senselab holds no site scheduling policy. A group that runs on a scheduler writes its policy as a placement hook;
see [profile keys](profiles.html#site-profiles).

{_api.doc(PlacementRequest)}

{_api.doc(PlacementAnswer)}
"""


def _flatten(node: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in node.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            flat.update(_flatten(value, f"{path}."))
        else:
            flat[path] = value
    return flat


_KEY = re.compile(r"^( *)([\w-]+):")


def _comments(text: str) -> dict[str, str]:
    """Return the `#` comment above each key of a profile file, by dotted key path."""
    found: dict[str, str] = {}
    stack: list[str] = []
    pending: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            note = stripped.lstrip("#").strip()
            if "specs/" not in note and not note.startswith("Derivations:"):
                pending.append(note)
            continue
        key = _KEY.match(line)
        if key:
            depth = len(key[1]) // 2
            del stack[depth:]
            stack.append(key[2])
            if pending:
                found.setdefault(".".join(stack), " ".join(pending))
        pending = []
    return found


def _shown(value: object) -> str:
    unfilled = re.fullmatch(r"<fill: (.+)>", value) if isinstance(value, str) else None
    if unfilled:
        return f"you set: {unfilled[1]}"
    if value is None:
        return "none"
    return f"`{value}`"


def profile_rows(name: str) -> dict[str, Any]:
    """Return the packaged profile `name` as a flat mapping of dotted key path to its value in the file."""
    return _flatten(load_yaml(_profile_file(name), f"packaged profile {name}"))


def _profile_file(name: str) -> Any:  # noqa: ANN401 - a package resource
    return packaged_file("execution", name)


def _section_rows(
    values: Mapping[str, Mapping[str, Any]], meaning: Mapping[str, str]
) -> dict[str, list[tuple[str, ...]]]:
    keys = list(dict.fromkeys((*values["laptop"], *values["slurm"])))
    first: dict[str, int] = {}
    for i, key in enumerate(keys):
        first.setdefault(".".join(key.split(".")[:2]), i)
    keys.sort(key=lambda k: first[".".join(k.split(".")[:2])])
    rows: dict[str, list[tuple[str, ...]]] = {}
    for key in keys:
        rows.setdefault(key.split(".")[0], []).append(
            (
                f"`{key}`",
                _shown(values["laptop"].get(key, "-")),
                _shown(values["slurm"].get(key, "-")),
                meaning.get(key, ""),
            )
        )
    return rows


def profiles_page() -> str:
    """Return the execution profile reference: every key with its laptop value, its slurm template value and meaning."""
    laptop, slurm = (_profile_file(n).read_text("utf-8") for n in ("laptop", "slurm"))
    meaning = {**_comments(slurm), **_comments(laptop)}
    values = {n: profile_rows(n) for n in ("laptop", "slurm")}
    header = ["Key", "laptop", "slurm template"]
    rows = _section_rows(values, meaning)
    scalars = [
        (*r[:3], r[3] or meaning.get(r[0].strip("`").split(".")[0], ""))
        for section in rows.values()
        if len(section) == 1
        for r in section
    ]
    sections = [
        f"### `{top}`\n\n{meaning.get(top, '')}\n\n"
        + table(
            [*header, *(["Meaning"] if any(r[3] for r in section) else [])],
            [r if any(x[3] for x in section) else r[:3] for r in section],
        )
        + "\n"
        for top, section in rows.items()
        if len(section) > 1
    ]
    return f"""{BADGES["2x"]}

An execution profile (`execution-profile@9`) says where and how a plan runs: devices, resource classes, the substrate
that starts workers, the pool, calibration, leases and fault budgets. It is recorded with each result and never
reaches a key, so a plan has one hash under every profile. The packaged profiles are
{", ".join(f"`{p}`" for p in packaged_profiles())}. `ExecutionProfile.load(name_or_path)` reads one; a mapping or file
given with it is merged over the profile it names, a profile file may `extends:` another and then names itself,
an `exclude_nodes` list adds to the earlier layers' and never lifts a node, and an unknown key is refused.

{_api.entry("ExecutionProfile.load", ExecutionProfile.load, level=2)}
## Site profiles

senselab ships generic profiles only. The `laptop` profile runs on one machine. The `slurm` profile is a template, not
a site profile: every `<fill: ...>` in it is yours to set, and it refuses to load until none is left.

- A group writes its own site profile file: copy `slurm`, fill the values, rename it and give the file as the
  execution profile, `ExecutionProfile.load("my-site.yaml")`.
- Placement reads no scheduler. A QOS limit on submitted jobs or GPUs is invisible to it, and a run's coordinators are
  jobs too, so they count against a per-user submit limit that no placement request shows. The site's placement hook,
  a `module:callable` named in `substrate.placement_hook`, is where a group accounts for such limits: it receives a
  `PlacementRequest` and answers a `PlacementAnswer`, once per class when a run starts. Its values, over a run's
  explicit `placement` values, are the partition, time, worker cap and excluded nodes of the worker classes the run's
  pool session opens; a session opened by hand takes them as `PoolSession(..., placements=...)`. A process holds one
  default session, so a hook whose answer changes from one run to the next closes it and opens another, and the
  models it held are loaded again.
- A group shares what its runs measure by listing a shared measures root first in `calibration.measures_roots`: the
  pool's calibration (memory samples and the classes a backend ran out of memory on) is kept under the first writable
  root, so a run on any member's session places a backend from what earlier runs measured.
- There is no packaged resource table: figures for a resource come from measures made on it.
- `${{VAR}}`, `$VAR` and `${{VAR:-fallback}}` in any value are expanded from the environment when the profile loads; a
  variable that is unset or empty with no fallback refuses the profile, naming the key and the variable, and a list
  item `${{VAR:-}}` that expands empty is left out. The loaded profile records each expanded value's written form under
  `written`: a plan carries the profile's identity as written, so a run placed in one shell resumes in another whose
  variables differ.

## Keys

Values are those of the two packaged files; `-` means that file does not set the key. A key given in your profile
replaces the value.

### Single keys

{table([*header, "Meaning"], scalars)}

{chr(10).join(sections)}"""


def datasets_api_section() -> str:
    """Return the section of the datasets page on the dataset objects and their constructors."""
    return f"""## Dataset objects

A plan runs over a dataset: records of named inputs. `senselab.Dataset` holds the constructors. A plain
folder of files, or a BIDS-like tree, is read where it lies;
the records of a dataset in memory are given as rows, a mapping, a frame or Hugging Face rows.

{_api.entry("senselab.Dataset.files", senselab.Dataset.files)}
{_api.entry("senselab.Dataset.layout", senselab.Dataset.layout)}
{_api.entry("senselab.Dataset.from_records", senselab.Dataset.from_records)}
{_api.entry("senselab.Dataset.from_mapping", senselab.Dataset.from_mapping)}
{_api.entry("senselab.Dataset.from_frame", senselab.Dataset.from_frame)}
{_api.entry("senselab.Dataset.from_hf", senselab.Dataset.from_hf)}
### The dataset protocol

{_api.doc(DatasetProtocol)}

{_api.members(DatasetProtocol, ("records", "entities", "filter", "shard", "groups", "layers", "locate"))}
A record:

{_api.doc(Record)}

Fields: {_api.field_names(Record)}.
"""


EXAMPLE_STEP = "stt"
"""The scenario of the exit checks that the example is: its task, data manifest and number of utterances."""
EXAMPLE_HASH = "97b8bdc549994632929072d206841a2dc282070ad1bc6235057f3eaa43bbff47"
"""The plan hash recorded for the example by the Phase 3 exit run: `SpeechToText()` over the 1000-utterance tree."""
EXAMPLE_RUN = {
    "commit": "ab62fd60",
    "model": "openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
    "items": 1000,
    "committed": 1000,
    "interrupted_at": 421,
}
"""What the exit run recorded, with the commit it ran at: the default model it planned with, the items, the items
committed, and the items committed when the interrupted run was stopped. A test fails when the catalogue default or the
exit scenario no longer equals it, so the page is not shown against a run that is not its own."""


def example_page(root: Path | None = None) -> str:
    """Return the LibriSpeech example: fetch, lay a BIDS-like tree, `.map` a task over it, its plan and `explain()`.

    Raises:
        FileNotFoundError: no checkout holds the manifest.
    """
    root = _require_root(root)
    step = exit_checks(root)["steps"][EXAMPLE_STEP]
    items, name = step["items"], step["manifest"]
    manifest = DataManifest.load(root / "benchmarks" / "manifests" / f"{name}.yaml")
    default = CATALOGUE.default("audio.speech_to_text")
    run = EXAMPLE_RUN
    return f"""{BADGES["2x"]}

A speech-to-text plan over {items} LibriSpeech test-clean utterances: the dataset as a BIDS-like tree, the task
mapped over it, the plan and its `explain()`. Everything here is the code a user writes; the plan hash and counts are
those recorded by the Phase 3 exit run on a GPU worker.

## Data

LibriSpeech test-clean, licensed {manifest.license.expression}. {" ".join(manifest.terms.split())}

```bash
uv run senselab data fetch benchmarks/manifests/{name}.yaml
```

The archive lands in the data cache, every hash verified. `benchmarks/scale/bids_tree.py` lays the first {items}
utterances, in archive order, as `sub-<speaker>/ses-01/audio/sub-<speaker>_ses-01_task-read_run-<k>_audio.flac` under a
BIDS root. It fetches the archive itself, so this one command does both:

```bash
uv run python -c "import sys; sys.path.insert(0, 'benchmarks/scale'); import bids_tree, pathlib; \\
bids_tree.from_librispeech(pathlib.Path('work/data/librispeech-{items}'), \\
pathlib.Path('benchmarks/manifests/{name}.yaml'), {items})"
```

A tree of your own in that layout, or one a dataset profile declares, is read the same way.

## The task over the dataset

```python
from pathlib import Path

import senselab

dataset = senselab.Dataset.layout(Path("work/data/librispeech-{items}"))
task = senselab.audio.SpeechToText()

with senselab.use(execution="laptop"):
    placed = senselab.plan(task, dataset)
    print(placed.hash)
    print(placed.explain())

results = task.map(dataset)
```

`task.map(dataset)` plans the task over every record and runs it on the session's executor; the `ResultSet` it
returns holds one entry per utterance, in record order. `SpeechToText()` takes the default model of the task,
`{default.id}`, pinned at commit `{default.revision[:12]}`, licensed {default.license.expression}.

## The plan

The plan of this task over this tree has the hash

```
{EXAMPLE_HASH}
```

It is the same under the `laptop` profile and under a site profile of a group's own: the two plans differ in their
placement and nowhere else. The profile is a user file, so the example runs under the packaged `laptop` profile; a
cluster run gives its own file, copied from the `slurm` template (see [profile keys](profiles.html#site-profiles)), as
`execution=`.

## `explain()`

`explain()` prints the plan hash, the envs to build, then a line per node: its backend, stack, env, device, batch size,
resource class and partition, the licenses of its env and model, and why the placement chose them. Figures for wall
time, GPU hours and memory are labelled `measured`, with the source, or `unmeasured`, with the reason; a
resource class says how many items the result store would serve and how many compute. See
[`Plan.explain`](plans.html) for each line.

## Running it

On one GPU worker, {run["committed"]} of {run["items"]}
utterances were committed (commit `{run["commit"]}`). A run stopped with {run["interrupted_at"]} of {run["items"]}
committed, a third of the items being the target, and resumed (`senselab.resume`) served the committed items from the
store and computed only the rest, under the same plan hash. Both are in the [run reference](runs.html).
"""
