# Pipelines on pydra's workflow: what the trial shows, and a plan

**Worth doing: yes,** as step 2 onward below, with one change in pydra first. No stored result changes. The gain is one
form for tools and pipelines, nesting to any depth, and about 600 lines fewer, not speed. The earlier estimate in
#1124 (2,500 lines removed, 800 added) is too high.

The trial does not remove anything. It writes the graph that today's planner reads off the workflow pydra constructed,
then drives that workflow through today's runner.

## What the trial shows

**a. A tool as a pydra task class.** For `audio.diarize`, the checksum is the same configured and given a value, given a
reference, called as today, and run over a dataset. All steps of `voice_activity` and `speech_pii` have today's
checksums. Known when a tool is configured in a session: params, backend, version, model pin, `batch_formation`,
`chunk_grid`, `service`, and `run.*` profile slices. Known only when a run is planned: a `dataset.*` slice, which needs
the dataset's profile. No packaged tool in use declares one; `signal.detect_peaks` is the only one with a slice. Such
values are filled in by constructing the function a second time, after planning, which the user does not see. Device,
environment, worker, and carried values are not in the checksum. Two things must stay as they are now: output fields are
declared `Any` in the class, because pydra puts output types in the checksum, and the type is set on the lazy value.

**b. Types.** Over all 676 pairs of the 26 port types, pydra agrees with senselab on 656. It wrongly refuses 19, all with
a protocol as target (`RegularSeries` refuses itself), and wrongly accepts one, `Recording` for `Audio`, by its automatic
cast. With 15 lines for protocols and the cast off, all 676 agree. `like=` needs the lazy output's type set from its
input. A list for one item is refused by pydra; senselab only rewrites the message.

**c. Runs.** `voice_activity`, `speech_pii` (all seven steps, on stand-in backends), a route, and a pipeline with `each`,
`gather`, and `group` give today's values, order, absences, failures, and checksums; each form reuses the other's
results. An absent input is refused before the run with the same message. Pipelines nest three levels, and the inner ones'
results are reused when they were called alone first.

**Nesting limit today** is senselab's: `leaf_graph` inlines one level (`kernel/graph.py`). pydra runs three nested
workflows. A scratch function of 22 lines that flattens a graph before planning made three levels run in today's code. It
covers plain pipeline steps, not a pipeline mapped over items or one inside a route or a loop.

**d. Time** (one busy laptop, processor seconds, relative only; synthetic recordings held in memory):

| | 1,000 today | 1,000 new | 10,000 today | 10,000 new |
|---|---|---|---|---|
| write the pipeline | 0.01 | 0.46 | 0.01 | 0.47 |
| plan | 0.52 | 0.37 | 4.3 | 4.1 |
| compile or construct | 0.01 | 0.03 | 0.02 | 0.15 |
| pydra's first round | see note | 0.5 | 33 | 28 |

Note: whichever form runs first in a process pays once for imports (1.1 and 3.4 s in two runs). The first round grows
faster than the number of recordings, in both forms: pydra's `State.flatten` walks all recordings for each one. One
nested workflow for each recording costs about 20 times the flat form at 1,000 (9.2 against 0.46 s), so steps are put in
the outer workflow. Constructing must not hash the author's function: that took 5 to 12 s, because the hash walks every
library it reaches. The trial gives pydra a constructor with its own name instead.

**e. Resume.** (A script, not a committed test.) A process was stopped after the first results. A second process, given only `{step: model@revision}` and
the function, made a plan of the same hash, reused 12 finished steps, and ran the other 12. What is needed: those pins,
the function's name, and its settings. A test shows a recorded pin wins over the catalogue's.

**Checksum mode of a pipeline: none.** Only inner jobs are stored. `workflow.define(version=)` is not needed, because the
workflow is not a stored job, and `checksum=` is not needed: the trial met no case that the record does not cover.

## Gaps found

1. **A list split of two steps, then `gather`, over records** is refused by today's planner ("not itself split over a
   list"). With that check removed, pydra fails: "reads partial node ... through a splitter that cannot be expanded per
   element". The same shape works in pydra for one recording. So a pipeline of several steps cannot run on each item of a
   list, which triage needs. The trial holds it as an expected failure.
2. **An existing fault, not found by the planner:** a step that reads a `gather` and also a per-recording step with two
   inputs of its own passes planning, then fails for every recording with the message above. Example: crop by turns, run a
   tool on each clip, then `signal.place(spans=cut.extents)`. With `spans=turns.turns` it runs.
3. **Loops** were not tried. A loop needs a workflow class of its own.

## Steps, each merged alone with the tests green

| | Step | Removed | Added |
|---|---|---|---|
| 1 | pydra (fork): expand a combined split under an outer split (gaps 1 and 2); protocol check; `State.flatten` once per round | 0 | 150 to 300 |
| 2 | Tools take a step's output as input; `sl.pipeline`, `each`, `gather`, `group`, `route` beside today's builder (`native.py` 711 lines, measured) | 0 | 750 |
| 3 | Packaged pipelines become functions; `sl.pipelines.<Name>`; settings with rules; safe defaults for `speech_pii` (#1086) | 250 | 200 |
| 4 | Call on a file; `sl.tasks`, `sl.describe`, `.map` cover both | 80 | 150 |
| 5 | `plan.json` holds name, settings, rules, and pins; `resume` constructs again | 60 | 120 |
| 6 | Loops as functions | 0 | 100 |
| 7 | Remove the builder and the second compiler | 1,900 | 100 |

Step 7 by file, estimated from the size of the functions that lose their caller: `kernel/pipeline.py` 543 of 543;
`execution/compiler.py` 500 of 753; `kernel/graph.py` 550 of 1,200 (wiring checks, inlining, splits); `runtime/planner.py`
170 of 1,180 (what the runner cannot run); `kernel/graph_form.py` 70 of 145; the rest in the facade and `describe`. The
graph stays as the record of a run, because the runner, the results, and the lineage read it (30 source files and 50 test
files import it). Net: about 2,300 removed and 1,600 to 1,700 added, without tests. Tests of the builder (8 files) are
rewritten.

**For the first release:** steps 1 to 5 fix the public API. Steps 6 and 7 change nothing a user sees, if `sl.Pipeline` is
not public in the release. No packaged pipeline has a loop
(`sweep_events` and `localize_events` were not converted in the trial).

## Provenance (#1119)

The two do not block each other. `result.refs.<field>` is a value a step takes; a reference and its value already give
one checksum for `Audio`. Do #1119's first layer before step 4, so a pipeline called on another's result keeps its origin
from the start. A pipeline adds one fact to a job's record: the pipelines it is inside, which the step's name now holds.

## Stored results

None breaks: checksums and entries are the same. `plan.json` changes in step 5, so a run started before it cannot be
resumed after it; its results are still reused by a new run.

## Risks

- `Any` in the output class and types on lazy values use private fields of pydra (`_type`). pydra should offer both.
- An author's function runs at planning and again at the run. It must give the same steps each time; the plan compares
  the two and stops when they differ (to be built).
- Python's `if` on a step's output is silently true in the trial, so a branch is chosen without a message. Step 2 must
  make it an error (a `__bool__` that raises, best in pydra).
- Step 1 is the least certain: the size of the pydra change is a guess until it is tried.

Drafted with AI assistance (Claude).
