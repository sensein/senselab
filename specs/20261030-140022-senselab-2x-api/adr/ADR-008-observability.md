# ADR-008: Observability

**Status:** accepted, 2026-10-30.

## Context
Architect review §11 (R-47): logs, metrics and per-attempt diagnostics were unspecified, so a failed
corpus run could not be debugged except by reading worker stderr.

## Decision
- **Events.** Every attempt emits structured JSON-lines events to the run directory:
  - `queued`, `claimed`, `started`, `finished`, `failed` (with its fault class from ADR-009),
    `yielded`, `cache_hit` (with its reuse policy and context match), `verify` (agree or
    disagree);
  - each event carries the node, key, attempt, placement and timestamps.
- **Metrics are derived from the events,** never maintained separately: counts and durations per
  node, queue depth, hit rate per reuse policy, fault rate per class, GPU utilisation from the
  worker heartbeats.
- **Commands:**
  - `senselab status <run>` summarises a run;
  - `senselab explain <run> <node|key>` shows why a node failed, was skipped, hit the cache or was
    placed where it was: events, fault, stderr tail and placement reasoning.
- **Export.** Optional OpenTelemetry export of the same events.

## Consequences
- Events are the single source for status, the MCP progress tool and the benchmark timings.
- The event schema is a versioned format (ADR-006).

## Amendment 2026-11-09: placement is an event of the one log (Phase 3 Task 20R-12)

- A run has one event log. Each class's placement in an epoch is a run-scoped `placement` event of `run-event@2.2`
  (ADR-006), appended through the epoch's `EventLog` by the pool; status, `explain` and reports read it there. The
  closing actuals record of T20R-7b is appended the same way.

## Amendment 2026-11-10: the events and commands as built (Phase 3 Task 22a)

- **Event kinds.** The log's kinds are `queued`, `claimed`, `started`, `finished`, `failed`, `yielded`, `cache_hit`,
  `verify`, `blocked`, `cancelled` and `placement` (`runtime/execution/events.py:40-52`); the format is `run-event@2.2`
  (`kernel/formats.py:72`, ADR-006). A job's state is `queued`, `running`, `done`, `failed`, `blocked` or
  `cancelled` (`events.py:56`). The amendment of 2026-11-09 above added `placement`; `blocked` and `cancelled` are the other two
  the Decision list above lacks.
- **Worker heartbeats do not exist.** The Decision derives "GPU utilisation from the worker heartbeats". Services carry
  no heartbeat (ADR-003 amendment 2026-11-07; `runtime/execution/services.py:8`), and that comment is the only place
  the word occurs in `packages/senselab-core/src`. What a
  run records of a class's use is the actuals of its closing `placement` event: `wall_s`, `gpu_hours` and
  `device_peak_bytes`, each None where nothing measured it (`events.py:80-92`).
- **Commands.** The run-directory commands are `senselab status <run> [--check-provenance]` (the flag runs `check_provenance`, ADR-010 amendment 2026-11-13, prints the counts and each problem, and exits 1 when the run's provenance is incomplete), `senselab explain <run> <node|key>`,
  `senselab plan <run>` (the run's needs as `placement-request@1.0`), `senselab coordinate <run>` and `senselab execute
  --pool <dir> --classes <list>` (`senselab_core/cli.py:270-306`). `<run>` is a run directory or a plan hash or its unique
  prefix. The in-Python reading of a plan is `Plan.explain` (`runtime/planner.py:426`), which reads no run and starts
  nothing.

## Alternatives rejected
- **Free-text logs only.** Not machine-readable for agents.
- **A metrics server.** It adds an operated dependency.

## Amendment 2026-11-04: OpenTelemetry export deferred (Phase 3 Task 10)

- The optional OpenTelemetry export of the events (Decision, Export) is deferred; it is not built in Phase 3
  (ruling P3-28). The events (`run-event@1.0`, ADR-006) are the single source of status, metrics and `explain`, and
  an exporter reads them, so adding it later changes no event.
- `status_from(events)` derives every metric of a run (counts by state, faults by class, broken envs) from the events
  alone (a run's `done` and `cancelled` included, and `last_event_ns` for one whose process died; no status file
  exists to race on); `senselab status <run>` and `senselab explain <run> <node|key>` read the run directory and nothing else.

## Amendment 2026-11-11: `reclaimed`, `quarantined` and the format (Phase 3 Task 24, T24-2)

- The event kinds gain `reclaimed`: a claim that broke a stale lease, one per job before its `claimed`, carrying the
  age and the dead holder's tokens, with no change of state. The format becomes `run-event@2.3`, an additive minor; a
  reader of an earlier minor quarantines `reclaimed` lines. `RunStatus.reclaimed` counts them, and `senselab status`
  prints the count, which is cumulative over the run's epochs.
- `RunStatus.quarantined` counts the event lines a reader could not decode; `senselab status` prints it when it is not
  zero, and a line already reported by a process is not logged again.

## Amendment 2026-12-08: terminal states and their evidence (Phase 4 Task 4d-9)

Each event names the record it is read from; the driver keeps no copy of pydra's records.
- `queued`: the plan's jobs known before any runs (`plan_keys`), and again when a job is sent to the pool, with its
  key. The runner logs no `started`: a job is running only on evidence of a claim, which the pool does not yet report
  (pydra F-15, deferred), so a sent job reads `queued` until its terminal event.
- `finished`, `cache_hit`, `failed`: the job's own result or failure, as before.
- `blocked`: an element pydra marks unrunnable (`Round.unrunnable`), with `upstream` naming the senselab nodes whose
  failed jobs it reads (`Unrunnable.upstream`; a gather's copy of a node is that node). A block pydra could not expand
  (`index` a `Block`) is one event, its element the coordinates the block fixes in the node.
- `cancelled`: a job withdrawn once the run is cancelled, given to pydra as `Failed(RunCancelled)` so that pydra marks
  its readers unrunnable; those readers are logged `cancelled`, with their `upstream`.
- No event: a job in flight or never released when a run aborts (`NoProgress`, a pydra error), and a job the pool held
  (`NotRun(held=True)`). Such a run is not `done`. The run no longer gives every job without a terminal event one at its
  end, and `RunOutcome.blocked` is the elements pydra marked unrunnable, not the complement of the results.
- A pydra error is foreign when its entry in `GraphRunner.all_entries` was not reported by the driver (`reported`
  false) and is not a nested workflow's `nodes` entry; the run raises it as `WorkflowError`. A result the driver cannot
  build into pydra's `Result` is the job's failure and the run raises it.
- `RunStatus.broken` (envs with infrastructure failures counted from `failed` events) is replaced by `holds`: each hold
  the run's pool records (`pool_status`), read by `Run.status`; `senselab status` prints one line per hold.
- The path of a nested job (`Job.workflow_elements`, `Unrunnable.path`) is not carried: compiled plans have no nested
  workflow until Task 6c, which maps a nested element to its senselab node.

## Amendment 2026-12-16: the reason a segment was not placed (Phase 4 Task 19)

- The event kinds gain `unplaced` (`run-event@9.0`, ADR-006): one event per segment of a job's item that its backend
  left without spans, with the segment's index, the backend and the typed reason (the fault class and its message).
  `audio.align` has no field in `Transcript` for why a segment has no span, so the reason is an event of the run:
  `senselab explain` prints it, `Run.events()` returns it, and the execution's provenance carries it (ADR-010).
- The event is no job's state: the job is `done`, as its other segments were placed, and a failed segment does not
  fail it. An item fails only when no segment is placed.
