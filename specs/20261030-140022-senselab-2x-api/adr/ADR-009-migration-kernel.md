# ADR-009: Migration by use case, the kernel boundary, and faults typed at the source

**Status:** accepted 2026-10-30; amended 2026-10-31, 2026-11-01, 2026-11-11.

## Context
- Architect review §13 (R-49): the migration had no boundary and no budget for coexistence.
- §10 (R-46): core was a runtime, not a kernel, and the dependency direction below it was not
  enforced.
- §16 (R-52): faults were classified in the coordinator, far from where they occurred.

## Decision

**Migration by use case (strangler).**
- Migrate one use case at a time, end to end. Use cases are listed in `use-cases.md`; tutorials
  are the first ones.
- Each use case has a **coexistence budget**: the dates by which its 1.x path is deleted.
- **A 1.x module is deleted when its last use case moves.** No 1.x module is kept for a use case
  that has already moved (P-14).
- **The triage decision layer** stays on the frozen 1.x tag, with a dated review against the
  flywheel roadmap at the end of Phase 4 (P-36).

**Kernel and runtime.**
- `senselab_core` is split into:
  - a **kernel**: data protocols and types (ADR-005), identity (ADR-002), the graph format
    (ADR-001), serialisation (ADR-006);
  - a **runtime**: planner, executors, store, provenance writer, observability.
- **Allowed dependency direction:**
  - `senselab_worker` ← kernel ← runtime ← backends: the worker runtime is stdlib plus numpy and
    depends on nothing in senselab; core imports its codec and weight hashing (design §4.12, §5);
  - nothing depends on 1.x.
- **Enforced by import-linter** in CI.

**Faults typed at the source.**
- The worker runtime's error table classifies each fault where it happens:
  - `content`: bad input, or a model error on this item;
  - `resource`: OOM, timeout;
  - `infrastructure`: environment, handshake, network, lost service, preemption.
- Only `content` faults charge an item's retry budget. The others re-place the job
  (`execution.md`).
- An unclassified exception is `infrastructure` and is reported as a classification gap.

## Consequences
- Half-migrated time is bounded per use case, not global.
- The kernel is small enough to review whole.

## Alternatives rejected
- **Migrating by phase across all use cases.** That is a long global coexistence period.
- **Classifying faults in the coordinator.** It has no context about the failure.

## Amendment 2026-10-31: backends raise typed faults (R-83)

Replaces "An unclassified exception is `infrastructure` and is reported as a classification gap."
Finding R-83 ([`review-register.md`](../review-register.md)).

- **Backends raise typed faults.** A backend states the class by raising `ContentFault`, `ResourceFault`
  or `InfrastructureFault` (from `senselab_worker.faults`), or a subclass; the runtime's own faults are
  typed the same way. A typed fault's record has `gap: false`.
- **The exception table is a fallback, and it always marks a gap.** Any other exception is classified by
  type (`ValueError`, `TypeError`, `KeyError` → content; `MemoryError`, `TimeoutError`,
  `*OutOfMemoryError` → resource; anything else → infrastructure), and its record has `gap: true`. The
  class of an untyped exception is a guess: a `KeyError` from a backend bug is not a verdict on the input.
- Each backend's contract is zero gaps over its fault fixtures (Phase 2), and the executor never caches a
  fault with a gap (Phase 3).
- **Alternative rejected: classifying by exception type alone.** A bug and bad input both raise
  `KeyError`.

## Amendment 2026-11-01: where 1.x lives, how a use case moves, triage

Replaces "The triage decision layer stays on the frozen 1.x tag, with a dated review against the
flywheel roadmap at the end of Phase 4." Rulings H-R48, H-R51 and H-R52 ([`rulings.md`](../rulings.md)),
and owner decision D-6 ([`decisions-2026-11-01.md`](../decisions-2026-11-01.md)).

- **Where 1.x lives.** 1.x is developed on `alpha` and kept on the freeze branch; 2.x is developed on
  `2.x`. On the 2.x line, `src/` is the 1.x source pool: not packaged (the root `senselab` distribution
  is the 2.x umbrella), not tested and not linted. Nothing in `packages/` imports it (import-linter
  `packages-not-1x`).
- **`src/` is 1.x as it stands on `alpha`** (D-6). It is restored to the freeze commit (`19834fdd`),
  undoing the edits 2.x rounds made to 97 files, and then `alpha` is merged in (P-39). **2.x never edits
  `src/`.** 1.x code that breaks because core changed is not fixed there.
- **How a use case moves.** Merge `alpha` into the 2.x line first, so the module carries every 1.x change
  (P-39); then a rename-only `git mv` commit from `src/` into `packages/`; then a modify commit that
  ports it. The rename-only commit keeps `git log --follow` and blame across the move. This is the only
  way a file leaves `src/`.
- **Triage.** Its tasks and pipelines port like any other use case. Its decision layer (routing,
  branches, verdicts, and the dataset-fitted thresholds and policies) is superseded by the flywheel
  (`roadmap.md`) and is deleted when its last use case moves. `migration-ledger.md` classifies each
  triage module.

## Amendment 2026-11-01: the kernel does no I/O

Ruling H-R57 and the F3 and F4 tasks ([`rulings.md`](../rulings.md)).

- **The kernel does no I/O.** An import-linter contract forbids `senselab_core.kernel` from importing the
  file, OS and import machinery; the kernel keeps the value types and the `SourceReader` protocol, and the
  runtime supplies the reader and loads the equivalence table.

## Amendment 2026-11-11: one bisection engine, and a crash is charged to the item that repeats it (R-288, Task 24-4)

Finding R-288 ([`review-register.md`](../review-register.md)); owner ruling of 2026-11-10. Extends the per-item isolation
this ADR's Decision gives a fault: a worker that dies on one item of a request must not fail its request-mates, and must
not be retried without end.

- **One engine.** `execute` (`runtime/execution/job.py`) is the only place a request is split. The flag
  `bisect_resource` and the Pool's own split (`pool_worker.bisect`, `whole`, `_split_requests`) are deleted. `InProcess`
  and a pool worker send through the same `execute`; a pool worker adds only the bookkeeping that is its own (the
  `Sent` records, the handover of outcomes, the claim's cancellation).
- **Two triggers split a request to a loaded worker.** A *resource* trigger: a request that raised a resource-class
  exception (`splits` of 2026-11-09, now `trigger_of`) or answered a resource fault for each of several jobs. A
  `WorkerFatal` the worker typed `resource` is among these (the worker's verdict wins: the lone job fails `resource`
  and moves to a larger class, uncharged). A *crash* trigger: the request raised `WorkerLost`, `ProtocolError`, or any
  other `WorkerFatal` reported for a request the worker had loaded for (a line it could not read, an exception outside
  its handler). A request of several jobs that fires either is sent again as two requests, each split in turn.
- **A load is not an item.** What checkout, start, load or reload raised (`WorkerLoadFailed`, a `WorkerFatal` that is a
  load: `from_load`) never fires a trigger and is never split or retried here: it is the env's, as 2026-11-10's
  `execution.md` §3.4 states. A `WorkerFatal` raised by a request to a worker that had loaded is a crash. This reverses
  what Task 24-3 left the Pool: it stopped bisecting any `WorkerFatal`, because the type could not tell a load from a
  request; the type now says which (`from_load` is set where the worker reports it, true at load and on a reload, false
  on a request), so only the load case is excluded.
- **Charging.** A request of one job whose worker was lost is sent again. A job that is lost
  `faults.crashes_charged` times in a row, each time alone, is **charged to the item**: it is `Failed` with
  `ItemCrashedWorker`, a `content`-class typed fault (`gap: false`) chained to the last loss, under its own key, and the
  Pool applies the content effect (`content_attempts`, then `dead/`). The jobs that did not repeat the crash complete:
  a request that crashed several jobs is halved until every job is alone, and a job that completes after a loss was
  not the cause. An item charged here is the item's fault and so does not count toward holding the env.
- **A loss the jobs survive is infrastructure, and the env is told.** A lost request all of whose jobs completed
  (a lone job that completes on the retry, or a request whose halves all complete) is no job's failure. The item
  reports each such loss in its outcome record (`survived`, the worker's infrastructure fault record), and the Pool
  records it as an uncharged `failed` event of the env (not `replaced`) counted in `infrastructure_replacements`, so a
  host that keeps killing workers reaches `BrokenEnv` as it did when the Pool's own split returned the lone job's
  `WorkerLost`. The event names the item's first job and its key. A loss that a charged job caused is the item's, and
  is not reported.
- **`faults.crashes_charged` is a profile key** (default 2 in both packaged profiles) with a protocol derivation, not
  a measurement (`config-derivations.md`): one loss of a worker may be the host's (a node fault, an external kill), and
  a second loss of the same job alone on a worker started after the first cannot be, so two is the least that tells the
  host from the item. It is at least 1; 1 charges on the first loss of a lone job.
- **"Fresh worker"** is what the code guarantees, no more: a `WorkerClient` that fails a request is closed
  (`_fail`), so it is not alive, and `WorkerSet`'s next checkout closes it and starts another process; a test
  (`worker_set_test`) shows the next checkout's process id differs. A host or server worker runs in this process or over
  a running server and is not replaced, so for those the retry is a second request to the same worker, not a new
  process. The engine counts losses of a lone job in a row and does not know process identity.
- **Cancellation.** A claim that is lost or halted sets the cancel flag `execute` is given; it is read before each
  request and after any exception, so the `WorkerLost` that `WorkerSet.abandon` causes is the claim stopping, never a
  crash to split or retry. `execute` then raises `Abandoned` carrying the outcomes already final.
- **What did not change:** the fault taxonomy (ADR-009 Decision, the 2026-10-31 typed faults) and the rule that no
  failure is stored.

## Amendment 2026-11-12: placement fits a unit to its class (Task 24-7)

Owner ruling of 2026-11-10: the probe should catch a load that cannot fit, instead of the run discovering it as an
out-of-memory crash.

- **Recorded.** A load-time resource fault writes a durable `unfit` fact for (unit, resource class) beside the unit's
  other measure records (`measure-unfit@1.0`, ADR-006), bound to the code that failed. Every class whose load fails
  writes its own.
- **Judged.** Placement skips a class that is recorded unfit for the unit, or too small for it
  (`resident + m0 > sizing.memory_headroom × grant`, both from the probe's measures), and moves the unit to the next
  larger class of its device and GPU type. If none fits, the plan stops as `Unplaceable`, a plan outcome that no
  environment is charged for; `status` and `explain` name the unit, each class tried and the numbers
  (`calibration-probe.md` §7.5). `start()` and `coordinate()` both apply it.
- **Fallback.** A load OOM that placement did not predict still holds the environment (Amendment 2026-11-11 and
  `execution.md` §3.4), re-places the job on a larger class, and now records the unfit fact, so the next plan and the
  next release never try the same class again.
- **Gaps closed.** No release of a unit's jobs is unjudged (one gate, `ProbeMachine._release`); a probe's load fault is
  recorded rather than ignored at batch below 2; resident memory is compared with the grant.
- **The residual.** An unresolved unit, or one released on a late hello, has no digest to record under and stays
  unjudged; its load OOM is held as an environment fault, as before. Accepted by the controller on 2026-11-12 per run-without-stalls, confirmed by the owner on 2026-11-14.

## Amendment 2026-12-02: pydra is vendored as `senselab_core.vendor.pydra` (Phase 4 Task 4d-1b, decisions 27-30)

- **Third-party code inside core.** `senselab_core/vendor/pydra/` is pydra's `pydra/` directory at one commit of an
  `integration/senselab-r*` branch of nipype/pydra, passed through `scripts/pydra_rewrite.py`, with pydra's `LICENSE`
  and `SOURCE.json` beside it. It is a namespace package under the regular package `senselab_core.vendor` and is
  imported only by that name; no senselab module imports the top-level `pydra`, so a user's own pydra coexists. It
  shares with it the `PYDRA_*` variables, pydra's user cache directory, the `pydra.providers` entry-point group
  and pydra's logger names (`pydra`, `pydra.pool`, ...).
- **Never edited here.** `scripts/vendor_pydra.py <commit>` is its only writer. A pydra change is a PR on a nipype/pydra
  stack, cut into `integration/senselab-rN`, then refreshed. `scripts/check_vendored_pydra.py` enforces it: `--tree`
  (hook and lint test) compares the tree ids and the rewrite's digest with `SOURCE.json`; `--staged` (hook) refuses a
  commit touching the copy or the rewrite without a new `commit` or `rewrite`; `--upstream` (CI) derives every
  `SOURCE.json` field from the recorded commit (dependencies and Python floor from it; the version counted from the
  recorded `version_tag`, which must be an upstream tag that is an ancestor of the commit, so a later upstream tag
  changes nothing) and checks the generated `utils/_version.py` and `utils/_engine.py` against its own rendering of
  the record (exactly `__version__`; exactly `__engine_identity__`), then compares the copy, token by token, with what upstream's shape alone requires: an import of a pydra
  module, a string that is a module path of the tree (optionally `:attr`), a module path in `from`/`import`/`-m` code
  text, an f-string package head, the bare root in an import call and a module-parts list compared with an open
  slice carry the vendored root; every other token, bytes and docstrings included, is upstream's byte for byte; the
  only other edits are the checker's `PINNED` substitutions, exact old and new text. A rename missing, an extra
  rename or a table edit that keeps a module path fails it, whatever the rewrite's tables say. `--tree` and
  `--staged` (offline) apply the same rule to the copy against the upstream text it implies, check its generated files, and refuse a rewrite
  table that differs from `PINNED`. `PINNED` repeats `STRUCTURAL` in the same repository: a second key in the same
  review, not a check against a senselab-side change made in both places.
- **The rewrite** works on token positions and fails closed: each token holding the word `pydra` is an import (`I1`,
  `I2`), a module path in a string (`P1`), an f-string package head (`P2`), the bare root in an import call (`P3`), a
  module-parts list (`P4`), code text in a string (`P5`, also `-mpydra.x`), a pinned substitution (`S`), a plain
  name (`N`) or documentation (`D`: a comment, a string statement, or the message argument of a log, warning or
  exception call, a `raise`, a `help=`-like keyword, or a `MESSAGE_SITES` call); any other stops the refresh. Tests and `conftest.py` are left out; `utils/_version.py` is written
  from the record's version.
- **Boundaries.** `senselab_core.kernel` imports nothing under `senselab_core.vendor` (import-linter). grimp does not walk
  namespace packages, so "only the pool adapters import the copy" and "the copy imports nothing of senselab" are AST
  tests (`tests/lint/vendored_pydra_test.py`). Superseded by the 2026-12-03 amendment (Task 4d-11): the extra and
  `senselab_core.vendor.pydra_installed` are removed; the copy's dependencies are core's own.

## Amendment 2026-12-03: the copy comes from the owner's fork, at r7 (Phase 4 Task 4d-1c)

- **Source.** pydra work and integration branches live in the owner's fork, `https://github.com/satra/pydra`
  (`check_vendored_pydra.REPOSITORY`, `SOURCE.json`'s `repository`); only stack PR branches go to nipype/pydra. The
  copy is refreshed only by `scripts/vendor_pydra.py`, from an `integration/senselab-r*` commit of the fork. Where
  the 2026-12-02 amendment says nipype/pydra for the supply path, read the fork.
- **The engine declares its identity.** r7 carries pydra's engine-identity hook: a copy that ships
  `utils/_engine.py` with `__engine_identity__ = {"version", "commit", "requires"}` is recorded in its job context as
  `pydra: <version>@<commit>` plus the installed closure of `requires`, and as unknown beside another pydra
  (ADR-002). The refresh writes that file from `SOURCE.json`'s `version`, `commit` and `dependencies`; the checker
  renders it from the record and compares it in all three checks; it is committed and ships in the wheel.
  `TEMPORARY_UNTIL_R6` and its expiry check are removed, so `PINNED` holds no behaviour change.
- **Plain names bound to a name.** A `PLAIN` entry may carry `bound`, the assignment target or keyword its literal is
  passed as (`ENGINE = "pydra"` in `engine/context.py`, `appname="pydra"`); each entry is then matched by itself,
  and an entry no literal matches stops the refresh.

## Amendment 2026-12-03: the kernel imports no pydra; senselab-core depends on pydra (Phase 4 Task 4d-11)

- The vendored pydra's dependencies are `senselab-core`'s own (the hook's `vendored` list, written by
  `scripts/vendor_pydra.py`); the `pydra` extra is removed and the root distribution requires `senselab-core`.
- `senselab_core.kernel` and `senselab_worker` import nothing under `senselab_core.vendor` (import-linter
  `kernel-imports-no-vendor` and `worker-imports-no-vendor`, and a subprocess import with pydra's dependencies hidden).
  In the runtime only `runtime/locks.py` and the pool adapters import it. This replaces the `core-only` contract.
- CI's `core-only` and `core-pydra` jobs are one job, `core`.

## Amendment 2026-12-03: the copy is at r8 (Phase 4 Task 4d-1e)

- The copy is the fork's `integration/senselab-r8` @`379d9e59`: r7 plus G-11 and G-12. The refresh needed no new
  rewrite entries.
- **G-11.** Each pool worker's resident set is budgeted at its class grant less its baselines.
  `Submitter(resident_budget=…)` is for in-process workers (`Worker.in_process`) only; the pool refuses it.
- **G-12.** `ResidentSet` charges a provider's `measure` of the loaded state, called once after the load. Eviction
  happens only on a miss. A `measure` that raises or returns neither a `Footprint` nor `None` raises
  `MeasureFailed` and fails the load.
- The record format is unchanged: the golden records pass as they are and the identity stays `senselab-identity@6`.

## Amendment 2026-12-07: the copy is at r11 (Phase 4 Task 4d-1f)

- The copy is the fork's `integration/senselab-r11` @`096672a7`: r8 plus G-13 to G-16. The refresh needed no new
  rewrite entries; the dependencies and `uv.lock` are unchanged.
- **G-13.** `WorkerClass.env` is set over the environment a substrate's worker inherits (on Slurm, an `env` prefix on
  the worker command), so senselab merges a user's value itself: a cuda class other than a service class gets
  `expandable_segments:True` added to the first of `PYTORCH_ALLOC_CONF` and `PYTORCH_CUDA_ALLOC_CONF` the user set
  (torch reads the first first), unless that value sets `expandable_segments`; with neither set, both carry it.
- **G-14.** `check_hardware` fills an unset `mem` with the worker's cgroup memory limit over the workers sharing its
  job (`--share`, which only the Slurm substrate passes); without a limit or a share it stays None. A Slurm class
  without `mem_bytes` reaches pydra as `mem=None` and names itself in `SENSELAB_MEM_FROM_ALLOCATION`; a worker of it
  whose host budget stayed unbounded refuses every load (`ClassMemoryUnstated`, an infrastructure fault). A local
  class without `mem_bytes` keeps the host's memory. Follow-up G-17 replaces the marker with a pydra `mem_required`
  class flag on which the worker exits at start.
- **G-15.** A declared `gpu_mem` above the granted card's memory is clamped to the card for the resident budget only,
  with a warning; placement and calibration keep the declared class.
- **G-16.** `EntryFormat.read` and `PortableStore.read` take `outputs=`, a verified read of the named outputs'
  members alone (`UnknownOutput` for a name the entry or task lacks), and `PortableStore.read` reads entries of
  read-only roots, leaving a corrupt one in place. senselab's callers read whole entries and are unchanged.
- The record format is unchanged: the golden records pass as they are and the identity stays `senselab-identity@6`.

## Amendment 2026-12-08: the copy is at r13 (Phase 4 Task 4d-1g)

- The copy is the fork's `integration/senselab-r13` @`44b597e0`: r11 plus G-18, G-19, D-1, G-20, G-21, G-22, E-5,
  G-17, F-18, G-24 and G-23, and the ragged inner-split fix (nipype/pydra#1139, #1140). The refresh added one module
  (`workers/pool/store_description.py`) and no rewrite entries; the dependencies and `uv.lock` are unchanged.
- **G-17.** Every senselab worker class sets `WorkerClass.mem_required`. A worker whose class states no `mem` and
  whose allocation share states none exits at start (`WrongHardware`, exit 4) before it claims or loads anything.
  This replaces r11's `SENSELAB_MEM_FROM_ALLOCATION`, `check_host_budget` and `ClassMemoryUnstated`, which are
  removed.
- **G-18, G-19.** `find` and `read_committed` take `outputs=`, a verified read of the named outputs alone.
- **D-1.** `PortableStore.verdict(job)` is the store's verdict without side effects; `plan()`'s expected hits count
  only what `ready()` settles under the runner's `lookup_before_dispatch`.
- **G-20.** Every served settle of a pool worker writes a commit record; a failed record write is an infrastructure
  fault (requeued, uncharged), never a timeout or a crash.
- **G-21.** `job_fields` and `worker_job` carry a job, its environment and its resolved reference, without pickle,
  onto the pool's store. A pool whose codec is not `PrivatePickle` needs a store with a plain-JSON description
  (`describe_store`) and otherwise raises `StoreNotDescribable`. senselab's pool store (`open_store`) has none: its
  `identity` (`SenselabIdentity`), `reuse` (`SenselabReuse`), `on_commit` and `work_dir` are not plain data, and
  `SenselabStore` is not a store class it describes. The pool keeps `PrivatePickle` until Task 4d-7.
- **G-22.** Error entries name their element by a structured path; a nested workflow job whose own nodes errored
  has phase `nodes`, not `run`.
- **E-5.** A versioned task's batched callable is recorded as `code@1` of its `TaskFunction` under that version.
  senselab has no batched class, so no record moves.
- **F-18.** The errored `Result` carries the classified fault.
- **G-23, G-24.** A splitter pairs an element split with a per-record or per-element node by key, and two element
  nodes of one split zip by element.
- The record format is unchanged: the golden records pass as they are and the identity stays `senselab-identity@6`.
  The 21 strict-xfail probes these items close are guards.

## Amendment 2026-12-09: the vendored pydra is at r16 (Phase 4 Task 5 part 2)

- The copy is the fork's `integration/senselab-r16` @`f63258ce`: r13 plus G-24's static-operand fix, the rectangular
  inner-input fixes, G-28 and G-29 (A and B). The refresh added no module and no rewrite entry; the dependencies and
  `uv.lock` are unchanged.
- **G-28.** A lazy field inside a list, tuple or dict input is a read, paired with the node's other upstream states by
  state key. senselab compiles a port fed by `collect` edges to one list input of its sources' outputs in position
  order, its upstreams named in the node's scalar splitter, so siblings of one split give n jobs, not n². Its identity
  is `gather_identity` over the sources' port identities in position order (Task 3).
- **G-29.** `combine(field, by={field: positions})` replaces a split field's axis by an axis of its groups. An `over=k`
  node reads, for each per-record source, a copy of the source combined over `records.row` by the positions
  `Plan.groups[k]` gives (the rows of each value of `k`, values sorted); its element is the group's index. The copy
  settles as its source's twin, so no job is added.
- Refused at plan (`NotRunYet`): a record holding no value of `k`; a node run per record or element reading a node run
  per group (G-30); a gather of an `over` node; a pipeline reading an `over` node, or read by one; an `over` node fed
  by a graph input's `map`, a `collect` edge, or a per-record gather of an element split; a `collect` of a graph input.
- The record format is unchanged: the golden records pass as they are and the identity stays `senselab-identity@6`.
  No strict-xfail probe passed at r16 before senselab compiled `over` and `collect`.

## Amendment 2026-12-09: the vendored pydra is at r18 (Phase 4 Task 6a)

- The copy is the fork's `integration/senselab-r18` @`c4307756`: r16 plus G-34, its fixup, and G-35. The refresh
  added no module and no rewrite entry; the dependencies and `uv.lock` are unchanged.
- **G-34.** A worker's hash-change check of a task whose checksum is its record compares against the job's record, so
  an accepted `Absent` field (it has `__bytes_repr__`) no longer fails the check of a senselab node.
- **G-35.** The check runs before the job's result is committed, so a change it finds fails the call with nothing
  stored, never a committed entry a retry is then served.
- senselab compiles `absent: accept` on these: each accepting job is computed once, `finished` (Task 6a).
- The record format is unchanged: the golden records pass as they are, and no identity moves.

## Amendment 2026-12-10: the vendored pydra is at r20 (Phase 4 Task 6b)

- The copy is the fork's `integration/senselab-r20` @`c2877c49`, which is r19 plus G-37, G-38 and G-39/G-41.
  - The refresh adds the module `utils/fastio.py`.
  - Its two thread names are classified as `PLAIN` in the rewrite. A `PLAIN` entry may now be an f-string.
  - The dependencies and `uv.lock` are unchanged.
- **G-39/G-41.** `workflow.add(unless=[...])` takes a list of gates. They are evaluated in order: the `unless` gates
  first, then `when`. The first gate that does not pass decides the job:
  - a true `unless` or a false `when` gates it;
  - an `Absent` completes it absent, with that gate's cause.
- **`select(n)`.** It follows the same rule. An `Absent` condition met before any true one is returned as it is, and
  `not-routed` is returned only when every condition is false.
- **Identity.** `select(n)` job checksums change once, because `_select`'s code changed. No other job's checksum moves.
  The golden records pass as they are.
- **Use in senselab.** senselab compiles each route case as `when=` its own gate and `unless=` the earlier gates, and
  merges each route output through `select(n)` (ADR-001 amendment of 2026-12-09).

## Amendment 2026-12-11: the vendored pydra is at r29 (Phase 4 Task 6c)

- The copy is the fork's `integration/senselab-r29` @`95e89a9e`. Against r20 the vendored tree changes
  `engine/state.py`, `engine/node.py` and `engine/partial.py` (G-31), with the G-35 tests upstream.
  - **G-31.** Split diamonds; siblings paired by the ancestor whose split they share; an upstream or gate a splitter
    does not name is read at the shared record; one same-split rule, refusing what it cannot pair with a typed error.
  - The dependencies and `uv.lock` are unchanged.
- **Version.** The fork branch's nearest tag is `v1.0a12`, so the engine version is `1.0a13.dev421+g95e89a9ee`,
  below r20's `1.0a14.dev384`. The engine identity names the commit, which is what senselab records.
- **Identity.** No job's checksum moves and the golden records pass as they are: the record format is unchanged.
- **Use in senselab.** senselab already names every stateful upstream of a node, its gates included, in one scalar
  zip (Task 6b), so G-31's reading of an unnamed upstream is not relied on; the guard test pins that.

## Amendment 2026-12-16: the vendored pydra is at r30

- The copy is the fork's `integration/senselab-r30` @`57de3257`: the restacked G-29b head of the upstream stack, with
  its review fixes, plus the 19 commits r29 carried over the old head.
  - **Slots.** pydra's twin tables are keyed by `Job.slot`, the checksum and the context key, not the checksum alone.
    Unkeyed inputs stay out of the context, so the run's in-memory store slots each job by its worker's env and
    device as well (`PlacedContext`): two nodes of one checksum on two devices or envs no longer share a result.
  - **Leases.** `DirectoryLease.at` takes a path only; a lease in an open directory is `DirectoryLease.under`.
  - The dependencies and `uv.lock` are unchanged.
- **Version.** `1.0a13.dev449+g57de3257d`; the engine identity names the commit.

## Amendment log

- 2026-10-30: the worker runtime is the base of the dependency direction, not a kernel dependent.
- 2026-10-31: backends raise typed faults; the exception table is a gap-marking fallback (R-83).
- 2026-11-01: 1.x lives on `alpha`; `src/` is the 1.x pool; use cases move by `git mv` then modify;
  triage's decision layer is superseded (H-R48, H-R51, H-R52).
- 2026-11-01: `src/` is restored to 1.x as on `alpha` and never edited by 2.x (D-6).
- 2026-11-01: the kernel does no I/O; decoding, stamping and the equivalence table load in the runtime (F3, F4, H-R57).
- 2026-11-01: worker placement. A backend of an isolated or server env declares `worker_sources`: each module of its worker, by dotted name, to its source file, the `worker` module among them. `ensure_env` copies each file into the env's site-packages at its dotted path (namespace packages, no `__init__`), beside the `senselab_worker` overlay, and replaces a copy whose bytes differ from the source; the wheel set is unchanged. `WorkerClient` launches `-m senselab_worker.launch <worker>` unchanged. A placed module imports only stdlib, numpy, `senselab_worker`, a library of its env's lock, or another placed module; never `senselab_core`, never any other `senselab` module. A contract test over every backend with `worker_sources` pins this.
- 2026-11-11: one bisection engine in `execute`, used by `InProcess` and the Pool; a lone job lost `faults.crashes_charged` times on fresh workers is charged to the item as `ItemCrashedWorker`; a load is still not an item (R-288, T24-4).
- 2026-11-12: placement fits a unit to its class: an unfit or too-small class is skipped, none left is `Unplaceable`, a load OOM records the fact (T24-7).
- 2026-12-02: pydra is vendored as `senselab_core.vendor.pydra`, written only by `scripts/vendor_pydra.py` and checked against nipype/pydra (Task 4d-1b).
- 2026-12-03: the copy comes from the owner's fork and is at r7; pydra's engine-identity hook replaces the temporary substitution (Task 4d-1c).
- 2026-12-03: the kernel and the worker import no pydra; core depends on pydra's dependencies; one `core` CI job (Task 4d-11).
- 2026-12-03: the copy is at r8, r7 plus the process resident budget and measured residency (Task 4d-1e).
- 2026-12-07: the copy is at r11, r8 plus worker class env, allocation memory, the card clamp and partial reads (Task 4d-1f).
- 2026-12-08: the copy is at r13, r11 plus partial finds, the dry verdict, served records, JSON job carriage, element paths, batched-callable records, required class memory and keyed element pairing (Task 4d-1g).
- 2026-12-09: the vendored pydra is at r16, r13 plus lazy fields in containers (G-28) and grouping combiners (G-29); senselab compiles `collect` and `over=` on them (Task 5 part 2).
- 2026-12-09: the vendored pydra is at r18, r16 plus the record-based hash-change check (G-34) run before the commit (G-35); senselab compiles `absent: accept` on it (Task 6a).
- 2026-12-16: the vendored pydra is at r30, the restacked upstream stack plus r29's commits; the run's jobs are slotted by their worker's env and device.
