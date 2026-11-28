# ADR-001: senselab owns the graph format; it compiles to pydra

**Status:** accepted, 2026-10-30 (owner: "senselab owns the graph format but make it compatible with
pydra"). Amended 2026-11-01, 2026-11-05, 2026-11-28.

## Context
- Architect review §1 (R-38): keys passed through pydra's hashing hooks, and `Executor` was a name
  with no definition behind it.
- §14 (R-50): route and loop predicates were opaque callables.
- §15 (R-51): fan-out inferred from list-typed ports is a typing trap.

## Decision

**The graph format.** A senselab graph is a serialisable document (JSON against a published schema)
of nodes and edges.
- **A node** is a declared task or pipeline reference with its `version`, its params, and typed
  input and output ports.
- **An edge** joins two ports, and the port types must match.
- **Fan-out is explicit.** `map` edges run the node once per element of a list-typed port, and a
  `gather` collects the results. Wiring a list into an item port without `map` is a type error.
  `over=` names a dataset grouping key only.
- **Routing and loops.** A `route` node and a `loop` node take a **declared decide task** as their
  predicate. Its output is a recorded result, so a resumed run takes the same branch.
- **Nesting.** A pipeline is a node with ports.
- **What hashes are computed from.** The plan hash and every result key are computed from this
  document plus the identities in ADR-002, never from Python objects or function code.

**The `Executor` protocol** (in the runtime, not the kernel; ADR-009):
```python
class Executor(Protocol):
    def submit(self, fragment: PlanFragment) -> Handle: ...
    def status(self, handle: Handle) -> Status: ...
    def cancel(self, handle: Handle) -> None: ...
    def results(self, handle: Handle) -> Iterator[ResultRef]: ...
```
- A `PlanFragment` is a set of logical-plan nodes with their placement (ADR-004), serialised.
- The implementations are `InProcess` and `Pool` (local or Slurm substrates), plus `Pydra`.

**pydra compatibility.**
- A compiler turns a graph into a pydra workflow:
  - `map` and `gather` become split and combine;
  - nesting becomes a nested workflow;
  - `route` and `loop` become a nested workflow over the predicate's result.
- senselab registers byte representations for its types with pydra, and gives each node its
  ADR-002 logical key. pydra's checksum then equals senselab's key, and pydra never hashes
  senselab function code (pydra #777, #776).
- The pydra executor is the runtime that senselab extends (proposal 0001). `InProcess` and `Pool`
  stay available, so senselab's identity and correctness never depend on pydra.

## Consequences
- The pydra decision gate (design §4.9) now decides only the default executor, not the format.
- Agents author pipelines as JSON against the graph schema and get errors from `sl.validate()`.
- `map` is one extra word in pipeline code, in exchange for type errors at build time.

## Alternatives rejected
- **pydra's workflow definition as the format.** It ties senselab identity to pydra hashing, and
  its definitions are Python code, not data.
- **Inferred fan-out.** A silent per-element run when a list was meant (R-51).

## Amendment 2026-11-01: predicates are any declared task

Replaces "a declared decide task" in the Decision text on routing and loops. A `route` or `loop` predicate
is any declared task with a `bool` output; there is no `decide` task kind (task kinds are `transform` and
`fit`). Its output is still a recorded result, so a resumed run takes the same branch. Authority: owner,
2026-11-01 ("apply all 13", 1.x leakage audit); P-20 retired.

## Amendment 2026-11-05: under Route A pydra is the graph runner, not an executor

Replaces three Decision bullets: "The implementations are `InProcess` and `Pool` (local or Slurm substrates),
plus `Pydra`"; "senselab registers byte representations for its types with pydra, and gives each node its ADR-002
logical key …"; and "The pydra executor is the runtime that senselab extends (proposal 0001) …". The `nesting`,
`route` and `loop` compile bullets are unchanged (outside `graph@1.0`, P3-12).

- The `Executor` protocol is `admit(plan, values) -> Admission`, `release(admission)`, `submit(fragment) -> Handle`,
  `status`, `cancel` and `results(handle) -> Iterator[ResultRef]`. Its implementations are `InProcess` and `Pool`
  (local or Slurm substrates). pydra is not an executor.
- pydra is the graph runner (`PydraRunner`). A plan compiles to a pydra workflow: `map` is a split over the
  manifest's records, and record lists zip per record, both within one node mapped over several of them and where
  mapped upstreams meet; `gather` is a combine over the records. A gather into a node that runs once per element,
  and a map over a mapped node's output, are nested fan-outs that `validate` refuses (`nested_fan_out`).
- Phase 3 limit, not a format rule: a map over an unmapped node's list output (design §4.4,
  `p.map(seg.out.segments)`) is a valid graph but is not run in Phase 3, because one item of a stored list output
  has no identity yet. `plan` refuses it (`UnmappedOutput`); R-208 tracks the element identity and the executor's
  per-item read.
- pydra's worker (`ExecutorWorker`) sends each node's ready elements to an `Executor` as plan fragments of the
  placement's batch size; a failed element fails only its descendants.
- Each node's job checksum is supplied by the node and equals the ADR-002 key digest of the job, so pydra hashes
  neither senselab values nor code, and no byte representations are registered.
- pydra's result store holds the run's completion records only; its `lookup` is pass-through to those records.
  Results are stored, and cross-run reuse decided, by the executor from senselab's store under the run's reuse
  policy. `InProcess` and `Pool` stay usable without pydra, so senselab's identity never depends on it.

Authority: Phase 3 Task 9b, the gate's Route A outcome (design §4.9), P3-2.

## Amendment 2026-11-21: the runner drives pydra's `GraphRunner`; `submit_many` with `stop`

Replaces, in the 2026-11-05 amendment, the protocol bullet and the bullet naming `ExecutorWorker`.

- The `Executor` protocol is `admit(plan, values) -> Admission`, `release(admission)`, `fragment_size(plan, node)`,
  `bind_epoch(epoch, events)`, `submit(fragment) -> Handle`, `submit_many(fragments, stop=None) -> list[Handle |
  Exception]`, `status`, `cancel` and `poll(handle) -> (results landed, done)`; `follow(executor, handle)` is the
  blocking loop over `poll`. `submit_many` takes one round, every node's fragments released together, and returns
  each fragment's handle or the exception that refused it, in order; a fragment not started once `stop()` is true
  holds `RunCancelled`. Its implementations are `InProcess` and `Pool`.
- `PydraRunner` drives pydra's `GraphRunner` (RFC 0002 §3.5) on one thread, built with
  `lookup_before_dispatch=False` over a run-scoped store that serves no hit: it sends each round of ready jobs to the
  `Executor` as plan fragments of the placement's batch size (one per node for an executor that splits fragments) in
  one `submit_many`, and reports each outcome to the `GraphRunner`; a failed element fails only its descendants.
  Sender and poll threads pass outcomes to the driver through a queue.

Authority: route-B task S1a, the repin to pydra `integration/senselab` @`0036ca22`.

## Amendment 2026-11-21 (second): jobs run on pydra's `WarmPool`; results on a `PortableStore`

Replaces the protocol bullet of the first 2026-11-21 amendment, and, in the 2026-11-05 amendment, the sentences that
put results and cross-run reuse with the executor's store and that keep `InProcess` and `Pool` usable without pydra.

- senselab has no `Executor` protocol. `PydraRunner` runs a placed plan on a `PoolSession`: a pydra `WarmPool`
  (RFC 0005) and the `Submitter(worker=pool)` its jobs are made under, owned and closed by whoever made it, so workers
  and their models stay resident across runs and several runs may use it at once. Each round of ready jobs becomes
  pool jobs, one senselab job each, submitted in one `WarmPool.submit`; the pool's follower reports each outcome
  through the bound callable and a queue to the driver thread, which alone calls the `GraphRunner`.
- Two stores. The `GraphRunner`'s store stays the run-scoped `SenselabStore`, which serves no hit. A pool job
  publishes into a `PortableStore` senselab opens (`portable.open_store`): `trust="shared"`, its own identity
  (`senselab-identity@1`: the checksum is the logical key's digest, the slot the context's `context@5` fingerprint,
  the `pool` and `senselab` sections recorded only), its reuse rule (the run's policy and measured classes, the license
  gate, verify sampling), the executed-activity writer as `on_commit`, and work directories on storage every node
  sees. Cross-run reuse is decided there, in the process that runs the job.
- A pool job's checksum is supplied (`checksum=`), as a compiled node's is, so pydra hashes no senselab code.

Authority: route-B task S1b, the repin to pydra `integration/senselab` @`3046e31e` and RFC 0005 §10.2.

## Amendment 2026-11-22: the store identity is `senselab-identity@2`

The `PortableStore` identity of the 2026-11-21 (second) amendment is `senselab-identity@2`: as @1, and a job whose
pydra checksum carries an absence suffix (RFC 0002 §2.3(a)) keys its entry by the logical key's fields plus `absent`,
its absence triples in pydra's form, with the checksum `<logical key digest><suffix>`. The logical key is unchanged
(`logical-key@7`). Every @1 entry is an @2 entry, since the two differ only for entries with absence triples, which @1
never wrote. So the default result store keeps its root. A root whose header names @1, and matches in every other key,
has its header rewritten to @2 in place, atomically, when the account can write the root. A root it cannot write is
read under @1 with no write. A header naming any other identity is refused (`StoreLayoutMismatch`). An upgrade
recomputes nothing (UX-61).

Authority: route-B task S2, the repin to pydra `integration/senselab` @`f191eb6c` (RFC 0004 identity group), and the
controller's UX-61 ruling of 2026-11-22.

## Amendment 2026-11-28: `graph@2.0`, ordered-case routes, loops, `over`, element fan-out, `collect`, `like=`

Replaces, in the Decision, the bullets "Routing and loops" and "Nesting", and in the 2026-11-05 amendment the bullets
on nested fan-outs and the Phase 3 limit on a map over a node's list output. The format is `graph@2.0` (ADR-006).

- **Nesting.** A `pipeline` node holds its graph inline; its ports are that graph's inputs and outputs. Node ids are
  unique per level; a nested node's path is `<outer>/<inner>`, and node ids are distinct across one route's branches so
  a path names one node. `graph_digest` covers every level.
- **Routes are ordered cases.** A `route` node holds `cases`, each a `bool` output `when` (any declared task's, of the
  enclosing level) and a graph, and an optional `otherwise`. The first case whose `when` is true runs; with none true
  and no `otherwise`, every output is `Absent(content, not-routed)`. Every case and `otherwise` declare the same output
  names and types (`route_outputs_differ`). They compile onto pydra's `when=` and `select(n)`; a two-way route is the
  two-case form (owner decision 11).
- **Loops are pydra's `workflow.loop`.** A `loop` node holds `body`, `until` (a body output typed `bool`,
  `until_not_bool`), `carry` (a body input fed by the previous round's body output, `carry_unknown_port`) and
  `max_rounds` (≥ 1, a safety stop). Its outputs are the last round's body outputs plus `rounds: int`,
  `converged: bool` and `stopped`, one of pydra's reasons `until`, `max-rounds`, `cycle` or `absent`. senselab adds no
  convergence mechanics; what it requires of pydra's loop is the plan's § Loop requirements, L1-L7 (owner
  decision 12).
- **`over`.** A node with `over` runs once per group of that dataset grouping key; its record-bound inputs arrive as a
  list per group, in record order. The key is checked against the dataset's entities when a plan is made
  (`unknown_grouping_key`).
- **Element fan-out.** A `map` over a node's `list[T]` output is a split over that output, nested in the node's own
  splits. A node's splits are the longest of its inputs', every other a prefix of it; `nested_fan_out` remains only for
  splits that do not nest (two lists that would cross), a `gather` into a node still split over what it gathers, an
  `over` node fed per element, and a nested graph's output from a split node. Element identity is the content rule of
  owner decision 9; the format names no index.
- **`collect`.** Several `collect` edges into one `list[T]` port, with distinct positions dense from 0, give the port
  their sources in position order; its input identity is `gather_identity` over the sources' port identities in that
  order. Only `collect` edges share a port.
- **`like=`.** A task output declared `like=<input port>` is declared as that input's type or a list of it; in a graph
  its type is the concrete type wired into the input (`validate` resolves it in topological order), and the worker
  returns the input's class. So `signal.resample` of an `Audio` feeds an `Audio` port.
- `Graph.input_absent` gives a graph input `accept` or `drop`; every other input propagates an `Absent`.
- Until the runner runs them, the planner refuses a pipeline, route or loop node, `over`, a `collect` edge, a map over
  a node's output and `input_absent` with `NotRunYet` (Tasks 4b-4c, 6b, 6c).

Authority: owner decisions 11 and 12 (plan, Phase 4), Phase 4 Task 3.

## Amendment log

- 2026-11-01: route and loop predicates are any declared task with a `bool` output; no `decide` kind (owner, leakage audit).
- 2026-11-05: under Route A pydra is the graph runner above the `Executor`s, not an executor; node-supplied checksums, no byte representations; record lists zip per record; nested fan-outs refused by `validate`, a map over a list output not run in Phase 3 (Task 9b, P3-2).
- 2026-11-21: `PydraRunner` drives pydra's `GraphRunner` by the RFC 0002 §3.5 loop in place of `ExecutorWorker`; the protocol lists `poll`, `fragment_size`, `bind_epoch` and `submit_many(fragments, stop)` (route-B S1a).
- 2026-11-21: jobs run on pydra's `WarmPool` through a caller-owned `PoolSession`, results on a fresh `PortableStore` under senselab's identity and reuse rule; senselab's `Executor` protocol, `InProcess` and `Pool` are gone (route-B S1b).
- 2026-11-22: the store identity is `senselab-identity@2`, accepting pydra's absence-suffixed checksums; an @1 store header is upgraded in place, so an upgrade recomputes nothing (route-B S2).
- 2026-11-28: `graph@2.0`: pipeline nodes, routes as ordered cases onto `when=`/`select(n)`, loops as pydra's `workflow.loop` under § Loop requirements, `over`, a map over a node's list output as a nested split, `collect` edges, `like=` outputs; constructs not yet run are refused at planning (Phase 4 Task 3).
