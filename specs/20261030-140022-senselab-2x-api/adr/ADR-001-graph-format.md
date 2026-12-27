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
`route` and `loop` compile bullets are unchanged here; the 2026-11-28 amendment replaces them.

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

This amendment replaces two bullets of the Decision, "Routing and loops" and "Nesting". It also replaces the bullets of
the 2026-11-05 amendment on nested fan-outs and on the Phase 3 limit on a map over a node's list output. The format is
`graph@2.0` (ADR-006).

- **Nesting and paths.** A `pipeline` node holds its graph inline. The node's ports are that graph's inputs and
  outputs. Node ids are unique per level. A path has one grammar:
  - a pipeline's or loop's inner node is `<node>/<inner>`;
  - a route's inner node is `<route>/<case id>/<inner>`, or `<route>/otherwise/<inner>` for the default branch;
  - a loop round's `r<k>` appears only in event and provenance ids, never in a path or a checksum.

  Task 6b's branch ids and Task 5's checksum read this path. Node ids may repeat across a route's branches.
  `graph_digest` covers every level.
- **A nested graph has no records.** In a nested graph a `map` from an input splits over that input, so two mapped
  inputs cross. `over` is refused in a nested graph, because only the root graph groups. Either can be relaxed in a
  minor once it has a meaning. A nested graph returns only unsplit outputs (`split_nested_output`). A gathered output
  is reserved for a minor, as a field beside `outputs` (as `input_absent` sits beside `inputs`). It will not change
  the value type of `outputs`.
- **Routes are ordered cases.** A `route` node holds `cases`, each with an `id`, a gate `when` and a graph, and an
  optional `otherwise`. A gate is a `bool` output of a node of the enclosing level, or a `bool` input of that level.
  - The first gate that is not false decides; an `Absent` gate propagates (replaced 2026-12-10, see the Task 6b
    amendment).
  - With no true gate and no `otherwise`, every output is `Absent(content, not-routed)`.
  - Every case and `otherwise` declare the same output names and types (`route_outputs_differ`).
  - The branches agree on each shared input's type and absence mode (`route_inputs_differ`).
  - Routes compile onto pydra's `when=` and `select(n)`, and a two-way route is the two-case form (owner decision
    11). pydra's `add` takes one `when` and one `unless`. For three or more cases, "not any earlier gate" therefore
    needs a combined gate node or a pydra follow-up; Task 6b decides which.
- **Loops are pydra's `workflow.loop`.** A `loop` node holds:
  - `body`;
  - `until`, a body output typed `bool` (`until_not_bool`);
  - `carry`, at least one pair, each a body input fed by the previous round's body output (`carry_unknown_port`);
  - `max_rounds`, at least 1, a safety stop.

  senselab always passes `carry` to pydra explicitly and never takes pydra's by-name default. A round index is a
  later minor that maps to pydra's `index`. The loop's outputs are the last round's body outputs plus:
  - `rounds: int`;
  - `converged: bool`, which is `Absent` when `stopped` is `absent`;
  - `stopped`, one of pydra's reasons `until`, `max-rounds`, `cycle` or `absent`. pydra's `error` never reaches an
    output.

  `rounds` and `stopped` are recorded in provenance and the run's outputs, never in a task's result. Task 4c's
  `scalars` carries `bool | Absent` gates and `until` only. A core-pydra test pins the names and reasons against
  pydra. senselab adds no convergence mechanics; what it requires of the loop is the plan's § Loop requirements, L1-L7
  (owner decision 12).
- **`over`.** A root node with `over` runs once per group of that dataset grouping key. Its record-split inputs
  arrive as a list per group, in record order, whether they arrive by `plain` or by `map` edges. A `gather` into it
  means all records. The key is checked against the dataset's entities when a plan is made (`unknown_grouping_key`).
  A group's output may feed a per-record node, and each record reads its group's value. Feeding it into another
  group's node is `group_mismatch` for now.
  *Amended 2026-12-19 (owner decision "Extend gather").* A `gather` drops its source's last split, and the `over`
  node then groups what is still split over the records. A gather from a per-record node is therefore every record,
  as above; a gather from a node split over (record, element) is one flat list per group, every element of the
  group's records by record and then by element. An `over` node that no per-record or per-group read reaches is
  `over_without_records` at validation.
- **Element fan-out.** A `map` over a node's `list[T]` output is a split over that output, nested in the node's own
  splits, including over a per-record node's list output. A node's splits are the longest of its inputs' splits, and
  every other must be a prefix of it. The issues are distinct:
  - `nested_fan_out`: two splits that would cross;
  - `gather_into_split`: a gather into a node still split over what it gathers;
  - `over_fed_per_element`: an `over` node fed below the records.
  - `over_without_records`: an `over` node that no per-record or per-group read reaches (amended 2026-12-19).
- **Absent members of a gather** *(amended 2026-12-27, #1011).* A gather over records reads the elements of each record in
  the order of the record ids. A record whose list is absent has no element: a port that accepts absent values gets that
  absence at the record's place; for any other port the result is computed over the others and names the record. An empty
  list adds nothing and is never an absence. When an absence is of the environment, the group's result is listed in
  `results.failures` as `ComputedWithout`, with the record, and the element if it is one of several, because another run
  may take it in. An absence by content is only in the value and the lineage. Not listed yet: a step before the group
  that takes the absence itself, and a second step over the group that reads the first one's absent result (#1033).
  - `output_per_element`: a root graph output of a node split per element, which has no value per record or group;
    reported when a plan is made, not by `validate` (amended 2026-12-20; execution.md amendment 2026-12-20).

  Element identity is the content rule of owner decision 9; the format names no index.
- **`collect`.** Several `collect` edges into one `list[T]` port, with distinct positions dense from 0, give the port
  their sources in position order. Its input identity is `gather_identity` over the sources' port identities in that
  order. Only `collect` edges share a port.
- **`like=`.** A task output declared `like=<input port>` is declared as that input's type or a list of it.
  - In a graph its type is the concrete type wired into the input; `validate` resolves it in topological order. The
    worker returns the input's class, so `signal.resample` of an `Audio` feeds an `Audio` port.
  - Across a pipeline boundary the same rule holds, implemented in Task 5. A nested graph's declared input type is a
    bound. Its port and output types in the outer graph, for pipelines, route branches and loop bodies, are resolved
    against the types wired in. A loop's carried output must resolve to its input's wired type.
- `Graph.input_absent` gives a graph input `accept`, or `drop` for a `list[T]` input. Every other input propagates an
  `Absent`.
- Known limits, each additive later: zipping two list outputs of one node, `list[list[T]]` port types, and a graph
  name.
- Until the runner runs them, the planner refuses each of these with `NotRunYet` (Tasks 4b-4c, 6b, 6c):
  - a pipeline, route or loop node;
  - `over`;
  - a `collect` edge;
  - a map over a node's output;
  - `input_absent`.

Authority: owner decisions 11 and 12 (plan, Phase 4), Phase 4 Task 3 and its fix round 1 (controller rulings).

## Amendment 2026-12-08 (second): element correspondence is pydra's

Replaces, in the 2026-11-05 amendment, "record lists zip per record, both within one node mapped over several of them
and where mapped upstreams meet", and adds to the 2026-11-28 amendment's element fan-out bullet.

- A compiled node names every stateful upstream it reads, the records, a split node, and the per-record copy of an
  element gather, in one scalar splitter, beside its element field when a `map` from a node's list port splits it:
  `("_side", "v")`, `("_e", "v")`, `("_b", "_e")`. pydra pairs them by state key and adds no axis (vendored r13).
  senselab never leaves pairing to pydra's default, an outer product, and never re-implements it.
- A gather over a per-element node reads a copy of it combined over its element field: one list per record, in item
  order.
- A job's upstream reads are the results `GraphRunner.upstream(job)` names, at the item its resolved element reference
  names. No senselab function maps an element tuple to an upstream element.
- The runner runs a gather over an element split, an element split also fed per record, a plain input from a
  per-element node into an element split, and a node reading per-element inputs from several nodes over one list. An
  element split of two `map` edges, or over a per-element node's list, stays `NotRunYet`, and so does a gather over
  a per-element node not itself split over a list, until an empty upstream group is an empty group in pydra (G-27).

Authority: Phase 4 Task 4d-8; G-23/G-24 design (R-5..R-7).

## Amendment log

- 2026-11-01: route and loop predicates are any declared task with a `bool` output; no `decide` kind (owner, leakage audit).
- 2026-11-05: under Route A pydra is the graph runner above the `Executor`s, not an executor; node-supplied checksums, no byte representations; record lists zip per record; nested fan-outs refused by `validate`, a map over a list output not run in Phase 3 (Task 9b, P3-2).
- 2026-11-21: `PydraRunner` drives pydra's `GraphRunner` by the RFC 0002 §3.5 loop in place of `ExecutorWorker`; the protocol lists `poll`, `fragment_size`, `bind_epoch` and `submit_many(fragments, stop)` (route-B S1a).
- 2026-11-21: jobs run on pydra's `WarmPool` through a caller-owned `PoolSession`, results on a fresh `PortableStore` under senselab's identity and reuse rule; senselab's `Executor` protocol, `InProcess` and `Pool` are gone (route-B S1b).
- 2026-11-22: the store identity is `senselab-identity@2`, accepting pydra's absence-suffixed checksums; an @1 store header is upgraded in place, so an upgrade recomputes nothing (route-B S2).
- 2026-11-28: `graph@2.0`: pipeline nodes, routes as ordered cases onto `when=`/`select(n)`, loops as pydra's `workflow.loop` under § Loop requirements, `over`, a map over a node's list output as a nested split, `collect` edges, `like=` outputs; constructs not yet run are refused at planning (Phase 4 Task 3).
- 2026-12-08: a pool job is the graph runner's job of its compiled node, its checksum pydra's: no task supplies `checksum=` (Phase 4 Task 4d-7; execution.md amendment 2026-12-08).
- 2026-12-08: element correspondence is pydra's: a node names every stateful upstream in one scalar splitter, a job reads what `GraphRunner.upstream` names; the three element refusals are lifted (Phase 4 Task 4d-8).

## Amendment 2026-12-09: routes compiled (Phase 4 Task 6b)

- **Branch nodes.** A route at the root compiles onto pydra, and its branch nodes run at the root at their paths.
  - Case `k`'s nodes are added with `unless=` the gates of the cases before it, in order, and `when=` its own gate.
    Each gate is a task node's `scalar_<port>`.
  - `otherwise`'s nodes get `unless=` every gate.
  - pydra consults the `unless` gates in order, then `when` (r20, ADR-009).
- **The gate rule (owner, 2026-12-10).** Walk the gates in case order. The first gate that is not `False` decides:
  - `True` runs that case;
  - an `Absent` gate makes every remaining branch job and every route output that `Absent`, with its class and cause
    kept, whatever its class, content or environment;
  - all `False` runs `otherwise`, or gives `Absent(not-routed)` when there is none.

  Gates after the deciding one are not consulted. A lenient reading is written as a predicate task that accepts an
  `Absent` and returns `False`. This replaces the 2026-11-28 bullet "An `Absent` gate is not true, so the next case is
  tried".
- **Outputs.** Each route output is a `select(n)` over the gates in order and the branches' outputs, where `n` is the
  number of cases plus `otherwise`. The coordinator completes each `select` job with pydra's own function.
  - pydra's `select` up to r18 skipped an `Absent` condition as if it were false.
  - From r20 it returns the condition, so the merge follows the gate rule.
- **Resume.** A route decides only on the gates it is given in that attempt.
  - A gate the store serves (a `bool` or a content `Absent`) gives the same branch.
  - A gate that is recomputed, such as an environment `Absent`, which is never served, decides anew in that attempt.
  - Branch jobs are keyed on their inputs, not on the gate, so a partly stored branch resumes its missing jobs only.
- **Refused at plan (`NotRunYet`):**
  - a route that is not at the root;
  - a gate that is not the output of a root task node;
  - a gate split other than its branch node's own split, or a prefix of it;
  - a route with no output;
  - a branch that holds a pipeline, route or loop, or joins its nodes by anything but plain edges;
  - a route output read by anything but a plain edge, read by a pipeline, read under `over`, or used as a graph
    output.

## Amendment 2026-12-11: loops compiled (Phase 4 Task 6c)

- **The round body.** A root loop compiles to pydra's `workflow.loop` over its body's nested workflow, the same class
  a pipeline compiles to (`scope` and its ports' references, a declared version). `until` is the body's
  `scalar_<until>` output, typed `bool`. Each carried `in_<port>` is fed by the round before's `port_<output>`.
  `max_rounds` passes through. No `index` is given, so no round number enters a checksum, and pydra's repeated-checksum
  stop (`cycle`) fires on a round whose carried references repeat an earlier round's (§ Loop requirements L3, L4).
- **Round ids.** Round `k`'s nodes are `<loop>/r<k>/<node>` in events, results and provenance. The leaf graph holds a
  loop body's nodes once, at `<loop>/<node>`, as round one; `LeafGraph.loops` holds, per loop, the edges that feed a
  carried input from the round before, which replace that input's edges in every later round (`kernel.rounds`).
- **Outputs.** Each loop output is a `select(2)` over `converged` and the last round's value, taken whatever the stop.
  An `Absent` `until` stops the loop (`stopped="absent"`) and makes each output that `Absent`, its class and cause
  kept, as an `Absent` route gate does. An environment `Absent` is recomputed on resume, so a resumed loop decides
  anew from that round.
- **How a loop ended.** Each element's `rounds` and `stopped` (`LoopEnd`) are recorded, as this ADR's 2026-11-28
  amendment requires: in a `loop` event (`run-event@8.0`, ADR-006), in a `senselab:LoopEnd` activity (ADR-010), in
  `Output.loops` of the record's `results()`, and in `RunOutcome.loops`. No node reads them. `RunOutcome.loops` and
  the event may hold pydra's `error`; it is not a graph output.
- **A repeated round.** The run's record store serves no workflow job, so a round whose checksum an earlier round of
  the run had is expanded, and its jobs are served as twins (`cache_hit`). The loop still stops on the repeat.
- **Resume.** A round's jobs are looked up under their own keys, so a resume serves the committed rounds and runs the
  rest (L5).
- **Explain.** A loop round's job is counted as pydra's plan reaches it over the store. A body node is deferred while
  any element of its loop may run another round: its newest counted round is not at `max_rounds`, and the loop has
  not ended.
- **Refused at plan (`NotRunYet`):**
  - a loop that is not at the root;
  - a body node split other than its loop (a fan-out inside the body);
  - a carry into an input no body node reads;
  - a read of a loop's own `rounds`, `converged` or `stopped`;
  - a loop output used as a graph output.
