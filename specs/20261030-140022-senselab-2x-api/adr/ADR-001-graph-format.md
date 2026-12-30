# ADR-001: senselab owns the graph format; it compiles to pydra

**Status:** accepted, 2026-10-30 (owner: "senselab owns the graph format but make it compatible with
pydra"). Amended 2026-11-01, 2026-11-05.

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

## Amendment log

- 2026-11-01: route and loop predicates are any declared task with a `bool` output; no `decide` kind (owner, leakage audit).
- 2026-11-05: under Route A pydra is the graph runner above the `Executor`s, not an executor; node-supplied checksums, no byte representations; record lists zip per record; nested fan-outs refused by `validate`, a map over a list output not run in Phase 3 (Task 9b, P3-2).
- 2026-11-21: `PydraRunner` drives pydra's `GraphRunner` by the RFC 0002 §3.5 loop in place of `ExecutorWorker`; the protocol lists `poll`, `fragment_size`, `bind_epoch` and `submit_many(fragments, stop)` (route-B S1a).
- 2026-11-21: jobs run on pydra's `WarmPool` through a caller-owned `PoolSession`, results on a fresh `PortableStore` under senselab's identity and reuse rule; senselab's `Executor` protocol, `InProcess` and `Pool` are gone (route-B S1b).
- 2026-11-22: the store identity is `senselab-identity@2`, accepting pydra's absence-suffixed checksums; an @1 store header is upgraded in place, so an upgrade recomputes nothing (route-B S2).

## Amendment 2026-12-02: pydra computes the job checksum (Phase 4 Task 4d-2, owner decision 18)

This supersedes the Decision's "senselab registers byte representations for its types with pydra, and gives each node
its ADR-002 logical key", the 2026-11-21 statement that each node's job checksum is supplied and no byte
representations are registered, and the second amendment's supplied checksums and `senselab-identity@1` key.

- **A compiled node's checksum is pydra's digest of its record.** Each graph node compiles to a pydra task
  (`run_node`, declared version `NODE_VERSION`) whose keyed inputs are `call` (the `CallIdentity`), one typed reference
  per input port (`InputRef` for a graph input, `PortRef` for an upstream port, `ElementRef` for an item of a mapped
  list port, the list of `PortRef` in position order for a gather) and, under a `keyed` environment mode, the env lock
  (`EnvLock`). The worker's spec is a provided field whose provider name is not keyed (E-4: the record says a field is
  provided, not by whom), and the placement travels in the unkeyed input `carried` (E-3). Every one of these types has a
  registered digest (`register_digest(..., versioned=False)`, E-1), so `record_checksum` of the record is the job's
  checksum. No senselab version enters it, and no value is digested as `py@1`: pydra records which fields are provided in the clear (`task.provided` is `{"worker": ""}`), naming no provider (ADR-006 lists the pydra-owned parts of a record).
- **A node's outputs are a function of its task:** `port_<p>` for every output port, `scalar_<p>` for every `bool`
  port, `elements_<p>` for every `list[T]` port; never of its consumers.
- **The records node and the plan workflow** take a `GraphScope` (plan hash, branch path) and a declared version.
  No task supplies `checksum=` but the pool carrier (`HostCall`, `WorkerCall`) until Task 4d-7.
- **The pool job carries the node job's checksum and record** (`JobDoc.node`); the carrier's checksum is that checksum,
  and the store keys the entry by that record (`senselab-identity@6`, ADR-006). The graph runner, the pool, the store,
  `ResultRef.key_digest` and every event name a job by this one checksum.

### Fix round 2026-12-02 (Task 4d-2)

- A compiled node reads input port `p` as its input `in_<p>`, so no port name meets the node's own inputs (`worker`,
  `call`, `carried`, `environment`).
- Every compiled class (node, records node, plan workflow) declares its version and the code-hash tier `user`, so
  `PYDRA_CODE_HASH` and `PYDRA_USER_PACKAGES` reach no checksum.
- A node whose keyed env lock cannot be read is compiled unkeyed and fails its own jobs with `KeyedLockUnreadable`;
  every other node runs. Compiling opens and builds no env.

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

## Amendment 2026-12-29: pipelines at any depth (#1141)

- **Two levels.** A root pipeline, a loop's body, and a route's branch are each compiled from their leaf graph: every
  pipeline inside is inlined, its nodes at their whole paths. The pydra workflow therefore never has more than two
  levels, and a node's key is the same however deep it is written, since keys hold no path.
- **One item, read more than once.** pydra pairs the readers of one split, and makes a cross product of two splits over
  the same list. A node that has an item on two ports or in a list reads it through a `select(1)` node split over that
  list, one for all its readers. So does every reader of a list when a second step on each of its items is gathered.
- **A gather of a second step per item.** It reads a `select(2)` split over the list itself, beside the second step. A
  record whose list is empty then has its group, and the gather its empty list (#1150).
- These `select` nodes are pydra's own function: they have no job, no key, and no record. A job's read names the job
  that gave the value (`reads.upstream_reads`).
- **Accepted at plan now:** a pipeline in a pipeline, a loop's body, or a branch; a branch's output read by a pipeline;
  a gather over a second step per item; one item on several ports or in a list; and a pipeline that reads one record's
  value beside an inner node split less than it.
- **Still refused:** a node over the items of two lists, which have no common order, or over a list made per item; a
  route or loop that is not at the root; a pipeline that maps its own input at its root; and a route's output as a
  graph output, since results and lineage name one step per output, and each case has another.

## Amendment 2026-12-29: lists that mix inputs and results (#1141)

- **`graph@2.1`: a `map` edge may have a `position`.** The target runs once per element, as with any `map` edge, and the
  element is a member of the list its port takes. `collect` edges give the same port values that are the same for every
  run. In the builder this is `[p.map(x), step.out.y]`.
- The positions of a port are unique and without gaps, across both kinds of edge.
- A `map` edge without a `position` keeps its meaning: the port takes the element itself.
- Mapped graph inputs of one list pair by record. They are no cross product.
- A record that lacks one of the inputs is refused at plan, by its id. No other member takes its place.
- A `collect` edge may have a graph input as its source.
- The plan hash of a graph of `@2.0` is unchanged, since the digest leaves the format string out, and so are the keys of
  its jobs.
- **Alternative rejected:** `collect` edges only, with a pipeline around the step whose input is one record's value. The
  outermost pipeline would then refuse what an inner one takes.
- **Still refused:** either edge from a graph input to a node with `over`.

## Amendment 2026-12-29: an input that may be left out (#1142)

- A task declares it by `T | None`, after the inputs every call gives (`TaskSpec.optional`). The worker reads None.
- A graph declares its inputs that may be left out in `optional`, part of `graph@2.1` (amended before any release).
  Validation refuses one that an output, a list, or a port that needs it reads (`optional_input_needed`). A port of a
  nested graph may be left unbound when that graph declares its input optional. Only the one-node graph of a call or
  `.map` of a tool takes this from the task.
- A function pipeline declares it by `T | None`; its function is written once, so a test of the input for None is
  refused at definition, found in the source.
- A record without the input has no such port in its manifest row. `Plan.explain` says for how many records each such input
  is given and names the first few without it, and a plan warns when some give it and others do not. A `bind` to a name no
  record has is refused, as is a record's own input that the graph reads once for all records.
- Left out is not `Absent`: an `Absent` keeps its mode, and an earlier step that gave nothing never becomes None.
