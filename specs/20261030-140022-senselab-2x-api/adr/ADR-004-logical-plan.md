# ADR-004: The logical plan is separate from placement

**Status:** accepted, 2026-10-30.

## Context
Architect review §9 (R-45): the Plan mixed what is computed (identity) with where and how it runs
(placement). A restart on different hardware therefore changed the plan's identity.

## Decision
- **`LogicalPlan`** holds the graph (ADR-001) plus every resolution: model weight identities,
  catalogue defaults, profile slices, the input manifest, and the reuse policy.
  - Its hash is the **run identity**.
  - It contains no hardware, env, device, batch size or partition.
- **`Placement`** maps each logical node to a backend instance, stack, env, device class, batch
  plan, resource class and partition.
  - It is recorded in provenance and shown by `plan.explain()`.
  - It is never part of any identity.
- **`plan = sl.plan(...)`** returns both. `plan.run()` executes the placement.
- **Restart and site change.** A restart is `resume(logical_plan_hash)` with a **fresh placement**,
  so resuming on another site or after hardware changes is allowed. The reuse policy (ADR-002)
  governs results from the earlier placement.
- **The cost estimate** belongs to the placement.

## Consequences
- P-10 becomes checkable: laptop and cluster runs share a logical plan hash and differ only in
  placement.
- Batch formation and chunk grid enter identity only when a backend declares them output-affecting
  (ADR-002); otherwise they are placement.

- **Batch formation.** A backend has one formation: `mixed` when it is batch-invariant, whose jobs may share a request,
  and `single`, one job per request, otherwise. The key holds it only when the backend declares `batch_formation`
  output-affecting. It depends on neither a job's length nor its batch-mates (I-3), so every job is keyed without a
  length. The length is a hint of a job's size: it is measured from held inputs and, for an upstream input, is the span
  its result recorded (`UpstreamRef.length_ns`). A missing length fails no job.

- **Amended 2026-11-08 (sizing at run time and placement input, Phase 3 Task 20R; design
  [`calibration-probe.md`](../calibration-probe.md) §6, §10).** The placement carries no plan-time batch:
  `profiles._batch_size` is removed and a placement records batch 1. The batch per length range, the cuts of a
  fragment into items (at the upper prediction over the run's own input lengths) and the worker count are chosen by one
  pure function, `size(estimate, grant, config, lengths)`, which the Pool and the in-process executor call at run time
  and `explain()` calls at plan time with the stored estimate, never probing, so the plan's wall time, GPU hours and
  peak memory are each measured or labelled unmeasured. That is the cost estimate this ADR gives the placement. What a
  run needs per resource class is emitted as `placement-request@1.0`; placement values (`partition`, `time_s`,
  `max_workers`, `exclude`) are layered profile, then a per-run override, then the answer of a site hook named by the
  profile or the run (`placement-answer@1.0`), validated against the request. senselab holds no site scheduling
  policy. `exclude` is a floor: a layer's excluded nodes are added to the earlier layers' and no layer lifts one.
  None of it reaches a key.

- **One formation rule for plan and run.** `request_components(backend)` gives the formation, and the plan, the run, the
  call identity and the measure unit all read it there.

- **Amended 2026-12-28 (a stored output as an input, #945).** The manifest holds the content identity of an input that
  names a stored output: for an audio the one its entry records, under the run's identity policy. So the plan's hash can
  differ from that of the same value given in memory; the keys of the jobs do not. Its place in the store is an
  input source, in `inputs.json` beside the paths, and no part of the plan. A run of such inputs resumes in any process
  that opens the store. Planning does not read the samples of an audio: its entry's context holds its identity, type
  and clocks, and the job checks the content. Planning reads any other value once, and also an audio whose entry was recorded under
  another identity policy. A resume under another identity policy opens the stored outputs again under that policy. An
  output the store lacks is refused at planning, by record; one that is gone when its job starts is a gap of that job.

## Alternatives rejected
- **A single hashed plan.** A hardware change becomes a new run, and resuming across sites is
  impossible.
