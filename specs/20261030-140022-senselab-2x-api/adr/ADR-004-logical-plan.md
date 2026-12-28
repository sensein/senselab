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

- **Amended 2026-11-07 (batch formation, Phase 3 Task 18).** Batches form across the records of one node and one
  placement (`form_batches`). Each job's formation is its own: `mixed` for a batch-invariant backend, never keyed;
  `bucket:<grid id>:<index>` from its own input length on the packaged grid (`batching@1.0`) for a backend that
  declares `batch_formation` output-affecting, keyed; `single`, one job per request, otherwise. Which calls are
  bucketed is the 2026-12-26 amendment's rule. The key never depends on batch-mates (I-3); results may vary with padding within a bucket, which
  the Task 18 probe measures. A job's length is measured from its held inputs and, for an upstream input, from the
  span its upstream result recorded (`ResultRef.lengths_ns`, carried as `UpstreamRef.length_ns`), so keying reads no
  stored value. Before a run `plan_keys` keys a bucketed node fed by graph inputs; one fed by an upstream recording,
  and every node below it, stays unkeyed until that upstream runs, so status loses stale-result detection there.
  pydra's checksum is the key with the bucket index left out; events carry the job's true key.

- **Amended 2026-11-08 (sizing at run time and placement input, Phase 3 Task 20R; design
  [`calibration-probe.md`](../calibration-probe.md) §6, §10).** The placement carries no plan-time batch:
  `profiles._batch_size` is removed and a placement records batch 1. The batch per length bucket, the cuts of a
  fragment into items (at the upper prediction over the run's own input lengths) and the worker count are chosen by one
  pure function, `size(estimate, grant, config, lengths)`, which the Pool and the in-process executor call at run time
  and `explain()` calls at plan time with the stored estimate, never probing, so the plan's wall time, GPU hours and
  peak memory are each measured or labelled unmeasured. That is the cost estimate this ADR gives the placement. What a
  run needs per resource class is emitted as `placement-request@1.0`; placement values (`partition`, `time_s`,
  `max_workers`, `exclude`) are layered profile, then a per-run override, then the answer of a site hook named by the
  profile or the run (`placement-answer@1.0`), validated against the request. senselab holds no site scheduling
  policy. `exclude` is a floor: a layer's excluded nodes are added to the earlier layers' and no layer lifts one.
  None of it reaches a key; a bucketed backend's batch never spans two buckets.

- **Amended 2026-12-26 (one formation rule for plan and run, PR #848).** Whether a call is bucketed is decided per
  call, from its backend and its task's ports, by one rule the plan and the run both read (`fixed_formation`). A call
  is `mixed` when its backend is batch-invariant. It is bucketed only when its backend keys a bucket (declares
  `batch_formation` output-affecting) and one of its input ports, as the backend reads it (`input_types` over the
  declared type), is a Recording type; otherwise it is `single`, one job per request. A bucketed call's job is keyed
  `bucket:<grid id>:<index>` by the longest span of its recording inputs (a gathered list or an absent value does not
  count; a job with no counted length is in the first bucket), or `bucket:<grid id>` when an upstream recording's
  length was not recorded, which faults the job. The call identity and the measure unit hold the formation class
  (`bucket:<grid id>`, `single` or `mixed`), never a bucket's index; `request_components` refuses a formation off
  this rule.

- **Amended 2026-12-28 (a stored output as an input, #945).** The manifest holds the content identity of an input that
  names a stored output: for an audio the one its entry records, under the run's identity policy. So the plan's hash can
  differ from that of the same value given in memory; the keys of the jobs do not. Its place in the store is an
  input source, in `inputs.json` beside the paths, and no part of the plan. A run of such inputs resumes in any process
  that opens the store. Planning describes an audio by its entry's context (identity, length, clocks, channels and rate) and
  does not read it; the job checks the content. It reads any other value once, and also an audio whose entry was
  recorded under another identity policy or before the channels and rate were recorded. A resume under another identity
  policy opens the stored outputs again under that policy. An output the store lacks is
  refused at planning, by record; one that is gone when its job starts is a gap of that job.

## Alternatives rejected
- **A single hashed plan.** A hardware change becomes a new run, and resuming across sites is
  impossible.
