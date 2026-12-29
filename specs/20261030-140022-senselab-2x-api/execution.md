# senselab 2.x execution design: pools, GPUs, substrates, and the pydra boundary

Status: draft, revised after review. This document refines `design.md` §4.4, §4.7, §4.8 and §4.9.
Identity rules (the logical key, execution context and reuse policy, I-1..I-9) are in [ADR-002](adr/ADR-002-identity-v2.md) and `design.md` §4.8, and are not repeated here.
The case for pydra is in [`engine-choice.md`](engine-choice.md). pydra changes are cited by their
ids in
[proposal 0001](https://github.com/nipype/pydra/blob/enh/execution-extensions/proposals/0001-execution-extensions.md).
Extension points: [`pydra-extension-points.md`](pydra-extension-points.md).

Principles: P-2, P-5, P-6, P-7, P-8, P-10, P-22, P-25, P-34.

## 1. The question

A single run can mix:
- CPU nodes and GPU-only nodes;
- nodes served by a long-lived engine (vLLM, vLLM-omni);
- nodes in isolated envs, some on end-of-life Python;
- local and Slurm substrates.

This document says how they mix, and which parts are generic (pydra) and which are senselab's own.

## 2. Layers

| Layer | What it is | Home |
|---|---|---|
| **L0 Environment** | A locked env (uv venv, or pixi for R/Java/native stacks) with the worker runtime as an overlay. Numerics and protocol identities follow I-2. | pydra: `Environment.checksum()` (G1), `Venv` + runner (G2). senselab: env building, CUDA routing, `senselab_worker` |
| **L1 Resident resource** | State a worker loads once and serves to many jobs: a model on a device, or an engine service. Keyed by identity, with LRU under a budget. | pydra: `provided=` objects + batching (H0, H). senselab: the model-cache provider, `serve_in_venv`, `VllmServer` |
| **L2 Pool** | Worker processes of one resource class, pulling from a lease queue on shared storage, started by a substrate. | pydra plugin `pydra-workers-pool` (I). senselab: site profiles |
| **L3 Placement** | Assigns each job a resource class, env, device, batch and stack, with `explain()`. | pydra: `ComputeResources` (F1), routing (F2). senselab: placement policy |
| **L4 Graph** | Nesting, ports, fan-out, routing, loops, the ready set. | pydra, Route A (section 4), with a fallback (`design.md` §4.9) |

Boundary rule: a feature goes to pydra when it means something for a task that is not senselab's.

## 3. A mixed run

```
 LogicalPlan + Placement ──► coordinator ──► queue/cpu   queue/gpu:a100#<model id>   queue/svc:<service id>
                                 ▲  epoch file (efficiency fence) │                          │
                                 └──── results (store) ◄── pool workers on local / Slurm substrates
```

### 3.1 Coordinator
- **What it holds:** the plan and the graph. It releases a job to its queue when the job's inputs
  exist in the store, and marks descendants complete, typed-absent or failed.
- **The `LogicalPlan`** carries every resolution, and its hash is the run identity
  ([ADR-004](adr/ADR-004-logical-plan.md)).
  - A restart is `resume(logical_plan_hash)` with a fresh `Placement`.
  - A restart never re-resolves `@main`. It may re-probe hardware and re-place nodes.
- **Correctness comes from idempotence, not fencing** ([ADR-003](adr/ADR-003-storage-leases.md)).
  - Jobs are content-addressed, and results are first-writer-wins by rename.
  - A second coordinator therefore causes duplicate work, never a wrong result.
  - An epoch file makes a stale coordinator stop releasing; it is an efficiency fence only.
- **Route choices and loop rounds are stored as results,** so a restart replays them rather than
  recomputing them.
- **It runs as a small CPU job,** never on a login node.

### 3.2 Queues and workers
- **Queues:** one per (resource class, resident identity): `cpu`, `gpu:<type>`, `mps`, `svc:<id>`.
  Items are plan fragments (job, input refs, env, tunables), never pickled objects.
- **Workers:** `senselab execute --pool <dir> --classes <list>` is a host `senselab_core` process that drives the
  queue's env through the one worker protocol (amended 2026-11-10, P3-35; `senselab_core/cli.py:295-305`,
  `runtime/execution/pool_worker.py:1-4`, `:844`); it does not itself run inside the env. A worker claims a batch from one queue, runs it, commits per-item results by atomic
  rename, and renews its lease.
- **Batches return a result per item.** A failing batch is bisected so one item cannot fail its
  batch-mates.

**As built (Phase 3 Task 15a, P3-35, P3-36).** `runtime/execution/pool_worker.py`; `senselab execute --pool <run
dir>/queues --classes <list> [--profile NAME]` runs `serve_pool`.

- **One host process, one protocol.** The pool worker is a host `senselab_core` process. It builds each claimed
  item's jobs from the run's plan (`run_plan`, latest placement) and bound inputs (`bind_sources`), groups the jobs
  of one claim by plan, node and placement, and sends each group through `execute` and the process's `WorkerSet`,
  so every backend is reached by the one worker protocol. It logs each job `claimed` under the current epoch's
  attempt (`Epoch.attempt`), and commits each item with `report` once all its jobs have outcomes. An item whose
  jobs cannot be built (no plan, another plan, an input that no longer binds) is given the outcome `dead` with
  that failure, so the `Pool` applies the class's effect.
- **Quantum.** The coordinator splits a fragment into items of its unit's sized quantum, each item's placement carrying
  the sized batch (`size`, Task 20). The worker claims from the class whose oldest waiting item (`Queue.oldest_age_s`)
  is oldest: one item, or one-job items gathered up to `pool.quantum_items` jobs (`Queue.claim(max_jobs=,
  singles=True)`); on a queue it has not run yet, one item alone, so the model load falls on one item. It stays on that class until it has claimed
  `quantum_items` jobs or `quantum_s` seconds have passed (the ceilings), then takes the class with the oldest work
  again, which may be the same one. Each item's outcome carries the worker's `Sample` of it (wall, jobs, input
  seconds, baseline and peak memory, cold or warm), from which a calibration round's measure is read. Items of a held env are not claimable. It exits once nothing has been claimable for `pool.idle_polls` polls of `pool.poll_s`.
- **Renewal.** Claim leases beat from their own renewers (Task 12); the worker also proves them (`Claim.renew`)
  every renewal interval (`lease.renew_fraction × lease.stale_after_s`) while it waits for a claim's outcomes,
  which run on a thread. An item whose lease was lost is not reported; another claimer takes it.
- **Load failures are the env's (fix round 1).** A worker that fails to start or load raises `WorkerLoadFailed`
  (an `infrastructure` fault, its cause chained) from `WorkerSet`, whatever it raised: a `WorkerFatal` at load, a
  load timeout, a worker lost before ready, and a server that did not start or attests another model
  (`VllmStartError`, `AttestationMismatch`; fix round 2). A server's start lease that is busy or unreadable
  (`LeaseTimeout`, `LeaseUnavailable`) is not a load failure and keeps its own class (fix round 3); a pool worker
  gives an item whose start lease is busy back unreported, so a busy lease never charges an env's
  `infrastructure_replacements`. The public API's envelope for a load failure is `worker_load_failed`, naming its
  cause's type and message, or `server_start_failed` or `attestation_mismatch` when the cause is one of those, so a
  load failure is never reported as `invalid_call`. It is never bisected: the jobs of the request get it once, and the
  `Pool` counts it toward the env's infrastructure budget and holds the env. A broken env costs one worker start
  per claim, not 2n-1.
- **Bisection (P3-36; one engine, 2026-11-11, R-288).** `execute` is the one place a request is split, for `InProcess`
  and the Pool alike (ADR-009, amendment 2026-11-11); `bisect_resource` and the Pool's own split are gone. Only a request
  to a loaded worker is split, and two triggers split it (`trigger_of`, `job.py`): a *resource* trigger, an exception of
  class `resource` (`WorkerTimeout`, `WorkerOOMKilled`, `ValueTooLarge`, a `MemoryError` in the host; `LeaseTimeout`
  never, though it is a `TimeoutError`) or `ran_out`, a request of several jobs that each answered a resource fault; and
  a *crash* trigger, `WorkerLost`, `ProtocolError` (the host discards the worker after one, as after `WorkerLost`) or a
  `WorkerFatal` raised by a request (`from_load` false) that the worker did not type `resource`; one it typed `resource`
  is a resource trigger. A load (`WorkerLoadFailed`, a `WorkerFatal` with `from_load`)
  is never split or retried: it is the env's.
  The jobs are split in halves, each sent again, until the failing job is alone. A lone job that ran out is `Failed`
  with the fault under its own key (`job_key`). A lone job whose worker was lost is sent again to a fresh worker, and
  once it has been lost `faults.crashes_charged` times in a row it is `Failed` with `ItemCrashedWorker`, a content
  fault charged to the item; a job that completes on a fresh worker is not charged and is no failure, but each loss it
  survived is reported in the item's outcome record (`survived`) and recorded by the `Pool` as an uncharged `failed` event
  counted toward the env's `infrastructure_replacements`. A failure of one item inside a request is reported as it is. Any other exception fails the jobs of the request
  that raised it and only those: a half that completed keeps its outcomes and is committed. Each request the engine
  split, and each lone request it retried, is a `RequestReport` marked `bisected` or `failed` with its fault class, which
  the Pool records as `Sent`; nothing that ran twice is stored twice.
  The cancel flag a claim gives `execute` is read before each request and after each exception, so the `WorkerLost`
  that `WorkerSet.abandon` causes ends the claim and is neither split nor retried; `execute` raises `Abandoned` with the
  outcomes already final.
  Task 24-3 left a mid-request `WorkerFatal` unsplit in the Pool, since a reload failure raised the same type; the
  type now tells a load from a request, so a request's fatal is a crash and a reload's stays a load.
  `InProcess` no longer raises on `WorkerLost`, `WorkerFatal` or `ProtocolError`: it splits and charges as the Pool
  does. It keeps no sizing record and writes no `oom` record, since its batch comes from estimates only a pool run feeds.
- **A lost claim stops its request (fix round 1).** When a claim's lease is lost (`Claim.renew` gives up an
  item), the worker releases the claim's other items at once, so an in-process request that cannot be stopped never
  holds their leases past the stale bound (fix round 2); it then cancels the claim's remaining work, abandons the
  request in flight (`WorkerSet.abandon(thread)` closes the worker processes that the claim's own runner thread holds,
  so their `run` raises `WorkerLost`, and leaves every other thread's workers alone; an in-process host or server
  backend cannot be stopped and is waited for), commits nothing for it, and takes no new claim until the request's
  thread has stopped.
- **SIGTERM.** On the main thread `serve_pool` installs a SIGTERM handler for the call (`PoolWorker.halt`): it sets
  `stop` and wakes the wait for outcomes. The worker abandons the request in flight, waits up to `join_s` (a worker
  client's shutdown bound by default) for its thread, commits the items whose jobs finished, releases the rest
  (their leases are removed, so they are claimable at once) and returns 0.
- **Idle exit and respawn.** Items under another worker's live claim, and items of a held env, are not claimable,
  so a worker with only such work exits after its idle polls even if that holder later dies. Keeping workers alive
  is the substrate's job: the coordinator's substrate (`Substrate.ensure`, Task 16) starts workers again while its
  queues hold work.

**As built (Phase 3 Task 20R-7a).** `runtime/execution/pool.py`, with its items, followed fragments and unit states in
`pool_parts.py`. The Pool no longer calibrates: a unit's measure is an `Estimate` read through `MeasureSource`, and its
computed jobs move through the `ProbeState` of `calibration-probe.md` §7.1.

- **Units.** Every unit the Pool reads or writes is built by `UnitResolver.unit` (the env record and the hardware
  index only), under the decoder `decoder_of` gives the fragment's jobs. A unit that cannot be built is `Unresolved`
  and runs the safe values (`size(None, …)`); a slurm env is one such, since its node, platform and numerics are not
  known before a worker starts. On a local substrate the Pool resolves the class as this host's report, the rule the
  resolver and `explain` use; when that class is not in the hardware index the unit is `Resolving` and its computed
  jobs wait for a worker's ready mark. A worker's hello (`workers/<id>`, its `HardwareClass` per queue) is written
  into the index (`MeasureRoots.note_seen`, write-once); the first hello of a class decides it, and where it
  disagrees with the prediction the hello wins: units are built with it from then on. A `Resolving` queue wants one
  worker, so the wait costs no extra start.
- **Servable jobs bypass the state machine.** `ResultStore.admits` is asked of each job's key digest in the context its
  env gives (`servable_jobs`, on `pool.admit_threads` threads, the predicate `explain`'s counts use); jobs it admits
  are put at once, in every state, in items of `quantum_items` that end on request boundaries. Where the env is not
  known every job is computed. An entry under an old context is not admitted, so its job is computed and probed.
- **Lookup.** The estimate is `MeasureSource.get(unit)`. It is used as it is when its unit of input is `none`, or it
  measures a slope and every known length of the jobs lies in the lengths it measured; otherwise `Probe.plan` plans
  over the held jobs against the roots' pooled observations and regime records, so only the strata they do not cover
  are probed, and `bucket_edges` come from the backend's formation (`bucket_edges`) whether or not an estimate exists.
  A plan with no `SINGLE` item, and no warm-up a batched phase could use (a batched phase needs a device memory fit),
  is not run: the unit is `Measured` by its estimate, else `Unmeasured`, and a unit probes at most once per run.
- **PeerWait.** `MeasureRoots.probe_lease` returns the lease or `PeerProbing`. A unit that finds a peer's lease waits,
  re-reading once per `pool.poll_s` on the Pool's clock, until the peer's lease is gone or `peer_wait_s` has passed;
  it then returns to `New` and plans only what the peer's observations leave uncovered. Having waited once, it takes
  a lease still held by the peer as `Unleased` and probes without waiting again.
- **Probing.** A probe has an id and a queue `<queue>~probe-<id>`. The Pool records the unit's resolved class on that
  queue (`Queue.set_probe_hardware`) before it puts anything, with `put_probe`; a worker takes the serve lease only
  when its own class is the one recorded, so a queue with none recorded is served by none. `WARMUP` and `SINGLE` items
  are put together; a request that comes back `served` has its item replaced from the stratum
  (`Probe.replace_served`); when they have outcomes `Probe.estimate` runs and `Probe.plan_batched` adds the `BATCHED`
  items inside the seconds left. The budget counts the walls of warm requests (those after the model's load) in the
  observations read: past `probe_s` no further phase is planned and the probe ends with what it has, its unclaimed
  items left to run as the ordinary work they are. The model load and the waits between phases do not count.
  After the lease's stale window (`lease.stale_after_s`, on the Pool's clock) with no item claimed or finished, the
  unit is `Unmeasured`: its unclaimed probe items are dropped from the followed fragment and their jobs run as
  production. A retry is never a probe item.
- **End of a probe.** The observations are written (`MeasureRoots.put_observations`, `obs/<probe id>.json`) once the
  probe lease is proven (`Lease.prove`), the lease is released, and the held jobs are put cut and batched by
  `size`; each probe job's result is yielded like any other. `Unmeasured` writes its warm observations too. The
  held jobs of one unit are put in one `size` call per fragment; an item's jobs of one batch share its placement's
  `batch_size`, so the Pool and `InProcess` give each job the same batch.
- **Workers wanted.** A probe queue wants none. The queue a probe measures wants, beyond its sized work, one worker
  per probing unit; sized work is the slowest measured unit's seconds per job over `target_wall_s`, within the items
  waiting and the class's workers; an unmeasured unit's is `unmeasured_workers`.
- **One extrapolation log per run**, made again by `bind_epoch`. `Pool.probes` maps each unit probed to its probe id,
  the digests of its items and their jobs.
- **Removed here, left to Task 20R-7b:** a resource fault no longer grows the unit's measure (`_grow`); the `oom`
  record that replaces it is 7b's. Resource faults still move a job to the next larger class.

**As built, fix rounds 1 and 2 (Task 20R-7a).** `runtime/execution/probe_machine.py` holds `ProbeMachine`, a class over a
`Host` (queues, worker marks, live workers, fragment reads, `produce`, `wake`); its other inputs are the clock, the
`UnitResolver`, the measures and roots, and `Probe`. `Pool` composes it and is its host (`_PoolHost`), so the machine is
tested with a host of fake queues (`probe_machine_test.py`). What changed against the block above:

- **Pending causes wait in `Resolving`.** A unit that cannot be built because its node, hardware or env is not yet known
  (`Pending`: a slurm node, hardware not in the index, an unbuilt env) is held and built from the first hello's
  `worker-ready@1.0` mark; only a final cause (the mark names no class, an env failed to build or is unreadable, two
  decoders) runs the safe values. A worker reads the backends of its queues from the run's placement of its latest
  attempt (`private/placements/<attempt>.json`, written by `prepare`) and builds each env before it writes the mark.
  Each env entry is `env_entry` (the §3.1 fields but the decoder, held to `MeasureEnv`'s filter; `driver` is the torch
  build only); a server's `driver` is completed from `service_of` by the coordinator. An entry is keyed by
  `<task>~<backend name>`, not by env name, since two backends of one env name carry their own overlay. A mark lacking
  the backend's entry demotes only a pending unit: a unit this host resolves is placed as it is. Only another major of
  the mark's format is no mark (logged once); a later minor is read.
- **Held parts are checked like flights**: a part held in `Resolving`, `PeerWait` or `Probing` raises `QueueHeld` and
  `WorkersBroken` as a flight does. `calibration.resolve_s` bounds `Resolving`, from the first poll with a live,
  non-pending worker of the queue; past it the unit runs the safe values and the Pool logs why, once per queue. A
  `Resolving` unit wakes the scaler, so a worker starts. A mark is placed against its parts once, when read. Every
  change to the unit states and the resolving parts is made under the machine's lock, the one `counts` reads under.
- **A closed probe queue.** The stale window runs from the probe queue's last claim or outcome. Past it the Pool writes
  the queue's `closed` mark (`Queue.close_probe`), which a worker checks before it takes the serve lease or claims
  (and drops a lease it holds on a closed queue); items under a live claim finish there, and their jobs are put as
  production only if the claim goes stale.
- **The F2 filter covers the env.** A probe queue records the unit's class and the backend's env
  (`Queue.set_probe_unit`, which replaces `set_probe_hardware`); a worker takes the serve lease only when its own class
  and its env for that backend (`env_identity`: lock, wheels, platform, numerics, threads, torch build) equal them. A
  queue recording none is served by none.
- **A disagreeing hello** places every unit built from the prediction again: a probing unit's queue is closed, its
  finished items' observations are written under the class of the worker that made each, and its parts return to
  `Resolving`; a finished unit is dropped, its put items keeping their sizing.
- **Workers wanted** count quanta of jobs (`ceil(work / quantum_items)`), not items, so one-job items start no more
  workers than a quantum of jobs does. The unmeasured unit's lengths and bucket edges are read in the kind its jobs
  hold.
- **Evidence.** `local_probe_test.py` runs real `senselab execute` workers through `Local`: a run probes, a second run
  over the same measures root plans none and its estimate's source names the first's probe, a run after the env's
  `wheel_set` changed is another unit and probes again, and a run whose env is unbuilt when planned resolves at its
  worker's mark and probes. The no-identifier test builds the mark from a `local:` model's plan and an env whose index
  is a mirror URL with userinfo.

### 3.3 Fault taxonomy

Faults are classified at the source by the worker runtime's error table
([ADR-009](adr/ADR-009-migration-kernel.md)). An unclassified exception counts as `infrastructure`
and is reported as a classification gap.

| Class | Examples | Effect |
|---|---|---|
| content | decoder error on this input, invalid params | charges the item's retry budget; after the budget, the item goes to `dead/` and its descendants become typed failures |
| infrastructure | handshake refusal (version skew), lost service, preemption, storage error | the item is re-placed without charging its budget; the plan reports the fault; claims of the env stop once the `Pool` holds it (a pool worker itself keeps claiming other envs' items) |
| resource | OOM, timeout from contention | re-placed with a larger grant or a smaller batch; not charged |

When one env or one worker is broken, the fault is reported against the env or worker, never
spread across a million items.

**As built (Phase 3 Task 14, P3-33, P3-34, P3-36).** The `Pool` applies each effect once, with the budgets of the
profile's `faults` section. A fault with `gap: true` is treated as infrastructure whatever its class. A retry is a
one-job fragment of the next `attempt`, logged `failed` then `queued` by the coordinator; only the final failure is
yielded to the runner, read back from `dead/<key digest>.json`.

| Class | Budget key | As built |
|---|---|---|
| content (not a gap) | `content_attempts` | charged; queued again until the item has that many charges, then dead |
| resource (not a gap) | `resource_replacements` | uncharged; moved to the class with the least memory above the current one, on the same device and GPU type; at most that many moves, then (or with no larger class) dead |
| infrastructure, or any gap | `infrastructure_replacements` (a lone job lost `crashes_charged` times on fresh workers is a content fault, `ItemCrashedWorker`, charged to the item, and holds no env) | uncharged; queued again on the same class; once one env has that many failures in the current epoch (counted from that epoch's `failed` events on disk, so a coordinator restarted within the epoch keeps the count, and a new epoch starts afresh) it is reported once as `BrokenEnv` and held on each queue it is seen on (`held-<epoch>-<env label>`), only its own items: claimers skip items of a held env and other envs on the class keep running. `QueueHeld` stops the run; no item is failed (a held job is logged `queued` again), so a later epoch runs them |

A worker's reported result is yielded only when it names the job's own logical key (`job_key`; any other key is a
content fault `WrongKey` of that job, never a yield) and the store holds its outputs; one it does not hold is a
`MissingOutput` gap and is retried. The resource budget counts moves, so the laptop profile's
`resource_replacements: 0` fails a resource fault at once. The class decides the effect: a worker's `charged` flag is
not read, so a content record that is not a gap is charged whatever it says. A `WrongKey` is a charged content
fault and charges replay from the queues' outcomes, so a worker bug that reported wrong keys leaves its jobs in
`dead/` for the run; those `dead/<key>.json` files are removed by hand once the worker is fixed. Holding an env passes the epoch fence
first, and a hold counts only for its own epoch or a newer one, so a stale coordinator can never hold work of the
current one.

### 3.4 Scheduling and memory
- **Claim order.** Queues keep time-ordered index segments, and workers claim the oldest item
  first, in O(1) amortised (ADR-003).
- **A resident model is a cache, not a reservation.** A worker yields after N jobs or T seconds
  when another queue it can serve has older work.
  - Workers being alive is what guarantees progress.
  - Latency is not bounded when the cluster grants no workers.
- **The plan checks** that the caps cover the models that must be resident at the same time.
- **Device memory in 2.0** uses static caps per resource class. An OOM is a resource fault, so the
  job is re-placed with a smaller batch and the item is not charged.
  - A host-local `flock` token budget per device is the designed next step, adopted when the scale
    ladder shows the need (design §6.4).
- **A fault's class survives every wrapper (R-287, R-289, R-292, R-257).**
  - A `WorkerLoadFailed` and a `WorkerFatal` take their class and gap from the record they carry, so a load that ran
    out of memory is a resource fault and is re-placed on a larger class. Neither is ever split, because a request is
    split only when it went to a loaded worker; a reload of an evicted state inside a request is a load.
  - **A load is not an item.** A class stated at load never charges an item: a content fault stated at load is the
    environment's and counts against it as infrastructure. A resource fault at load that cannot move to a larger
    class, because none exists or the replacement budget is spent, counts against the environment too and holds it
    after the usual retries; no item is marked dead. The record says it came from a load (`load`).
    A load's failure is no batch's fault: it writes no `oom` record. A load fault re-placed on a larger class is
    marked `replaced` on its `failed` event and is not counted against the environment. The Pool and `senselab status`
    count an environment's failures by one rule (`FaultRecord.counts_against_env`).
  - A `FaultRecord` is built by `of` (a wire record), `from_exception` (through `error_record`) or `gap_of(kind,
    message)`, the constructor of a gap; no call site writes a literal class.
  - One mapper, `server_fault`, types a server's failure at the client boundary for both server paths: a timeout or
    connect failure, or an HTTP 408, 429 or 503, is `ServiceUnavailable` (infrastructure); another 4xx is content; a 507
    or a 5xx naming memory is resource; any other 5xx is infrastructure.
- **A GPU-only task with no GPU class** in the execution profile fails planning and names the
  node. It never falls back to CPU silently.

### 3.5 Services
- **What a service is:** a resident resource in a pool worker of class `svc`. Its process runs in
  an `Env.server` env.
- **Registration:** a service is a registry entry `{identity, endpoint}` under a renewed lease,
  whose beats are its liveness (ADR-003, amended 2026-11-07).
- **Lifecycle:** each consumer holds a lease on the service. The service exits when no consumer
  lease has been live for `services.idle_exit_s`. Queue depth does not decide this.
- **Identity:** every response carries the service's attested identity (I-8).

### 3.6 Substrates
- A substrate starts pool workers with a CPU, GPU or memory grant: local processes, or Slurm jobs
  (`work_pool.Controller`, with the partition chosen by resource class).
- The controller scales pools from queue depth within the profile's caps, including the QOS caps
  (P-29).
- Kubernetes and Ray launchers are post-2.0. The design admits them as substrates, never as graph
  executors.
- **Storage capability probe.** The lease protocol needs atomic rename, exclusive `link(2)` and
  the server's clock. These are probed as a `SystemRequirement` at plan time, and a store that
  fails the probe is refused (sshfs, SMB and some object-store mounts).
- **Mixed placement** of laptop and cluster pools requires a store both can reach; otherwise the
  laptop plans and submits only.
- **Placement values and the site hook** ([calibration-probe.md](calibration-probe.md) §10, T20R-12).
  senselab runs no scheduler query: it never calls `sinfo`, `squeue` (beyond listing its own jobs),
  `sacctmgr`, `scontrol` or `sbatch --test-only` to choose a value. `Slurm` runs only its declared
  clients (`sbatch`, `squeue`, `scancel`) and raises `UndeclaredClient` for any other command. A class's partition, time, worker
  cap and excluded nodes come from three layers in order: the profile (`substrate.exclude_nodes` is
  the profile's layer of the excluded nodes; senselab adds none), the explicit override
  (`sl.plan(..., placement=mapping_or_yaml)`, `senselab plan|coordinate --placement FILE`), then the
  hook's answer. `Plan.placement_request()` and `senselab plan RUN --json` give each class's needs as
  `placement-request@1.0`, read from existing measures and starting nothing.
  - **One placer, every substrate.** The pool owns one `Placer` (built from the first admitted plan's
    overrides and hook) and reads each class's worker cap from it (`Pool.granted`); `Slurm` reads the
    partition, time and excluded nodes from the same object. A substrate that starts no scheduler jobs
    (`Local`, `InProcess`) records the values with a note that they are recorded, not applied, so no
    explicit value is silently ignored.
  - **The hook** is `substrate.placement_hook` (`module:callable`), replaced by the run's
    `placement_hook` (`sl.plan(..., placement_hook=)`, `--placement-hook`). It is called once per class
    per epoch, before that class's first worker is submitted, with the request narrowed to the class,
    bounded by `substrate.placement_hook_s` on the injected `Clock`. The request is built per epoch from
    the input values the pool bound, never by binding inputs again.
  - **Validation** (`check_answer`): a time below `time_per_worker_s` (below `time_floor_s` when that
    is unmeasured, accepted and noted when both are) and a `max_workers` below 1 or above the
    request's `workers_max` raise `PlacementAnswerRefused`, naming the class, field and both values,
    before any submission. A hook that raises, answers with another type or outlasts its bound is
    `PlacementHookFailed`: the class keeps its explicit and profile values and the event says so.
    A hook path that does not import is `PlacementHookFailed` at start, not a fallback.
  - **Events.** A `placement` event is a run-scoped kind of `run-event@2.2`, appended to the epoch's
    `EventLog` (no node), one per class per epoch: the class's needs, the answer, the hook's path (and
    whether it is importable) and distribution version, the verdict (`no-hook`, `accepted`, `refused`,
    `failed`), the values used with the layer that set each, and the `--exclude` list submitted.
    Partitions, accounts, nodes (as written and as expanded), the answer's `why`, the request's
    unmeasured reasons and the notes render under the reader's audience rule (`rendered`, one helper
    shared with `SiteRefused`) from one set of names, `ClassPlacement.names`: the `Placer` collects every
    layer's partitions and excluded nodes (profile, override, request, hook answer), a replaced one too,
    and the account; the operator's text goes to the log. `senselab status` and `senselab explain` print them from the log; status
    ignores them. The closing actuals record (T20R-7b) is a further `placement`-scoped event appended
    to the same log.
  - **A site's refusal.** An `sbatch` that exits with a reply raises `SiteRefused` (a `SlurmError`): the
    class, the `sbatch` line, the site's message and the layer of each value, rendered from the
    class's `ClassPlacement.names` under the audience rule, naming `--placement` and the hook as the inputs that change it. It is counted against its
    class (`Fleet`), so the class is held and others keep starting; `resume(..., placement=)`
    continues from the store. senselab never rewrites the request.

### 3.7 Result store at scale
- **Store budgets.** The store has its own per-item budgets for files and stats (P-33). The scale
  ladder measures them.
- **Packed tier (deferred, design §6.4).** Small results go to per-shard append-only segments,
  written only by the shard's lease holder, plus an index committed by rename (ADR-003). Expected
  hits are then estimated from the index.
- **Reuse across contexts** follows the run's reuse policy ([ADR-002](adr/ADR-002-identity-v2.md)).

## 4. pydra for the graph

What the extension-point report established:
- a Submitter has one worker (`engine/submitter.py:160`);
- completion is read from the cache;
- expanding a graph into jobs needs a Submitter.

**Route A, built first:**
- senselab's graph format ([ADR-001](adr/ADR-001-graph-format.md)) compiles to a pydra workflow.
  Each node carries its senselab logical key, so pydra never hashes senselab code.
- The coordinator is a pydra Submitter.
- A pool worker plugin (I) publishes ready jobs to the queues and completes them from the store.
  Routing (F2) and resources (F1) map nodes to queues.
- The prerequisites are E1 (per-element readiness), D1 (`ResultStore` interface) and F2.
- After D1/D2, completion reads senselab's store, and pydra's pickle cache is not used.
- Isolated envs need only the worker runtime, not pydra.

**Route B, the end state:** pydra's graph runner (`ready`, `complete`, `plan`) separated from
execution, proposed as RFC 3.10 once E and D land. Moving from A to B changes no senselab user
code.

**Delivery:** used from the branch through `[tool.uv.sources]`, with the commit pinned in
`uv.lock`, and released in 1.0 alphas.

**Decision gate at the start of Phase 3:** if E1, D1, F2 (with F1), K1 and K2 (with G1) are not working on the branch, build
the fallback graph layer behind the same `Executor` protocol (`design.md` §4.9).

| pydra id | Change | Needed for |
|---|---|---|
| E1, E2 | per-element dataflow, keep-going | Route A at scale |
| B1, B2 | benchmarks, cheap submission | 10⁴–10⁶ items |
| D1, C, D2 | store interface, leases + atomic commit, `PortableStore` | shared NFS; envs on different Python versions |
| F1, F2 | `ComputeResources`, routing | mixed pools |
| G1, G2 | env checksum (recorded as context, not keyed), `Venv` + runner | L0 |
| H0, H | no-`chdir` option, provided objects + batching | L1 |
| I | `pydra-workers-pool` | L2 |
| A0, A1, A2 | Slurm fixes, budget, arrays | Slurm |
| J1, J2 | provenance via messengers, `plan()` | P-3, P-10 |
| K1, K2 | declared task identity; node-supplied checksum, `lookup(checksum, context)`, reuse-policy hook | ADR-001 (checksum equals key), ADR-002 (`equivalent`) |

## 5. What stays senselab-only

- env building (uv/pixi locks, CUDA routing, `SystemRequirement` probes);
- the worker runtime codec for senselab types;
- the model-cache provider, `serve_in_venv` and `VllmServer`;
- the cache-key policy (`design.md` §4.8), supplied through pydra's hashing hooks;
- the ProvStore schema and BEP028 export;
- the placement policy and the memory admission tables;
- site profiles.

## 6. The job engine (Phase 3 Task 9)

`run_call` is removed (P2-16, P3-25). Its body is `runtime.execution.job.execute`, which every executor calls;
`InProcess` is the executor that runs a fragment in the calling process, and `InProcess.call` is the one-node plan a
configured task submits. What `run_call`'s docstring carried as reasons, and the reasons for the engine's own choices,
are recorded here (R-200).

- **Model pinning.** A catalogue model at its catalogue revision is the catalogue's pin, read without a lookup, so a
  call on the default model needs no network and the license comes from the reviewed catalogue entry. Any other model
  is `resolve()`d. The planner then rewrites a hub reference to its commit, so the plan names exactly what is loaded.
- **A list given whole is keyed by its members.** A `list[T]` input of a direct call, of one record under `.map`, or
  broadcast into a pipeline as kernel values is bound member by member, and its reference is the list of the members'
  references. That is the reference a pipeline's `gather` or `collect` gives the port, so a call and a pipeline on the
  same members are one key (#936). Two lists keep another key: one broadcast as JSON into a pipeline, which was keyed
  as one JSON value before and still is, and the list output of one node wired whole, which is keyed as that output.
- **An accepted `Absent` is keyed by its class and cause.** `hashing.py` registers a content digest for pydra's
  `Absent`. Without one, pydra hashed a list holding it as Python objects, and the hash changed between two readings of
  one job: the job was refused at random and never reused (#958). The source is provenance and is not keyed
  (`Absent.digest_excluded`), so an `Absent` given to a call is bound without it. The key of a task that accepts one
  `Absent` changed with this.
- **What is not what a port takes is refused before a job runs.** Binding checks the type and `refuse_absent` the
  `Absent`s, for a call, each record and each broadcast input, and the message names the task, record and input. An
  `Absent` in a record is refused, not propagated: a worker given a value of another type failed as if the host were
  at fault, and the pool then held its queue.
- **Values in records.** A path or a JSON value is read again from the run directory. A kernel value is not written
  there, so such a run is not resumed by another process; its `wire_form` with the arrays as lists is JSON and is.
- **One worker per model.** A worker process loads one model; host backends share one `ModelCache` per budget, so two
  tasks on one model and one backend code share the weights. A host cache key names its backend code,
  `<name>:<worker module>@<version>`, so backends of different code never share a loaded state, and its identity is
  the model's; a host backend without a model takes the digest of its task, name, version and env as its identity.
  Pooled workers are keyed by task, name, version and module too (Task 15a fix rounds 2 and 3; before them, a
  same-named backend of another task got the first one's state). The pool is keyed by backend, env, init and budget (host) or network
  (isolated): a worker started under another budget lacks that budget's sizing, and a worker started offline must not
  serve an online run.
- **Server attestation without a start.** A server backend's context carries the attestation its env lock, model and
  settings declare, computed without starting the server. A store hit therefore needs no server; the server starts on
  the first job the store does not serve, and a started server must attest exactly what was declared, or the job
  raises `AttestationMismatch` rather than record a context that is not the one that ran.
- **One activity per execution.** An execution writes one PROV activity associated with its agent (env lock, license
  and `senselab:modelSource` included, R-110), recording the key, the context and the profile's digest. A store hit
  writes no execution; the store records the reuse. Every activity records `senselab:verifyFraction`,
  `senselab:verifySampling` and `senselab:verifyThresholds`, so a reader can tell what verification the run asked for.
- **Lost commit race.** When `put` finds that another writer committed different outputs first, the job is served
  that entry as a reuse and writes no execution: the store keeps one entry per key, and the provenance must name the
  entry that is kept. The license rule applies to that entry as to any hit.
- **Same key in one run.** Jobs of one run sharing a key run once. Each other one is served that job's stored entry
  as an exact reuse (`cache_hit`, recorded as a reuse) or given its failure; only a descendant of a failed job is
  `blocked` (R-232). The store's hit rules still apply: an entry they refuse, such as one whose context records no
  env license under a policy that does not allow unlicensed hits, is not served, and the job runs again as its own
  execution.
- **Outputs on identity clocks.** Outputs are stored on the clocks their recording inputs' identities name and served
  re-bound to the caller's anchors, so the key holds no anchor and one entry serves one content under every anchor.
  Two recording inputs of one content under two anchors are refused (`AmbiguousClock`): there is no single clock to
  re-bind to.
- **Kernel types as wire forms.** An output on a port declared as a kernel type is stored as its wire form and
  returned as the kernel value, so the store is readable without the backend and a wrong type is refused
  (`OutputTypeMismatch`) before anything is stored.
- **Verify sampling.** A cross-context hit in the sampled fraction `run.verify` is not served: it is recomputed and
  compared under the run's thresholds before anything is stored. The comparison is recorded as
  `EquivalenceEvidence`; a disagreement splits the store's class and is logged by path, never by value, because the
  values may be participant data.
- **Licenses.** Only the run's license policy refuses a license; by default it refuses what is non-commercial and models
  whose terms are unknown (#758). `Plan.refusals` says what it refuses. Starting the plan raises before anything is
  written, and a call before any env opens; what was accepted is in the result's context (`accepted_licenses`). A result
  from a refused env is never served, and a result whose context records no env license is recomputed unless the policy allows unlicensed hits; a reuse so allowed records `senselab:unlicensedReuse`, on every hit path
  including the lost race.
- **The key is the request sent (R-187, P3-51, I-3).** A key holds the batch formation of the batch a job is sent
  in (`request_components(backend, formation)`) and the backend's chunk grid. `form_batches` groups one node's jobs:
  a batch-invariant backend takes any jobs up to the batch size as `mixed`, which is placement only; a backend that
  declares `batch_formation` output-affecting is batched per length bucket of `batching@1.0`, keyed
  `bucket:<grid id>:<index>`; any other backend, or a job with no recording input, is sent alone as `single`. The
  formation comes from the job's own inputs, so a key never depends on batch-mates (Task 18).
- **File-backed inputs are checked at run (R-121, executor part).** A file-backed input is checked against its stamp
  (`audio_io.check`) before its job is keyed; a rewritten or vanished file fails that job with `StaleSource`, a typed
  content fault (charged, never re-placed, since re-placing cannot make the file match), and nothing is sent or
  stored. A stamp this process took is checked by `stat` alone, so the check costs
  nothing for an input opened in this process.
- **Failures are run-scoped (P3-26).** A failed item gives `Failed(FaultRecord)` beside its request's completed items
  and is never stored, so a later run retries it. Only a typed content fault is charged against the item's retry
  budget; a resource or infrastructure fault re-places the job uncharged, and a gap fault, one the fallback table
  classified, is never charged (ADR-009), because its class is a guess.
- **Bounded workers (R-167, R-166).** The worker set keeps at most the profile's workers alive at once (the summed
  `max_workers` of its resource classes); beyond that the least recently used idle worker is closed, and a held worker
  never is. A process has one worker set: the first profile sets its bound, a later profile with a smaller bound
  tightens it, and a larger one does not loosen it. Host model caches are per process and per budget, shared by
  every worker set, so two profiles in one process load a model once. A server start holds a lease of its (env,
  backend, model) only, so a slow start (up to the startup timeout) blocks no other server. Servers are not counted in
  the bound and are not evicted; they stop when the set is closed.
- **Model cache (R-160).** A key loaded before, whose size is known, evicts what it needs before its loader runs, so
  the peak is the budget rather than old plus new; a first load still loads and then evicts, since its size is unknown
  until it is loaded. The cache lock is reentrant and `used_bytes` is read under it. The in-process input copy R-160
  also names is not done: in-process backends still receive the caller's values.
- **Plan fragments are documents.** `plan-fragment@3.0` holds identities, never values or pickled objects, so a fragment
  can cross a process or a scheduler. `admit` is part of the `Executor` protocol: it holds a plan and the values of its
  graph-input identities, and returns an admission (a unique id) that each fragment names, so two admissions of
  one plan (one content under two anchors, say) never replace each other's values. An `output:` input is read from the result
  store inside `execute`, through what the fragment records for it (`upstream`), so a runner deals in
  identities only and a node fed by an upstream node is a fragment like any other. A substrate executor reads graph
  inputs from the records instead of an admission's values.
- **An `output:` input names one port.** A downstream input's identity is `port_output_identity(upstream key
  digest, port)`, identity tag `port-output@1`, so two edges from different ports of one upstream job into one
  downstream port key differently. The fragment's `upstream` records, for each such identity, the upstream key
  digest, the stored entry's output identity (which context's outputs to read) and the port; `execute` reads that
  entry from the store and takes the port's value. Which context computed the upstream entry never reaches the
  downstream key, as a context never reaches any key.
- **A gathered input names every element, in order.** A `gather` edge's input identity is `gather:` and
  `identity_digest("port-gather@1", [element port identities in element order])`, so changing any element or the
  order changes the downstream key. The fragment's `gathered` maps it to the ordered element identities, each of
  which `upstream` maps to its stored entry; `execute` reads them into one list in element order.
- **Upstream reads are recorded.** An execution that reads an upstream input records `prov:used` of the stored
  entry's output entity (the one the upstream activity generated) on the downstream port, once per element for a
  gathered input, so the PROV graph links each downstream activity to the upstream execution it read.
- **A bad upstream fails one element.** An upstream entry missing from the store fails that job alone as an
  infrastructure gap (re-placed, not charged); an entry that lacks the port, holds a value not of its declared type,
  or gives inputs that break the task's constraints fails that job alone as a content fault. Its siblings complete.
- **Servers are per worker set.** A second `WorkerSet` (such as a test's own) starts its own server for a key the
  process set already serves, and a `close()` racing a `server()` may hand back a stopped server. Neither arises with
  the one process set `process_workers` returns.
- **Queued against running across writers (Task 14).** A job's non-terminal state is counted, never ordered: in the
  latest attempt it is running while its claims (`claimed`, `started`) outnumber its `yielded` events and at least
  match its `queued` events, else queued. A `failed` its writer then logged `queued` again (a retry within one
  attempt) is not terminal, so the job reads as the retry's state. While the latest attempt has no terminal event, a
  result an earlier attempt gave stands only when its key is the key the latest attempt gives the job: the runner
  logs every job `queued` with its key under the current plan and placement (`plan_keys`; an upstream input is
  identified by its upstream key, so every key is known before any job runs), and the Pool logs its retries with the
  key under the retry's placement. A resume onto the same placement therefore shows completed work as done, and one
  onto another backend is not done until recomputed; `Run.results` never serves an output under another key.
  `Run.status` and `Run.results` read under the run's current epoch: a job with no event of it yet is queued. `logs_claims` is a member of the `Executor` protocol (`InProcess`
  False, `Pool` True); when it is set the runner logs no `started` as it sends a fragment: the worker's `claimed` is
  the start.
- **The attempt precedes the epoch, and the epoch is current once bound (Task 24, T24-2; replaces the Task 14 fix round).**
  `prepare` writes the plan, sources, manifest and license policy and claims the attempt ordinal; the coordinator then
  takes `epoch/<n>` and holds its lease (`Epoch.opening`, `Epoch.held`), reconciles and binds the executor, and
  records the attempt in `epoch/<n>/attempt.json` last (`Epoch.bind`, read by `Epoch.attempt`, which is also how a
  pool worker finds the attempt and ordinal to log `claimed` under). `Epoch.current()` is the highest epoch with an
  `attempt.json`, so an epoch that failed earlier fences no one and changes no status; it is marked `ended`. Every event carries its attempt's `epoch`, and a
  job's latest attempt is ranked by (epoch, ordinal), so a stale coordinator that claimed a higher ordinal cannot
  override the live epoch's results; its failures and blocks never decide a job's state, though a result it gave
  stands as an earlier result. The runner treats `StaleCoordinator` and `QueueHeld` as interruptions: no
  `fail_batch` and no `blocked` or `cancelled` for unsent jobs, which a later epoch runs.
- **The epoch is the one exclusion of a run, for every executor (Task 24, T24-9; R-302).** No pydra lock excludes
  coordinators: `SenselabStore` takes job leases that write no lock file, and each attempt's pydra files are under a
  root of its own, `<run>/private/pydra/<attempt>/`, so two attempts never share a job directory or the lock pydra's
  `save` takes beside it, and a lock a killed coordinator left is never on a later attempt's path. Both executors are
  fenced: the `Pool` as below, and `InProcess`, bound by `bind_epoch` to the run's epoch, checks `Epoch.current()`
  before each fragment and each batch and raises `StaleCoordinator` once a newer epoch is current, so an older attempt
  releases no batch after a newer one binds; models it already loaded stay loaded until its worker set closes. A
  `Run` that `start` made knows its attempt's epoch (`Run.epoch`). Once a newer epoch is current, `Run.status` reads
  only the events of its own epoch and earlier and sets `RunStatus.superseded`; `Run.wait` raises the
  `StaleCoordinator` that stopped the attempt, and `Run.results` raises `StaleCoordinator`, also for an attempt that
  ended cleanly before it was superseded, instead of reading the newer attempt's events as its own.
- **Epochs and the Pool (Task 14, ADR-003).** `runtime/execution/epoch.py`: `Epoch(run_dir).take()` makes
  `epoch/<n>` by `mkdir` from the highest directory (a number taken by another coordinator is skipped), writing the
  coordinator's whole `lease` section to `epoch/<n>/lease.json` at once; `current()` is the highest bound epoch. A coordinator (`start`, or `senselab coordinate
  <run>`) holds `epoch/<n>/coordinator.lease`, kept alive under the profile's `lease` section, and marks
  `epoch/<n>/ended` when it stops. `Run.wait` reports `interrupted` only while no thread of that `Run` is alive, the
  latest epoch ended or its lease (or, never held, its directory) is older than its bound (`Epoch.stopped`), and no
  claim on any of the run's queues is live; a running run is never reported interrupted. `Pool.submit`, every retry
  and every poll of `results` raise `StaleCoordinator` once a newer epoch exists, as `InProcess.submit` does. `start` (and `Plan.run`) hands its
  own epoch and attempt log to the executor through the protocol's `bind_epoch`, so a `Pool` built beforehand
  coordinates as that epoch and is never stale for the first coordinator. `results` polls from `pool.first_poll_s`,
  doubling up to `pool.poll_s`. A coordinator holds its epoch's lease from right after it takes the epoch (before
  `reconcile`, the prov write and, in `start`, the thread launch), and binds the epoch as the first statement of the run
  thread, so a slow start never reads as a stale one. A
  `QueueSet` built without `epoch=` reads `Epoch(root.parent).current`, the run its queues belong to, so a hold an
  older epoch made after passing the fence is never honoured by any claimer. The Pool's expected key is computed
  under the fragment's own placement (`job_key(..., placement)`), the request actually sent. Correctness does not rest on the fence: a stale
  coordinator's put of a fragment already put is a no-op (an item is named by its digest, first writer wins), a put of
  a new fragment is work a worker does once per outcome, and every result is first-writer-wins in the store. The Pool's
  admission id is the run's (`run-<plan hash>`), since workers bind graph inputs from `inputs.json`, so two
  coordinators of one plan put identical items, and a restarted coordinator replays the retry chain from the
  outcomes on disk (`test_content_and_resource_charges_replay_after_restart`).
- **Open: queue names lack `#<model identity>` (P3-32).** `NodePlacement` carries no resident-model identity yet, so
  a `Pool` queue is named by `resource_class` alone; the suffix arrives with resident models and `svc:<id>` queues
  (Task 16). `senselab coordinate` runs the plan's latest placement under the
  packaged profile (or `--profile`), with workers started separately (`ExternalWorkers`) until Tasks 15 and 16 add
  substrates; `Plan.run` on a slurm substrate runs on a `Pool` over `Slurm` (Task 16).
- **A queue item is at most one quantum of jobs (Task 16 split).** The Step 5 probe on ORCD ran a 200-job node with
  `pool.quantum_items` 10 and a cap of 4 workers: `Pool.submit` put the whole fragment as one item, the queue read one
  deep, one worker was started and it ran all 200 jobs serially (about 11 minutes). `Pool.submit` now puts a fragment
  as items of at most `quantum_items` jobs each, in job order (`split`); each item is a `plan-fragment@3.0` with its
  own digest, so a re-put under the same profile (the same coordinator, another one, or a restart) makes no new item.
  A run re-placed under a profile that changes only `quantum_items` splits into other digests; the old items stay
  queued and are served as store hits or as duplicate compute, as after a `batch_size` change. `results` yields each
  job's result as its item's outcome is read, items read in one poll in job order (across polls and retries, in the
  order they land; the runner settles by element), and every fault effect (content charge, resource move, broken env)
  is applied per item and per job as before, with the key computed under the item's own placement. An item ends only
  between jobs. When the node's request size (`node_request_size`) is at most the quantum, items end on request
  boundaries (`quantum - quantum % request` jobs); a larger request, which only a batch-invariant backend can have, is
  cut at the quantum, so the item size caps that backend's effective batch. A backend that is not batch-invariant is
  sent one job per request, so no item holds part of one. `scale` did need a change: it divided the queue's depth in
  items by `quantum_items`, so 20 items wanted 2 workers. It now divides `Queue.work()`, the jobs of the unresolved
  items, summed from `segments/<seq>/jobs-<n>-<count>` marks the put that took each slot writes beside it (first
  writer wins), so neither `scale` nor `submit` reads an item; a slot without a mark (a put interrupted between the
  slot and the mark) is counted from its item, as one job when the item cannot be read, and `reconcile` takes the
  count from the item it slots. A pool worker's quantum and claim are bounded in jobs, so 200 jobs want `min(20, cap)`
  workers and each claims one 10-job item, while a queue of single-job fragments scales and claims as before.
- **The runner follows; the Pool scales (Task 16 scale-root fix rounds).** On ORCD a 200-job node ran on one worker
  because each fragment held one of asyncio's default-executor threads until its last result landed: a 2-CPU
  coordinator has `min(32, cpus + 4)` = 6, so at most 6 one-job items were ever queued and `scale` wanted 1 worker; a
  downstream node, whose elements become ready one upstream item at a time, kept that cap after the first fix. Now a
  fragment is submitted on the run's sender threads and returns at once, and one `Follower` thread per run polls every
  open handle through `Executor.poll` (never waits; the results landed and not yet given, and whether the fragment is
  done) and settles each element as its result lands, so only the queue and the workers bound the fragments in
  flight. `Executor.results` is gone; `follow(executor, handle)` is the blocking loop over `poll`. An executor that
  splits fragments (`splits_fragments`, the Pool) is sent one fragment per ready set, which keeps the follower's
  handles few; `split` dumps a fragment once and slices it, so it is linear in jobs. A cancel ends every followed
  handle within `pool.cancel_check_s` and leaves its items queued. The Pool owns one scaler thread: it ticks every
  `pool.poll_s` while a fragment is followed, a submit or retry wakes it, `close` stops it, and it is the only caller
  of `scale`, so a slow `sbatch` never delays settling or a cancel and concurrent submits cannot over-start. `poll`
  reads the epoch fence at most once per `first_poll_s`. The sender threads are explicit: the profile's summed
  `max_workers` (3 under `laptop`; a Slurm profile's is the sum its user sets), or `PydraRunner(senders=...)`. `InProcess` bounds its own
  concurrency at the `WorkerSet` bound, one semaphore (`InProcess.slots`) over every round its `submit_many` runs, so
  neither the sender count nor overlapping rounds raise it; before, the default executor gave `min(32, cpus + 4)`
  threads (14 on a 10-CPU laptop), whose extras only waited on leases.
- **The runner drives pydra's `GraphRunner` (route-b S1a, pydra `integration/senselab` @`0036ca22`).** The
  asynchronous `Submitter` path, `ExecutorWorker`, the `Follower` class, `serve_shared`, `_upstream` and `_dispatched`
  are gone. `PydraRunner` drives a `GraphRunner(..., lookup_before_dispatch=False)` by the RFC 0002 §3.5 loop on one
  thread: `ready()`, send the round, `complete()` each outcome. Sender threads (`submit_many`) and one poll thread
  (`senselab-poll`, the old follower's waits and cancel check) only post to a queue the driver drains, because the
  `GraphRunner` is not thread-safe. A round goes to the executor in one `submit_many`, so the Pool wakes its scaler
  once for the round and `InProcess` runs its fragments at most `WorkerSet.bound` at once. Outcomes, per job: a
  result is a pydra `Result` holding its `ResultRef`, an element failure `Failed(ElementFailed)`; a license refusal
  `Failed(LicenseRefused)`, logged `failed` and never raised (RFC 0002 §3.5 table); a held env or queue, or a newer
  coordinator, `NotRun(held=True)` with no terminal event, the hold raised after the loop so the run ends
  interrupted; a cancelled submission `RunCancelled`; any other executor error `Failed`, raised after the run. pydra
  now settles a twin (`Settled(how="shared")`) itself; the driver sends a successful twin to the executor again so it
  is served as a reuse (provenance and `cache_hit`), and gives a failed twin its first's failure. A `records` job is
  answered by the driver. `SenselabStore` defines no `read_succeeded`, `find`, `withdraw_success` or `work_dir`, so
  no hit is served past the executor's reuse policy (`tests/lint/graph_runner_seam_test.py`). Workaround retired with
  the merge: the `Finishing` event-loop case of `runner_test.py`, which guarded the asyncio path's
  `run_in_executor` ordering; no event loop runs in the driver. `_EpochLease.try_take` returns `None`: the epoch is
  the run's exclusion and a job lease is held at once. `submit_many(fragments, stop)` takes the runner's stop check, tested
  before each fragment after it takes a slot, so a cancel (or the driver ending, as on Ctrl-C) leaves every fragment
  not yet started as `RunCancelled` in its slot and at most the bound's worth runs on; the Pool ignores `stop`, its
  put returning at once. A sender that raises posts its error as the refusal of every batch of its round not yet
  followed, so no batch stays open and the run raises it. The driver shuts its senders down before closing the poll
  thread, so a handle a late sender follows is still cancelled.
- **Worker report (Task 14, for Task 15a).** A pool worker commits each item with `report(claim, digest, outcomes)`:
  the outcome record carries `jobs`, one `ResultRef` per job. A queue `dead` outcome (a corrupt item) is a content
  fault of each of its jobs. A held queue (`Queue.hold`) gives no claim.
- **`inputs.json` under a lease (R-211).** `record_sources` merges and writes `inputs.json` under a lease on it,
  proven before the write and retried up to `lease.record_attempts` times, so two coordinators starting one plan both keep
  every durable source.
- **Queues (Task 13, ADR-003).** `runtime/execution/queue.py` holds one queue per resource class, with `#<model
  identity>` for a resident model, in a directory named by `identity_digest("label@1", name)`. An item is a plan
  fragment's JCS under `identity_digest("plan-fragment@3", …)`, first writer wins. The index is slots, never appended
  lines: a put takes `segments/<seq>/slot-<n>`, a symlink to the item's digest made by an exclusive `symlink` at the
  next free `n` (`n + 1` on `EEXIST`), and makes `segments/<seq+1>` once `pool.segment_items` slots are taken; a slot
  is made only in a segment with a free number, so nothing lands in a full one. `slotted/<digest>`, made after the
  first slot, keeps a second put from taking another. Claims walk segments, then slots, in order: the first slot not
  marked resolved (`res-<n>`) and not under a live claim is taken under a `Lease` on the item, and its outcome checked
  again under it. Each item has one outcome, `outcome/<digest>`, `done` or `dead`, first writer wins: the record is
  staged and fsynced, the lease proven, and the record linked in the one call after the proof; an `EEXIST` whose
  entry is this claim's own record (a lost reply) is this claim's outcome. A slot is marked resolved only once
  `outcome/<digest>` exists and the slot, read again, names that digest. A full segment whose slots are all resolved
  is retired in place by an exclusive `retired` mark inside it and is never renamed, so a segment number is made
  once. A missing item file is an infrastructure fault: the item stays ready and the
  queue records the fault; an item that is not its digest's fragment is dead with a content fault. `depth()` is an
  upper bound from slot counts; `oldest_age_s()` counts an item behind a stale claim as waiting. A run's queues live
  in `<run dir>/queues/` (`queue.RUN_QUEUES`), where the pool and `senselab execute --pool` also look. A run's `start`
  puts again, in digest order and at O(items) cost, every item in its `queues/` with neither a slot nor an outcome (`QueueSet.reconcile`), which repairs a
  put interrupted between its item and its slot.

## Amendment 2026-11-10 (Phase 3 spec pass, Task 22a)

- **§3.2: the pool worker drives the env's worker (P3-35).** Where §3.2 said a worker "runs inside the env the queue
  needs", the pool worker is a host `senselab_core` process. `senselab execute` parses `--pool`, `--classes` and
  `--profile` and calls `serve_pool` (`senselab_core/cli.py:295-305`, `:255`). The worker sends each claimed
  item's jobs through `execute` and a `WorkerSet` (`runtime/execution/pool_worker.py:1-4`): `serve_pool` builds one only
  for service classes (`:839-844`), and otherwise the worker takes the process's own set for the profile (`:753`). A
  backend that needs an isolated env is therefore reached by the worker protocol, as a call from `InProcess` is.

## Amendment 2026-11-21 (route-B S1b): senselab runs on pydra's `WarmPool` and `PortableStore`

RFC 0005 §10.2, at pydra `integration/senselab` @`3046e31e`. This replaces §3.1's coordinator, §3.2's queues and
workers, §3.4's eviction, §3.6's substrates and §6's job engine where they describe senselab's own pool. Their text
above stays as the record of what was built and measured; the code they name is deleted.

**What maps to what.**

| senselab before | pydra now | Where in senselab |
|---|---|---|
| `Pool` controller and scaler, `pool_worker` claim loop, `queue.py`, `epoch.py` | `WarmPool`: tickets, follow index, coordinator epoch and fence, scaling | `warm.PoolSession` |
| `substrates.Local`, `Slurm`, `Fleet`, `scale` | `LocalSubstrate`, `SlurmSubstrate` | `warm.substrate_of` |
| resource classes | `WorkerClass` (typed GPUs, tagged by device; partition and excluded nodes as substrate arguments; no QOS) | `warm.worker_classes` |
| `faults` section | `FaultBudgets` (`resource_replacements` as `resource_moves`; infrastructure, and failed starts, at least 1) | `warm.budgets` |
| `pool` and `lease` sections | `PoolSettings` (`recheck_fraction` 0) | `warm.settings` |
| `WorkerSet` checkout and eviction | `ResidentSet` (LRU under a byte budget, busy state never evicted) | none |
| `WorkerClient` per backend, env and model | process-owning provider `senselab-worker@3` | `providers.SenselabWorker` |
| host worker over the process `ModelCache` | in-process provider `senselab-host@3` | `providers.SenselabHost` |
| a server backend's server, registered per host | `senselab-worker@3` starts it private to the pool worker and registers it; a live registration is consumed | `providers.server_of` |
| `fit.judge`, `choose`, `larger_class`, `Plan.fit` | `MeasuredFit` over the pool's `DirectoryCalibration`, placed at submit | none |
| bisection engine in `job.py` | pydra's (one item per pool job until RFC 0005 W10's batched calls are adopted) | none |
| fault classifier | the `classify` hook: an item's own record, the worker's verdicts, then the fault table; unclassified is infrastructure | `warm.classify` |
| `Executor`, `InProcess`, `admit`, `release`, `fragment_size`, `bind_epoch`, handles, `submit_many` | `WarmPool.bind`, `submit`, `cancel`, `unbind` | `runner._Driver` |
| `ResultStore` (`store@6`) for executed results | a fresh `PortableStore` with senselab's identity, reuse rule and `on_commit` | `portable.open_store` |
| `InProcess.call` | a one-node plan run on a session | `calls.call` |
| `senselab coordinate` and `execute` | `senselab run`; workers are `python -m senselab_core.vendor.pydra.workers.pool.worker`, started by the substrate | `cli.run_run` |

**A pool job** is one senselab job: `HostCall` or `WorkerCall`, its provided field the model worker (the spec is the job's
own `Loader` as JSON: backend, env, model, device, profile and expected attestation, the backend's params class by
name; fix round 1: the providers hold no loader, so a payload carries its own and no other, rebuilt by `Loader.of`) and its input the `JobDoc` (the job with its upstream inputs read from the store, its
keyed placement, env, attestation, profile, code license, key, lookup context, run config and the inputs it uses). Its
checksum is supplied: the checksum pydra gives the job's compiled node (`JobDoc.node`, Task 4d-2; the carrier and
its supplied checksum go in Task 4d-7). It sends one item; an item's error becomes `ItemFailed`, whose record the
classifier and the driver read back.

**The context.** The lookup context is built where the job is submitted: the context of running the job when the
session's workers run on the coordinator's host (`PoolSession.here`), else the declared one, its numerics the device kind
and precision alone (a coordinator on a CPU node cannot read a GPU it does not have). The reuse rule ranks stored entries
in the lookup context when the coordinator looks the job up (`JobDoc.lookup`), and otherwise against the context of
running the job in the process that looks up, so a GPU job's exact hit is judged on the GPU (Task 4d-6). pydra keys
a job's lease and work directory by the lookup context's fingerprint, so both follow it: a job leased on a local session
and on a remote one takes two leases, and a resumable job resumed on the other kind of session starts a new work
directory. The execute context adds
the recorded-only `senselab` section (plan, node, element, attempt, the inputs used, when the call ran, its output
identity, the evidence it verified) and pydra adds `pool`; neither splits a slot.

**Provenance.** The store's `on_commit` writes the executed activity to the run's `prov/` before the entry is renamed
into place; the reuse rule's `served` writes a `senselab:Reuse` when an entry is served. Both run in the pool worker.

**Lifetime and runs.** `run.start(placed, session)` runs on a caller's session; with none, on the process's default session
for the plan's profile and store (`warm.default_session`, fix round 1 owner ruling): opened lazily under
`<cache root>/2x/pools/<pid>-<token>`, closed at exit by the process that opened it. Every call (`calls.call`, the facade)
takes the same path, so successive calls in one process load a model once; a worker stays for the profile's idle window
(`idle_polls × poll_s`, 300 s on `laptop`). Fix round 2: a process holds at most one default session; a run of
another profile, store or worker classes (a changed hook answer, say) retires it and opens another. Fix round 3: each
run started without a session counts as live on its default session until it ends (`release_default`); a retired
session takes no new run and is closed when its last live run ends, or at exit. The open happens under the lock, so
callers that first use a key at once share the one session it opens. The opener's pid is
recorded: the exit hook closes the session only in that process, and a forked child drops the inherited one without
closing it (`os.register_at_fork`), so a call in the child opens its own and the child's exit stops none of the
parent's workers. The manifest names the store and the pool. A
run's attempts are ordered by their ordinal; the pool's coordinator epoch is the one exclusion (one live coordinator per
pool root; a second waits), and a fenced coordinator's jobs are `NotRun(held=True)`. A held job leaves the run
interrupted (`QueueHeld` raised after the loop). `Run.wait` stops waiting once the run's pool has no live coordinator.

**Store hits are served by the coordinator** (fix round 1; Task 4d-6). Before a round's jobs are submitted, the driver
forms each pool job and looks it up with pydra's `PortableStore.find`, the one lookup procedure: the reuse rule ranks
every root's entries, a skipped or corrupt candidate gives way to the next, a served entry is read through the
`context.json` bytes that were ranked, and the rule's `served` writes the `senselab:Reuse`. A `Hit` is the job's result;
a `Verify` or `Replace` marks the pool job, which is submitted with its mark, as is a `Miss`. So an all-hit resume
starts no worker and loads no model, and a hit in a read-only root is served without one. A job's context is measured where it runs, so the coordinator looks up in it only
where it knows it: when the session's workers run on its host (`PoolSession.here`, true for a `LocalSubstrate`; fix
round 2 reads the session's substrate, not the profile's), it builds the execute context itself. On any
other substrate the declared context (device kind and precision) can differ from the worker's measured numerics, which
`exact` and `equivalent` split on, so there the filter applies only to a `tolerant` policy with `verify` 0; the other
jobs are looked up by the worker after its load (a pydra follow-up: look up before loading, RFC 0005 §4.3). A job pydra
settles as the twin of another of its key is served the entry that job committed, exact, wherever it runs.

**Results are addressed by entry** (Task 4d-6). A `ResultRef`, and the `UpstreamRef` and `PortRef` taken from it, name
the result's entry by pydra's address, `EntryAddress{checksum, fingerprint}`: the entry its job committed
(`Committed.entry`) or was served. An upstream read is one `store.read` of that entry in the store's own root, accepted
when the entry records the output identity the reference names; a round's element jobs read it once (`EntryReads`).
`ResultRef.output_identity` is the one the entry's `senselab` section records, and an executed job's identities are
the worker's own, refused (`IdentitiesMismatch`) when they do not fit its outputs. A served entry's identities are its
recorded ones; the coordinator takes them from the outputs only when the record does not fit them, and logs it. The
reuse rule's `served` reads the outputs and takes their identities before it records the reuse, so an entry it cannot
read is not served and leaves no record. A result whose outputs lost the address to another entry (`Committed.stored`
false) is the gap `OutputsNotStored`. An errored result's failure is read with pydra's `result_error`, so an error
record of any form keeps the item's fault class. A `finished` or `cache_hit` event names the entry (`run-event@4.0`),
and a run's results are read from it. pydra reads an entry by address in the store's own root only: a result served
from a read-only root has no downstream read, so its readers fail with `UpstreamMissing` (`calls.call` with
`MissingOutput`).

**Placement.** A run's explicit placement values and the site's hook are resolved once, when the run starts, for each
class its plan uses (fix round 1). A pydra pool fixes its worker classes when it opens, so the resolved values (partition,
time, worker cap, excluded nodes) are applied by opening the session with them: the process's default session is keyed by
its worker classes, and a caller's session opened with other values for a class the plan uses is refused at `start`. Each
class's placement is then recorded under the pool's epoch, as applied.

**Profile keys.** The keys only the deleted pool read (`substrate.start_backoff_first_s`, `start_backoff_max_s`,
`stop_grace_s`; `pool.first_poll_s`, `presence_refresh_s`, `segment_items`) are dropped in `execution-profile@6.0` (fix
round 1). `substrate.placement_hook_s` stays: it bounds the site hook, which a run now applies.

**Calibration.** The pool's `DirectoryCalibration` (memory samples, unfit records) lives under the profile's first
writable `calibration.measures_roots` entry, in `pydra-directory-calibration@1/` (fix round 1), so every session of the
profile, over any pool root, reads what earlier ones measured: a backend that ran out of memory on a class is placed above
it at once by the next run. pydra reads every file under its directory, so under `calibration.trust: own` the
directory is the user's own, `<root>/pydra-directory-calibration@1/<uid>` (fix round 2), and another user's records
never steer placement; under `group` it is the shared one. Owner filtering inside `DirectoryCalibration` is a pydra
follow-up.

**Storage.** The work directories and the pool root are on storage every node sees (RFC 0003 §5.4); pydra needs nothing
under `cache_root` for a job that has a work directory. **A resume waits out the store's leases:** a job lease a killed
process held is taken over only once it is 300 s stale (the `PortableStore` lease default) plus the attribute delay.
`PortableStore` exposes no lease settings yet, so the profile's `lease` section does not shorten it.

**Not carried over, each a follow-up.** The worker-side cold re-check (pydra's runs in the coordinator, so
`recheck_fraction` stays 0); batched calls (W10); the scale ladder and the batch invariance probe, which measured the
deleted pool's online probe and the job engine's batched requests, with the r253 step; the calibration probe writing
`DirectoryCalibration` records; `explain`'s fit lines, since the class is chosen at submit.

## Amendment 2026-11-22 (route-B S1c): the repin to pydra `b98cb8a0`

senselab is pinned to pydra `integration/senselab` @`b98cb8a0` (#988, the pool fails fast). What changed for senselab:

- **A class whose workers cannot start is held, with the start error.** pydra breaks the class once its starts have
  failed `start_deadline_failures` times (3) and `start_deadline_s` (120 s) has passed since the first, with no worker
  of it live, and reports its jobs `NotRun(held=True)` whose reason names the latest start error. The driver records each
  held job's resource class with that reason and raises `QueueHeld(resource_class, jobs, reason)` after the loop, so an
  invalid partition surfaces in about two minutes as a hold naming the refusal. senselab keeps pydra's defaults for both
  settings. `QueueHeld` no longer names an env and a failure count (the pool reports neither) and `WorkersBroken`,
  which nothing raised, is deleted.
- **The no-progress bound reads only public state** (R-308). `pool.no_progress_s` stays: it catches what no start
  error shows, a pool that starts nothing (an `ExternalSubstrate` with no worker attached) and a job the pool dropped.
  When the bound is reached the driver asks `PoolSession.working(classes)`: true when the substrate's `live()` lists a
  worker of a waiting class, or when a claim lease on one of their queues beat since the last look. The claim leases
  are found by pydra's documented pool layout (`queues/<label>/name`, `queues/<label>/claims/<digest>.lease/`) and a
  lease's newest heartbeat is the newest mtime of the lease directory, its token directories and their entries, as the
  protocol's `DirectoryLease` defines. A claim on the class's queue counts whichever run's ticket it holds, since the
  run's jobs wait behind it. `NoProgress` names the bound and the waiting classes; it carries no start errors, since
  a refused start is now held before the bound (`_cause`, R-307, is not read).
- **The node-local check is pydra's.** `PoolSession` calls the substrate's `check_root` (pydra's `SlurmSubstrate`
  refuses a root, or its `private/logs`, under `/tmp`, `/var/tmp`, `/dev/shm`, `$TMPDIR` or the temp directory, or on
  a memory filesystem, and accepts a temp directory on a network filesystem, R-311) before it writes anything, so a
  refused root is left unmade and the error is pydra's `NodeLocalStorage`. senselab's `node_local` and
  `NodeLocalRoot` are deleted.
- **Profile variables expand at load.** `ExecutionProfile.load` expands `${VAR}` and `${VAR:-fallback}` in every
  string value (`layers.expand_document`; a bare `$VAR` stays text since `execution-profile@7.0`) and refuses a variable that is unset or empty with `layers.UnsetProfileVariable` naming the
  key path and the variable. A list item that holds a variable and expands empty is left out, so `${VAR:-}` is an
  optional measures root; `${cache_root}` is senselab's token and stays for `resolve_roots`. Before, env roots and
  measures roots were expanded where used and a partition not at all, so a site profile's `${GPU_PARTITION}` reached
  `sbatch` verbatim and failed 19 minutes into a pool step. `orcd_driver profile` applies the same expansion, so the
  job's copy of a site profile is literal and an unset variable refuses the job before anything is submitted.

**Fix round 1 (2026-11-22).**
- *A run is a fresh attempt.* Before its first submit the driver calls `WarmPool.release_hold` for each resource class
  of its plan, so a class an earlier run saw break (a scheduler that refused submissions for minutes, a disk that
  filled while an env built) is started again rather than holding every later run of a long-lived default session
  with a stale error. The run that saw the break still raises its `QueueHeld`.
- *An unknown state is not a stall.* A substrate listing that raises at the no-progress check (an `squeue` that times
  out) is logged and counts as working; the next look is one bound later. pydra's own listings absorb the same error.
- *The plan's profile identity is the profile as written.* `ExecutionProfile.identity_digest` takes each value `load`
  expanded in its written form (`written`, recorded at load as `(written, expanded)` per key path), so a plan placed in
  one shell is run or resumed in another whose `SENSELAB_ENV_ROOT` or measures root differs. It is the plan's
  `profile_digest`, the check `run.start`, the runner and `senselab run` make, and the digest an entry and the harness
  record. `canonical_digest`, which covers the expanded values and `written`, stays the in-process value identity
  (the default-session key).
- *Start deadline as profile keys.* `pool.start_deadline_s` (120) and `pool.start_deadline_failures` (3), pydra's
  defaults, are passed to its `PoolSettings` (`execution-profile@6.2`; config-derivations.md, `pool`).
- *A held default session is retired (#914).* A run on the process's default session that ends held (`QueueHeld`) retires
  the session, so the next run opens a new pool; runs still on it end there. A retired session's directory is deleted when
  it closes. Before that, each run writes an end mark (`private/<attempt>.ended`), with its hold and the reason. A run is
  over for another process by that mark, or by a pool whose coordinator is seen to have ended or gone stale; a pool that
  is not visible says nothing, as it may be on another machine's own disk. A default session closed at exit, whose runs
  may not have ended, keeps its directory, as does one with a run whose mark could not be written. The hold is not lifted in place: a held run
  leaves tickets in the pool that nobody follows, a lift lets a worker claim them, their errors set the hold again, and
  the coordinator, which learns of a hold only from the outcomes it follows, then waits for ever. On a session that a
  caller owns a hold stands until `pydracli pool release-hold`, which has the same gap.
- *A hold for the error of another run (#914).* Runs of one model on one session share its hold. `QueueHeld.own` is true
  when every job of the ticket whose call set the hold was of this run (`warm.fault_jobs`, from the pool's fault records);
  else the reason gives the type of the error and that it may come from another run, without its text, which can hold that
  run's data; a reason that cannot be read gives neither. The pool puts jobs of runs that overlap in one ticket and does not say which broke it, so of
  two broken runs both may be told this.
- *A run can read its own attempt alone (#914).* `Run.results(own=True)` and `Run.events(own=True)` leave out other
  attempts of the plan, whose results can be in another store. `start` takes the `run_root` of a run on a default session.
- *Refusals (#914).* A failed event's `refusal` is true when the tool refused the item, or senselab for it because its file
  cannot be read or is no input the tool declares (`run-event@11.1`; wire-protocol.md, "Errors and faults").
- `coordinator_live` opens the pool with the public `PoolRoot.open` and `LeaseSettings.from_json` (R-318 closed).

**Fix round 2 (2026-11-22).**
- `identity_digest` is the `value@2` digest of the dumped profile with each written form in place, not validated
  again, so a pattern-checked or numeric value written as a variable (`placement_hook: ${HOOK}`, a count from
  `${N}`) has one identity on every host; `written` records each expansion as validated, so a number compares equal.
- `written` is the loader's: a profile file or override that holds it is refused (`WrittenFormsGiven`); a loaded
  profile is written back for `load` with `model_dump_json(exclude={"written"})`, and then names its values as
  expanded on that host.
- Releasing holds at run start costs each new run at most one more start deadline per broken class: pydra releases
  only broken classes, and a run that already received its held outcomes still raises `QueueHeld`.
- `orcd_driver profile` writes the job's copy of a site profile already expanded, so an ORCD run's profile identity
  names the job's literal values.

## Amendment 2026-11-22 (route-B S2): the repin to pydra `f191eb6c`

senselab is pinned to pydra `integration/senselab` @`f191eb6c`, which adds RFC 0004's identity group (`pydra-identity@2`
is pydra's default store identity), `Absent` and its checksum suffix (R10a-core, R10a-split, R10a-store), gates (R10b),
find-before-lease and `PortableStore` as pydra's default store (X6, X6b), `PortableStore(lease_settings=)` (P-lease)
and `workflow.loop` (R11). What changed for senselab:

- **Reversed by Task 4d-2: pydra computes every senselab checksum.** A compiled node, the records node and the plan
  workflow supply none; their records hold registered digests only (ADR-001 and ADR-002 amendments 2026-12-02), so
  `pydra-identity@2` is senselab's key format and a change to pydra's record rules is a change of identity, caught
  by the golden records. The run-scoped adapter store keeps its records in memory.
- **The store identity is `senselab-identity@2` and accepts suffixed checksums.** A job with a supplied checksum that
  accepted or dropped an `Absent` has `-absent-<sha256 of its triples>` appended to its checksum, and pydra's store
  now checks every published key against its checksum. senselab's identity keys such an entry by the logical key's
  fields plus `absent`, the triples in pydra's form, and its `check_key` accepts `<logical-key@7 digest><suffix>`,
  pydra's `PydraIdentityV2` rule. This was chosen over a `logical-key@8` with an `absent` field because the logical key
  then stays the senselab identity of a computation everywhere else (plans, provenance, `ResultRef.key_digest`,
  measures) and only the store's key record, which pydra already defines for this case, carries the triples. No
  senselab job produces an `Absent` today: senselab outputs are result references, a failure is `Failed`, and the
  compiled nodes' checksum functions read result references only.
- **An @1 store is upgraded in place, so nothing recomputes (UX-61).** Every @1 entry is an @2 entry, because @1 never
  wrote absence triples. pydra refuses a root whose header names another identity (`StoreLayoutMismatch`), so
  `open_store` handles that refusal itself: when the stored name is `senselab-identity@1`, it opens the root under @1,
  which lets pydra check every other header key.
  - **A writable root** has its header rewritten to @2 (`upgrade_header`). The new header is written to a temporary in
    pydra's header-temporary form, synced, renamed over the old one with its mode kept, and the directory is synced. A
    concurrent opener therefore reads one header whole, and two upgraders write the same bytes. The header is
    rewritten once.
  - **The mode is set through the descriptor.** The temporary is opened with `O_NOFOLLOW` and given the header's
    mode by `fchmod`, so an upgrader's umask never narrows a group-shared header.
  - **An opener that races an upgrade follows the header.** On an identity refusal, the opener re-reads the header and
    reopens under the senselab name it now gives, at most `OPEN_ATTEMPTS` (3) times: @2, then @1, then @2 again if
    the header was upgraded during the @1 open. A header changes name at most once, so the first jobs of an array
    opening one shared store together all open it.
  - **A root the account cannot write** is read under @1, with no write. So is a root whose header rename is
    refused although `access()` reports it writable (a sticky-bit directory, NFS); that case is logged once.
  - **Any other identity name** is still refused.
  - The default result store is `<cache>/2x/results-<n>` for `senselab-identity@<n>` (ADR-006, 2026-12-29).
- **The store's job leases follow the profile** (closes the 300 s resume item of the S1b amendment). A session's
  `PortableStore` gets the `LeaseSettings` its pool gets (`locks.settings`: `stale_after_s`, `renew_fraction`,
  `attribute_delay_s`, and a timeout of the larger of `wait_s` and `stale_after_s + attribute_delay_s`). A holder
  records its `stale_after` and a taker honours the larger of its own and the holder's, at most pydra's
  `max_honoured_stale_after` (1200 s by default), so a resume under a shorter profile still waits out a holder that ran
  under a longer one, up to that cap. Readers that take no lease (`Run.store`, the planner's servable count) keep
  pydra's defaults.
- **A claim that ended since the last look counts as working.** The no-progress check could fall between a worker
  removing its claim lease and the driver receiving the outcome; `PoolSession.working` now counts a claim seen at the
  last look and gone now, once.
- **Per-element release past a gather source holds (E2).** A node feeding both a gather and a mapped node runs as its
  combined copy `g_<node>`, and the mapped node's element `i` is released once element `i` of the source ends
  (`runner_test::test_a_mapped_node_after_a_gather_source_is_released_per_element_and_the_gather_after_all`). A map over
  a node's list output is refused at planning (`UnmappedOutput`).
- **Driver overhead at 10⁴ leaf jobs** (a probe outside the tree, as `benchmarks` may not import pydra: leaf jobs with
  supplied checksums driven by the driver loop on `SenselabStore`, each completed at once; one laptop under load,
  so upper bounds):
  1.79 and 1.75 ms per job at `b98cb8a0`, 1.89 and 1.78 ms at `f191eb6c`. `Job.context` is on the per-job path (the
  driver reads it for each result's slot): 4 to 6 % of the wall at 10⁴, and about 89 % at 200 jobs, where the first
  contexts dominate. Memoising it per task class and environment in the submitting process is a follow-up (R-325).

## Amendment 2026-11-23 (route-B S3): the repin to pydra `79227e32`

senselab is pinned to pydra `integration/senselab` @`79227e32`, which adds warm environments in pool workers (W3,
W5b), batched calls (W10), unhashed `Annotated` metadata (T4), digest-stable by-value pickling (T1, T2), `pydracli
check-reach` (I9), the Windows lease and drain fixes and `pydracli store adopt`/`migrate`/`collect` with `legacy=`
roots (P9, P7). What changed for senselab:

- **No key changed.** senselab supplies every pydra checksum, and the digest contract tests pass unchanged.
- **Every profile passes `LocalSubstrate`'s stop bound.** `LocalSubstrate.attach` now refuses a `stop_wait` below
  `drain_bound` (`poll_s + drain_s + release patience`) and reads the settings from `Attachment.pool_settings`, which
  `WarmPool` sets. senselab passes no `stop_wait`, so the default `drain_bound + shutdown_bound` applies: 51 s for
  `laptop` and 80 s for the cluster test profile (poll_s 30).
- **Batched calls are not declared (R-327).** pydra's batch is one constant per task class, and senselab has no
  measured N to give it.
- **`legacy=` roots do not replace the @1 header upgrade.** They read pydra's flat `<root>/<checksum>` caches, not a
  `PortableStore` written under another identity.

## Amendment 2026-11-28 (route-B S4): the repin to pydra `integration/senselab-r3` @`d8fdeaa5`

The new branch is the restacked RFC series (one linear chain) with pydra `main` merged in. What changed for senselab:

- **Protocol members are declared, not probed.** `SenselabStore` subclasses pydra's `ResultStore` and inherits its
  optional members' defaults, none of which serves anything but `lookup`'s own-slot record (`finds` is False and
  the inherited `read_succeeded` returns None), and its `acquire` takes `resumable`. `SenselabIdentity` declares
  `scheme` None (its checksums are not `pydra-identity` digests) and `supplied_key` None (it holds no supplied
  checksum); its `check_key` refuses a key that is not a mapping, so `pydracli store migrate` into a senselab store
  reports each slot skipped and writes nothing. `_EpochLease` declares `exclusive` True, so a lookup is made again
  under it. `PoolSession` calls the substrate's declared `check_root` instead of probing for it.
- **No key changed.** senselab supplies every pydra checksum. So pydra's `class@1` values, the `batched` code digest
  and `fill` absence suffixes do not reach a senselab key, and the digest contract tests pass unchanged. senselab
  produces no `Absent`, so pydra's default `propagate` mode and `AbsentNotAccepted` do not apply.
- **`max_concurrent` is unused.** senselab bounds pool work by its profile's worker classes, not the submitter cap.
- **Batched calls, `gpu_mem` and `workers_per_device` are not wired** (R-327, R-328). `MeasuredFit` probes a batch
  for a task with a residency key whose calibration holds a memory fit with `m1`, against the class's grant: a GPU
  class's device share (`gpu_mem`), a CPU class's host `mem`; otherwise its batch is the declared one or 1. senselab's
  GPU classes set no `gpu_mem`, so they would batch nothing, but its CPU classes set `mem`, so declaring `batched` on
  `WorkerCall` would batch CPU backends, batch-variant ones included. Task 0b's batch-invariance gate covers CPU
  backends as well.

- **Batched encoding, measured (Phase 4 Task 0 Step 4).** The plan names the speechbrain embeddings worker; the
  review of #662 replaced it with `transformers` `speech_to_text` (`openai/whisper-large-v3-turbo` at its catalogue
  commit), the one packaged backend whose `handle` encodes a request together. `benchmarks/scale/batch_sizes.py` at
  `1825d0bc`, ORCD job 30846257 (one H100, 79 GiB), 256 one-to-four-second tones, sizes 1 to 64, three seeded shuffled
  rounds; pass, batch-variant (agreement reported, not judged):

  | size | s per audio s | agree with size 1 (of 256) | note |
  |---|---|---|---|
  | 1 | 0.355 | 256 | |
  | 2 | 0.300 | 255 | |
  | 4 | 0.262 | 254 | `probe_batch` chose 4 (bound 20) |
  | 8 | 0.391 | 253 | |
  | 16 | 0.531 | 253 | |
  | 32 | out of memory | | every item skipped |
  | 64 | out of memory | | every item skipped |

  Peak device memory above the model is about 2.8 GiB per item whatever its duration. That run's memory fit was a
  least-squares fit, not pydra's estimator (the script now uses pydra's): resident 1.6e9 B, `m0` 1.97e9 B, `m1`
  0.89e9 B per second of the longest record times the size. At size 32 the device ran out for every longest duration
  (1, 2, 3, 4 s), where `MeasuredFit.memory_bound` of that fit gives 81, 40, 27 and 20: it would have prevented the
  3 s and 4 s requests but allowed the 1 s and 2 s ones (R-329). The document keeps only each size's largest peak, so
  pydra's fit cannot be recomputed from it; the script now writes every request's peak. Throughput is best at
  size 4, 26 % below size 1 per audio second; past 8 a request is slower than at size 1.

## Amendment 2026-12-02 (Phase 4 Task 4d-3): the worker provider is pydra's `ProcessProvider`

- **The provider contract.** `senselab-worker@3` (`providers.SenselabWorker`) subclasses pydra's `ProcessProvider`.
  An isolated backend loads as a `ProcessHandle` over the worker's `ProcessGroup`, its `client` the `Model` over the
  `WorkerClient`. pydra's pool worker stops that group on a lost claim, an expired call and the end of a drain
  (`Worker._stop_call`), and evicts it. `close` is pydra's: it stops the group, then waits until no stopped pid holds
  device memory; the client's files are removed after. `measure` is pydra's: device bytes by pid (`gpu_memory_by_pid`),
  which closes the follow-up "a provider `measure` by process". A server backend still loads as its `Model`: vLLM's
  process half is not pydra's yet (R-330).
- **`load` is senselab's.** The pinned `ProcessProvider.load` starts the group with no `Popen` keywords, so neither
  the worker's piped stdio nor its working directory can be given (R-331). `providers.worker_group` starts the group
  from the backend's `Launch` with both; `open_worker` builds the client over it for every other caller (the fake
  worker, the contract harness, the worker factory).
- **One timer bounds a call:** the pool's `call_timeout` (`timeouts.request_s`). The client the provider builds has no
  request timeout.
- **Out of memory.** A worker lost while `ProcessHandle.take_oom` (the process's cgroup baseline) counts a kill is
  `WorkerOOMKilled`, a resource fault (`Model.run`). The baseline is taken after the load, so a kill during the load is
  an infrastructure fault, as pydra charges it.
- **The client over a group.** `WorkerClient(group, ...)` takes a started group (`WorkerGroup`: `proc`, `members`,
  `stop`). A stop writes the stop line when graceful, closes the worker's stdin and calls `group.stop(stop, kill)`;
  it no longer waits for the worker's own exit first, since a descendant holding its stdout would make every close
  wait out the window. A watcher thread looks for the worker's pid in `group.members()` every `worker.exit_poll_s`
  and ends an awaited reply once it has gone (R-332). The process half of the client (the group signals, the leader
  waits, the reap cap, the left-to-supervisor state, the held signals and the OOM baseline) is deleted, with
  `worker.{leader_probe_s, group_poll_max_s, sigkill_reap_cap_s}` and the `term` and `exit_code_wait` graces.
- **What #666 guaranteed, under pydra's group.** A SIGKILLed leader is reaped with a bounded wait (`kill_timeout`, then
  one second for the reap); a leader that outlives it is logged and never signalled or waited on again
  (`ProcessGroup._stopped`). pydra's waits are on its own monotonic clock, not an injected one. The lint
  `tests/lint/process_signal_lint_test.py` allows no process signal or process wait in `senselab_core` outside vLLM's
  process half.
- **Tests.** The worker client's tests start a pydra group; they run in `core` (Task 4d-11).
- **Fix round 1.** The exit watcher looks only at the worker's pid and its start time (`hardware.read_start_time`);
  a failed or slow read is looked at again, never taken for an exit, and it never touches the group. A provider
  close closes the client first: the stop line, the watcher stopped, then the group stopped within the profile's
  `worker.{stop_s, kill_s}`; then the group's device memory is waited for `worker.settle_s`. Those windows govern
  senselab's own stops (a close, a host fault) and the provider close; the pool's `_stop_call` on a lost claim, an
  expired call or a drain stops the group with pydra's own 10 s / 10 s and sends no stop line (R-338). A close takes at most `stop + kill + join` plus pydra's
  one-second leader reap (`ShutdownGraces.bound`). A worker lost during its load while the process's OOM baseline
  counts a kill is `WorkerOOMKilled` again. A worker group is refused under an entered, adopting `Supervisor`
  (`SupervisedGroup`), which would take it for an orphan. An interruption inside pydra's own stop leaves the leader
  unreaped (R-336, upstream); a lost claim is acted on up to one renewal interval late (R-337, upstream).
- **Fix round 2.** On a lost claim, an expired call or a drain the client's own stop (its run discards the lost worker)
  and pydra's `_stop_call` stop one group from two threads, and pydra's `ProcessGroup` is not thread-safe (R-334).
  `providers.worker_group` therefore starts a `SerialGroup`, a `ProcessGroup` whose `stop` and `members` hold one
  lock: a second stop waits for the first and returns, as a stop of a stopped group does. It goes when pydra's stop is
  thread-safe. A provider close takes at most `stop + kill + join + 1 + settle` seconds (48 s at the defaults).

## Amendment 2026-12-26: polls follow progress (#844)

- pydra's coordinator and workers poll from `pool.first_poll_s` after progress, doubling up to `pool.poll_s`, and wait at
  least `pool.poll_cost_factor` times their last listing. A call's outcome is reported within about the time the call
  took. An idle worker still looks for work every `poll_s`, so the first call after a pause longer than that may wait up
  to `poll_s` for its claim.

## Amendment 2026-12-27: a job with too little time left (#1012)

- **The fault.** A pool worker takes work only while its Slurm job has at least the larger of `pool.quantum_s` and
  `timeouts.request_s` left (pydra's `claims_fit`); with less it stops at once. The pool then saw work without a
  worker and started the next. A 15 minute job with `request_s` 900 started more than 160 workers in about 5 minutes,
  did no work and gave no reason.
- **On this host.** Workers of the `local` substrate end with the job of the run that starts them, so senselab asks the
  same question before a start (`warm.HostWorkers`). No worker is started with too little time left. Jobs stay queued,
  a worker still at work finishes its call, and one poll (`pool.poll_s`) after the last one is gone the run ends with
  `AllocationTooShort`: the time left, the time needed, the setting that asks for it, and that the run can be resumed.
  It names the workers on this host that died in the middle of a call, which would otherwise pass unseen.
  The last worker can store an outcome that the run has not read yet. The run looks for one in the last calls of the
  workers that ended, and waits for it, at most until it was quiet for `lease.stale_after_s`; then the reason counts
  what did not arrive. Without this a trial on Slurm reported 11 items as done with 12 stored.
  A plan made in such a job logs the same text. A worker that starts with just enough time can still find too little
  once it is up; it stops, and no other follows.
- **The end of the job** is read once in a process, from `SLURM_JOB_END_TIME` or else by `squeue`. Before a refusal it
  is asked of `squeue` again, as `scontrol` can extend a job and the variable does not follow. Each worker started is
  told the end that was read last.
- **Not counted: a server's start.** The time a worker's model server needs to start is not part of the time needed, so
  a worker may be cut off while its large model loads. Leave room for it in the job.
- **`check_robustness`** sets `request_s` from its `time_limit_s` and stores in a new place, so there is nothing to
  resume. Recordings it could not try are `blocked`, with a longer job or a lower `time_limit_s` as the way on. So
  `scripts/record_robustness.py` keeps no record of such a tool and tries it again.
- **Slurm workers.** Each has a job of its own of the class's `time_s`, which pydra asks for in whole minutes, rounded
  up. A class that the plan places work on and whose minutes are not above the time needed could never take work, so
  the run is refused before anything is submitted (`ClassTimeTooShort`). Classes the plan does not use, and profiles
  without Slurm, are not checked.
- **Why not in the substrate's `can_start`.** Placement asks it too, and a class that cannot start makes a job
  `Unplaceable`, a failure of the job. Here the jobs have not failed.

## Amendment 2026-12-27: answers of the default event finder that cannot be read (#1020)

- The default backend of `video.localize_events` gives such a window an empty result. It is the fixed comparison for
  other work, so its events, version and stored results stay as they are. The report reads the count
  `unparsed` from the event of each result, which has the counts of its stored note, also when it was made before.
- `senselab.pipelines.localize_events.unread_windows(results)` finds the task's jobs in a run, plain or in any
  pipeline, and gives the record, the window's times (from the `extents` of the `signal.crop` step it is mapped over)
  and how many answers could not be read. A stored result is read only for a window that is reported.
- `senselab.run`, `senselab.resume` and `.map` warn once at the end with the number and that call. A report that nobody
  is told about helps nobody. A run started with `Plan.run` and a single call of the task do not warn.
- No other task keeps an `unparsed` count, so the report is for this one.

## Amendment 2026-12-27: a chosen store reaches everything (#943, #836)

- **The fault.** Only `senselab.run`, `senselab.resume` and `.map` passed the session's store on. A single call and
  `Plan.run` wrote their results to the cache, `Plan.explain` counted against the cache's store, and every run without
  a pool kept its directory, with a copy of each input given as a value, and its pool under the cache.
- **One choice.** `events.chosen_roots` gives the roots of the store and of the run directory: a session's, or the ones
  given, where a store given alone holds the run directory too. `Plan.roots` puts the plan's own between the arguments
  and the cache. `start`, `explain`, `placement_request`, `resume`, the storage check and a single call all use them, and
  the default session keeps its pool under the run root.
- **The command line** runs a stored run in the directory and on the store it has.
- **`resume`** has no second place to look: it names the directory it searched. A run made with a store before this has
  its directory in the cache; `resume` finds it with no store chosen, and goes on in the store its manifest names.
- **The layout.** A store is laid out only in an empty directory. So the check at planning lays it out before it probes,
  as a session does before it makes the pool's directory. Else a second process sees the first one's probe directory and
  is refused, and a process killed at the probe leaves the root refused for good; the cache's store had this fault too.
  Several openers of one empty root are safe: pydra links a complete header, and who loses the link reads the winner's.
- **Another store than the plan's.** A plan keeps its store, also inside `senselab.use` of another. The input is
  private, so `start` warns: `senselab.use` sets `events.CHOSEN_STORE`, a context variable, as core cannot see the
  facade's session.
- **A folder that is deleted** takes the pool with it. The next run in the process opens a new default session, as the
  directory of the held one is gone. Idle workers end by themselves, but the pool logs errors, so
  `check_robustness` closes the default session in its temporary directory before it deletes that.
- **What stays in the cache** has no content of an input: resolved model commits, model identities, measures, the
  records of clip digests, environments. Two stores then share them.
- **Workers' temporary files** stay in `TMPDIR`, for speed on a network disk. A killed worker leaves the arrays of its
  call there; the page on concepts says so.
