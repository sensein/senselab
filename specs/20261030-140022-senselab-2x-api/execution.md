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
- **One worker per model.** A worker process loads one model; a host backend's state is one entry of the pool worker's
  pydra `ResidentSet`, keyed by the host job's provided spec, which is the state's identity alone (`HostState`: the
  backend module, the host state key and the model), so jobs of two tasks or two profiles on one backend code, model and
  device share the weights. A host state key names its backend code,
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
- **Licenses.** Only the run's license policy refuses a license. A refused env or model license raises before any env
  opens. A result from a refused env is never served, and a result whose context records no env license is recomputed
  unless the policy allows unlicensed hits; a reuse so allowed records `senselab:unlicensedReuse`, on every hit path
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
  tightens it, and a larger one does not loosen it. Host state is held by the process's pydra `ResidentSet`, shared by
  every worker set and keyed by the state's identity (`HostState`), so two profiles in one process load a model once. A server start holds a lease of its (env,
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
- **An upstream input is named by its content (ADR-002 amendment 2026-12-01).** A downstream input's identity is
  the content identity its source's result records for the port (`ResultRef.port_identities`) under the run's
  identity policy. The fragment's `upstream` records, for each such identity, the upstream key digest, the stored
  entry's output identity (which context's outputs to read), the port and the identity; `execute` reads that entry
  from the store and takes the port's value. Which context computed the upstream entry never reaches the
  downstream key, as a context never reaches any key.
- **A gathered input names every element, in order.** A `gather` edge's input identity is `gather:` and
  `identity_digest("port-gather@1", [element port identities in element order])`, so changing any element or the
  order changes the downstream key. The fragment's `gathered` maps it to the ordered element identities, each of
  which `upstream` maps to its stored entry; `execute` reads them into one list in element order.
  *Amended 2026-12-19.* A gather into an `over` node (design section 4.5) is the same rule over one flat sequence:
  every element of the group's records, by record and then by element, under the one `port-gather@1` digest. Moving
  a record within its group or an element within its record moves the group's key; a change to another group does
  not. The compiler reads the source through its grouped copy, combined over its element field and the records, the
  records grouped by the group's positions, so no per-record gather copy runs for it.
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
| host worker, its state in the pool worker's `ResidentSet` | in-process provider `senselab-host@3` | `providers.SenselabHost` |
| a server backend's server, registered per host | `senselab-worker@3` starts it private to the pool worker and registers it; a live registration is consumed | `providers.server_of` |
| `fit.judge`, `choose`, `larger_class`, `Plan.fit` | `MeasuredFit` over the pool's `DirectoryCalibration`, placed at submit | none |
| bisection engine in `job.py` | pydra's (one item per pool job until RFC 0005 W10's batched calls are adopted) | none |
| fault classifier | the `classify` hook: an item's own record, the worker's verdicts, then the fault table; unclassified is infrastructure | `warm.classify` |
| `Executor`, `InProcess`, `admit`, `release`, `fragment_size`, `bind_epoch`, handles, `submit_many` | `WarmPool.bind`, `submit`, `cancel`, `unbind` | `runner._Driver` |
| `ResultStore` (`store@6`) for executed results | a fresh `PortableStore` with senselab's identity, reuse rule and `on_commit` | `portable.open_store` |
| `InProcess.call` | a one-node plan run on a session | `calls.call` |
| `senselab coordinate` and `execute` | `senselab run`; workers are `python -m pydra.workers.pool.worker`, started by the substrate | `cli.run_run` |

**A pool job** is one senselab job: `HostCall` or `WorkerCall`, its provided field the model worker (the spec is the job's
own `Loader` as JSON: backend, env, model, device, profile and expected attestation, the backend's params class by
name; fix round 1: the providers hold no loader, so a payload carries its own and no other, rebuilt by `Loader.of`) and its input the `JobDoc` (the job with its upstream inputs read from the store, its
keyed placement, env, attestation, profile, code license, key, lookup context, run config and the inputs it uses). Its
checksum is supplied: the key's digest. It sends one item; an item's error becomes `ItemFailed`, whose record the
classifier and the driver read back.

**The context.** The lookup context is built where the job is submitted, its numerics the device kind and precision alone
(a coordinator on a CPU node cannot read a GPU it does not have); the reuse rule ranks stored entries against the context
of running the job in the process that looks up, so a GPU job's exact hit is judged on the GPU. The execute context adds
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

**A caller's session owns its roots (Task 4d-12).** A session given to `plan`, `start`, `resume`, `calls.call` or
the facade supplies its store and its `run_root` everywhere: `plan` checks their storage instead of the cache's and
its default resolver keeps the run manifest and `local:` model identities under the run root; the plan holds the
store and run root, which `explain` and the placement request read; the session probes the runs under its run root
when it opens, so every run on it is storage-checked; the run directory is `run_dir_of(plan_hash, run_root)`; and the
store's `on_commit` and reuse hook write provenance there (fix round 1). Nothing is written under `$SENSELAB_CACHE`, and two sessions over
different roots running one plan are two runs. The default session's `run_root` is the cache root. Lookup of a run by
plan hash (the CLI) reads the cache root; a caller's run is named by its directory. Calibration samples go to the
profile's `measures_roots`, which the packaged profiles put under the cache root for every session
(`session_roots_test`).

**Store hits are served by the coordinator** (fix round 1). Before a round's jobs are submitted, the driver asks the
store which it would serve (`portable.serving`, the rank and verdict the worker's reuse rule applies) and serves those
itself, writing their `senselab:Reuse`; only misses and sampled hits (VERIFY) reach the pool, so an all-hit resume
starts no worker and loads no model. A job's context is measured where it runs, so the coordinator looks up in it only
where it knows it: when the session's workers run on its host (`PoolSession.here`, true for a `LocalSubstrate`; fix
round 2 reads the session's substrate, not the profile's), it builds the execute context itself. On any
other substrate the declared context (device kind and precision) can differ from the worker's measured numerics, which
`exact` and `equivalent` split on, so there the filter applies only to a `tolerant` policy with `verify` 0; the other
jobs are looked up by the worker after its load (a pydra follow-up: look up before loading, RFC 0005 §4.3). A job pydra
settles as the twin of another of its key is served the entry that job committed, exact, wherever it runs.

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
`DirectoryCalibration` records; a provider `measure` by process (pydra attributes memory to the
worker's own processes); `explain`'s fit lines, since the class is chosen at submit.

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

- **senselab keys nothing on pydra's own checksums.** Every pydra task senselab defines supplies its checksum (the
  logical key's digest, or a records or plan name), so `pydra-identity@2` changes no senselab key. The run-scoped
  adapter store keeps its records in memory.
- **The store identity accepts suffixed checksums** (now `senselab-identity@3`, `logical-key@8`; ADR-002 amendment
  2026-12-01). A job with a supplied checksum that
  accepted or dropped an `Absent` has `-absent-<sha256 of its triples>` appended to its checksum, and pydra's store
  now checks every published key against its checksum. senselab's identity keys such an entry by the logical key's
  fields plus `absent`, the triples in pydra's form, and its `check_key` accepts `<logical-key digest><suffix>`,
  pydra's `PydraIdentityV2` rule. This was chosen over an `absent` field in the logical key because the logical key
  then stays the senselab identity of a computation everywhere else (plans, provenance, `ResultRef.key_digest`,
  measures) and only the store's key record, which pydra already defines for this case, carries the triples. No
  senselab job produces an `Absent` today: senselab outputs are result references, a failure is `Failed`, and the
  compiled nodes' checksum functions read result references only.
- **A store of any other identity is refused** (`StoreIdentityMismatch`, naming both identities and the fix).
  - The default result store keeps its root, `<cache>/2x/results`.
- **The store's job leases follow the profile** (closes the 300 s resume item of the S1b amendment). A session's
  `PortableStore` gets the `LeaseSettings` its pool gets (`warm.lease_settings`: `stale_after_s`, `renew_fraction`,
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
  a node's list output is refused at planning (`NotRunYet`, graph@2.0).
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

## Amendment 2026-12-03: one resident set for host backends (Phase 4 Task 4d-4)

- A host backend's state is held only by the pool worker's pydra `ResidentSet`. `SenselabHost.load` returns a
  `HostWorker` holding the state its module's `load` returned; `close` releases the state and, with CUDA in use,
  empties torch's allocator cache. Amended 2026-12-07 (fix round 1): `measure` charges what the load added: host bytes are
  the process's resident-bytes growth across `backend.load` on every device, and on a `cuda` device the device bytes
  are torch's reserved-bytes growth. The module's `state_bytes` floors the device charge on `cuda` and the host charge
  otherwise, and a state holding a model whose module defines no `state_bytes` fails its load (a backend allocating
  outside torch's allocator shows no reserved growth, and a cpu reload may reuse freed heap without growing RSS). The
  figure was `state_bytes` alone, 7.8 % under the device growth of one whisper on H100 (ORCD 32088512), and charging
  `state_bytes` as host bytes on `cuda` counted device weights against the host budget (fix round 2). A host job's provided spec is the
  state's identity (`HostState`), not the job's loader, so a residency is shared across tasks and profiles. `footprint(spec)` declares nothing, so admission is by the measured figure after the
  load (pydra G-12). A `state_bytes` that is not a non-negative int fails the load as `MeasureFailed`.
- The per-process `ModelCache` of host backends, `process_cache`, `release_process_caches` and
  `hardware.measured_budget` are removed. Amended 2026-12-07: a worker process's `ModelCache`, `Loan`,
  `ModelExceedsBudget` and `UNBOUNDED_BYTES` are removed too, since a worker loads its one state once; `checked_load`
  validates the model key and loads, and `ModelKey` lives in `senselab_worker.model_key`.
- The budget is the pool class grant less the worker's measured baselines (pydra G-11): `mem` on the host, the card's
  memory over `workers_per_device` on a `cuda` class, which pydra's `check_hardware` fills from the card the worker
  sees. `worker_classes` grants a local class without `mem_bytes` the host's memory. `model_cache_budget_bytes` is
  dropped (`execution-profile@8.0`, ADR-006 amendment 2026-12-03). Amended 2026-12-07: a class's `memory_cap_bytes` is
  each worker's device grant, so `worker_classes` gives pydra `gpu_mem` = cap × `workers_per_device` (and the class's
  `workers_per_device`); without a cap the worker reads its card's. Amended 2026-12-07 (Task 4d-1f, pydra r11): a Slurm
  class without `mem_bytes` reaches pydra as `mem=None`, which the worker's `check_hardware` fills with its cgroup
  memory limit over the workers sharing its job (G-14). Amended 2026-12-08 (Task 4d-1g, pydra r13; ADR-009 r13
  amendment): every class sets `mem_required`, so a worker of a Slurm class without `mem_bytes` whose allocation sets
  no memory exits at worker start with pydra's `WrongHardware` (exit 4), claims nothing, and its class breaks after
  `start_failures` such starts. `ClassMemoryUnstated` no longer exists. The
  coordinator's memory is never used for a remote node's. A declared `gpu_mem` larger than the card is clamped to the
  card for the resident budget only, with a warning (G-15). The device budget covers resident state only: a request's activations and the workspace torch keeps
  cached after it sit outside it, which holds while `workers_per_device` is 1, since one worker owns the card's
  remainder; above 1, sizing must reserve that headroom per worker (plan follow-up S-1).
- Server consumers count requests per attested server instance in a `Tally`; each consumer loads its own client state.
- Closed by pydra G-13 (Task 4d-1f): `worker_classes` gives every cuda class but a service class
  `expandable_segments:True` through `WorkerClass.env`, appended to the first of `PYTORCH_ALLOC_CONF` and
  `PYTORCH_CUDA_ALLOC_CONF` the user set (the order torch reads them), or in both when neither is set; a user value
  that already sets `expandable_segments` is inherited unchanged (`cuda_env`).
  The gap it closes, as found: with the default CUDA caching allocator, a host model loaded while another is resident shares allocator segments with it, so evicting the older one leaves 20 to 58 MiB per eviction reserved that the resident budget never charges (Task 4d-4 ORCD diagnostic, H100; torch's allocated bytes return to one model and every close returns to the baseline). `expandable_segments:True` frees those pages. Fix round 2 (ORCD 32097874, diagnostic 32100123, H100, whisper-large-v3-turbo and distil-large-v3): with requests between loads the effect compounds, since a new load placed its tensors in blocks the previous state's requests left cached; reserved bytes after each eviction grew about 90 MB per eviction while allocated stayed one model. `HostWorker` therefore empties torch's cache before `backend.load` as well as on close, which kept reserved flat over six rounds (4.71 GB) and makes the reserved growth across the load the state's own; `expandable_segments:True` alone also kept it flat (4.52 GB). The resident probe (`testing.pools.resident_cycles`) checks model 0's liveness, allocated bytes within half the smaller model of model 1 alone's (packing moves them by far less than a kept state), and that allocated and reserved bytes do not grow with the rounds.


## Amendment 2026-12-08: one job, carried by reference (Phase 4 Task 4d-7)

Supersedes the "A pool job" paragraph of the S1b amendment and the coordinator's upstream reads of Task 4d-6.

- **A pool job is the graph runner's job of its compiled node.** `PoolSession.job` takes the handed-out job under the
  pool's submitter (`Job.on`): its record, checksum and absence triples are carried, and its unkeyed `carried` field
  becomes the job's `JobCarry`. Its `worker` field is then set to the loader's spec (`Loader.spec`), the provider's
  resident key. `worker` is keyed by its `WorkerSpec`'s backend, version and model, which the spec also holds, and
  pydra's resident key is the same digest as the record's, so a `WorkerSpec` cannot be both: the job keeps the record
  it carries. No `checksum=` remains under `senselab_core`. `HostCall`, `WorkerCall` and `JobDoc` are retired.
- **`JobCarry` holds no input value.** It holds the senselab job with its upstream inputs as references
  (`UpstreamRef`), the keyed placement, the env handle, the attestation, the profile, the run config, the code
  license, the lookup context and whether it is used, the decoder, what the job uses, the attempt, the store and work
  roots, and a locator per graph-input port. A graph input is written once per identity under the attempt root:
  `<attempt>/inputs/<identity>/value.json` (its `:` as `-`) (its directory `0700`), a `Frozen` value as
  its class and fields and anything else as JSON, each array an `.npy` file beside it (`senselab_worker.codec.to_wire`).
- **The worker reads.** `run_node` calls `warm.call_node`, which reads each input (`job.read_inputs`):
  - a graph input from its file;
  - an upstream port by one store read that opens that port's members alone (`portable.stored_port`), and an element
    by the same read and `read_element` of its item;
  - each value read from the store must have its reference's identity under the run's policy. A value of another
    identity (its entry replaced since) is the infrastructure gap `IdentitiesMismatch`; an entry missing or unreadable
    is `UpstreamMissing`. Both are re-placed, never charged to the job.
- **The entry.** A node's entry holds `port_<p>` (the port's stored form), `scalar_<p>` (the `bool` value, or pydra's
  `Absent`) and `elements_<p>` (each element's `{identity, hasher}`). The `senselab` section records the output
  identity, each port's `{identity, hasher}` (`ports`) and the recording lengths (`lengths_ns`,
  `element_lengths_ns`); `scalars` and `elements` leave it, so each has one home.
- **The coordinator reads no port and decodes no value.** The pool reports by reference (`by_reference=True`,
  `providers=` given to `WarmPool`). `ref_of` reads a `Committed` with `read_committed(job, committed,
  outputs=<scalar_ and elements_>)`; the driver's lookup is `find(job, outputs=...)` of the same outputs. A twin is
  served from the first job's `ResultRef`, its entry read for its context alone, for the reuse record. A pool
  `Committed` is never given to `GraphRunner.complete`, which would read every port. A content fault's errored result
  is still read by the pool, and it holds no port member.
- **Reuse.** An entry recorded under another slice of the run's identity policy is `REPLACE` at the job's own address
  (rank 0, this store's root) and `SKIP` anywhere else: pydra ends a lookup at a `REPLACE`. `served` reads no output:
  an entry whose context records no port identities is not served, and a port that cannot be read surfaces as the
  reading job's gap. This reverses Task 4d-6's I-5 on the driver path.
- **Not done here.**
  - The JSON job codec (`senselab-job@1`): `WarmPool` refuses any codec but `PrivatePickle` over a store it cannot
    describe (pydra `workers/pool/pool.py:489-494`), and a description's value types are a closed table
    (`workers/pool/store_description.py:79-89`). senselab's store has its own identity, reuse hook, commit hook and
    work-directory function. Jobs stay on the checked private-pickle path; their payload holds references only, so its
    size does not grow with the input.
  - R-342 (the worker opens its own env): a pool worker process opens envs through its own packaged registry, which
    refuses a backend the coordinator's registry opens (`EnvLockError`). The coordinator's env handle is carried.

## Amendment 2026-12-08: job states and status from pydra's records (Phase 4 Task 4d-9)

- The runner logs a job `queued` when it is known before the run and again, with its key, when it is sent; it logs no
  `started`. A sent job reads `queued` until it ends (no `running` state until pydra reports claims, F-15).
- Terminal events come from records: a result or failure, a cancellation (`Failed(RunCancelled)` to pydra), or pydra's
  `Round.unrunnable` (`blocked`, or `cancelled` once the run is cancelled, naming its upstream). A job in flight when
  the run aborts and a held job get none, so the run reads not done. ADR-008 amendment 2026-12-08 lists the evidence.
- `Run.status` adds the pool's holds (`pool_status` of the manifest's pool root) as `RunStatus.holds`; a run of another
  account reads without them. Broken envs are no longer derived from `failed` events: the pool's hold is the record.

## Amendment 2026-12-20: a run's results are read in the shape each output runs (Phase 4, results of `over`)

Found on ORCD in the speaker-enrolment pipeline test: three records in two participant groups read
`{r0: group 0's value, r1: group 1's value, r2: NotRun("pending")}`, with no failure. `Run.results()` read every split
node's job at the record's row, but an `over` node's jobs are at the group's index; a per-element node's are at
`(row, k)`, so any graph with one read every record as pending.

- **Each graph output has one shape**, from its node's splits (`node_splits`): per record (its elements included), per
  group of an `over` key, or once. `Run.results()` reads an output only in its shape.
- **Per group.** An output of a node run per group is one value per group, keyed by the key's value:
  `ResultSet.outputs(name)` is `{"p1": ..., "p2": ...}`, never keyed by record and never repeated per record.
  `ResultSet.groups[key]` holds each `Group(key, value, records)` and what it gave, in key value order (`Plan.groups`).
  A group whose job failed gives its fault and is in `failures` as its `Group`, after the records; a group a failed
  record blocked gives `NotRun("blocked")` naming that record's fault. A group's `Output.loops` is empty, since no loop
  runs per group.
- **Per record.** A record gives a fault, block or cancel from its own jobs, its per-element jobs included, never from
  a group's.
- **Once.** A job run once (a gather and what follows it) is a cause of every record and group: a record or group it
  blocked gives `NotRun("blocked")` naming its fault. A failed once job is in `failures` as `OnceJob(node, element)`,
  after the records and the groups, whether or not a graph output reads it. *Fix round 1 (review I-1):* before it, a
  failed gather blocked every record and group with no cause, and `failures` was empty.
- **Per element.** A root graph output of a node run per element has no value per record or group, so planning
  refuses it as the issue `output_per_element` (`planner.output_issues`, raised in `InvalidGraph` with `validate`'s
  issues, ADR-001) before any job runs. Gather it to read it. It is not a `validate` issue, because the `Pipeline`
  builder validates each node it adds with that node's ports as probe outputs, so a mapped node would be refused at
  `add`. *Fix round 1 (review I-2):* the first version refused it only when read, after the whole run.
- **A block names its nearest cause.** A blocked job's `because` is the fault of the nearest failed job upstream of
  it. Upstream is over jobs, not nodes: each results read builds, once, the nodes each node reads (edges, route gates
  and a loop's carried edges) and indexes the failures by node and first index; from the blocked job, the jobs it reads
  are searched breadth first at `(node, element)`, and at one distance the first failed job in graph order and then by
  element is named. A record's job reads its record's jobs, the job of its record's group and every job of a node run
  once; a group's job reads its records' jobs and its own group's; a job run once reads every job of what it reads; an
  element index is kept where both jobs carry its split. Scope is no separate rule: it is these reads.
  *Fix rounds 2-3 (review I-3, I-4, I-5):* a node walk filtered by the blocked scope named an unrelated once job,
  skipped route gates, and kept the scope past a gather. *Fix round 4 (review I-6):* that walk's visited set held nodes
  alone, so a failed `t` met first as a record's direct read was never reached again through a gather of `t`, and
  `k = both(t, gather(t))` read `blocked(None)` for every record but the failed one. Ruling: stop patching the node
  walk and search jobs. A property test on random graphs of per-record, per-group and once nodes, with simulated job
  ends, checks that every blocked record or group names exactly the nearest upstream failure.
- **In-thread pool workers measure their own bytes.** `testing.pools.served` workers share the test process, so by
  default they read the host bytes gained since each started (`since_start` of `host_memory`). Reading the whole
  process charged a long session's memory to them, and the fit refused a job against `POOL_PROFILE`'s 1 GiB grant
  (CI, core 3.14, `Unplaceable`). Real subprocess workers are unchanged. A larger test grant was rejected: it would
  still compare against the session's memory, only later. *Fix round 4 (review I-7):* every reader, `host_memory` by
  default or one passed in, is read from each worker's start, so the test passes a fake host reader and checks each
  worker's gain; it had read the real host, whose resident bytes are None on macOS without psutil.
- **`NotRun("pending")` is a job with no terminal event**, never a job read at a position its node does not run at.
- **Other readers.** `plan.explain()`, the CLI's event lines and provenance (`senselab:element`) name a job by its node
  and element as run and map no element to a record, so they do not share the defect. No dataset write-back of outputs
  exists. `testing.pools.entry_contexts` reads the groups' entries after the records'.
- `MissingExtra`, `Output`, `NotRun`, `Group`, `OnceJob`, `ResultSet` and `read_results` move from
  `runtime/execution/run.py` to `runtime/execution/results.py`, which keeps `run.py` within the 1200-line budget.
