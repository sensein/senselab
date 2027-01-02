# Config derivations

Why each key of a config file has the value it has (P-17). The packaged execution profiles (`packages/senselab-core/src/senselab_core/runtime/data/profiles/`) come first, by profile and top-level key; every other run config or data file gets a `##` section of its own. The YAML files carry a one-line `#` comment per key; the measurement and the reasoning are here.

## laptop

### laptop.name

The packaged profile's name, as `ExecutionProfile.name` and the plan record carry it; the file is `laptop@1.yaml`, version 1 of it.

### laptop.stack_preferences

Empty: no task has two stacks yet, so the backend order a task declares decides. A profile lists a task's stacks best first once a second stack exists.

### laptop.devices

Fastest accelerator first, CPU last. A backend takes the first listed device that the host has and the backend declares.

### laptop.env_roots

Absolute after expansion (or `~`): the loader refuses a root that is not, since a relative one names a directory under each job's working directory.

The per-user cache directories 1.x built its subprocess venvs under, one root per env kind.

### laptop.envs

No torch index override: the CUDA index is probed from the host. A site whose probe is wrong sets torch_index. server_start_margin_s 60: a server start lease is taken before the server is launched and its health deadline begins, so a waiter for it waits the start-up timeout plus this margin, plus the lease's stale bound and the lease timeout; the lease itself beats under `lease`. Not measured: the launch (two process spawns) is sub-second, and the margin is padded for the storage clock's mtime granularity and for a loaded host.

### laptop.model_sources

Null: the hub organisations of the catalogue entries. A site that mirrors or restricts models lists organisations here.

### laptop.model_cache_budget_bytes

Null: measured where the process runs (`hardware.measured_budget`): the total memory of the smallest GPU the process sees, else the host's physical memory. A host backend's state counts against it by its module's `state_bytes`; one declaring `models` must define it, and one declaring none without it counts 0. Measured rather than a number because the memory the cache can hold is the device's or the host's, which the site, not the profile, decides; an unbounded cache kept every earlier model resident in a long-lived process (the batch invariance probe, Phase 3 Task 20c).

### laptop.retry

Three tries and a one second first wait, doubling: the 1.x schedule (1 s, 2 s, 4 s) of SENSELAB_HF_MAX_RETRIES. Not measured: no failure-rate data for the Hub or a mirror exists in this repository. A fault that has not cleared after three seconds of waiting surfaces to the caller rather than stalling the run.

### laptop.network

Online: a laptop reaches the Hub and the data mirrors directly.

### laptop.resource_classes

One class per device the laptop may have, each the host's own CPUs and memory with no time limit and no partition: a laptop runs its workers as local processes. max_workers 1: one worker per class, since a second worker on one host competes for the same memory and device; the plan places a node on the first class of the first listed device the host has and the backend declares. memory_cap_bytes null: no table measures a model yet, and a laptop's free memory is not fixed, so no static cap is checked. No batch size: a placement records batch 1 (T20R-6); `size` sizes the batch where the work runs, from the unit's estimate and the length of each job, filling sizing.memory_headroom of one worker's share of the class's memory beside the resident model, against the device fit on a `cuda` class (its memory_cap_bytes, else the memory of the device seen) and the host fit otherwise, never the other (calibration-probe.md §6.4); batch 1 is the batching that needs no measurement.

### laptop.substrate

local: a laptop starts its pool workers as processes on itself. commands: none, a local substrate runs no scheduler command. placement_hook null and placement_hook_s 0.05: as slurm; a laptop has no site, so no hook is named, and a twentieth of a second bounds a hook a run names itself. execution-profile@6 (route-B S1b fix round 1) dropped start_backoff_first_s, start_backoff_max_s and stop_grace_s, which only the deleted senselab pool read; pydra's substrates take neither.

### laptop.pool

quantum_items 100 and quantum_s 300 are ceilings: `size` derives each unit's quantum from its measure (sizing.load_share) and holds it to at most a hundred jobs and to the jobs that fit in five minutes after the load (and in the class's time_s), and a pool worker stays on a class for at most that many jobs or seconds, so an older queue waits at most a ceiling quantum. Not measured: the fixed quantum the pool used before sizing; the ladder's per-item cost (Task 20 Step 4) shows whether a ceiling binds. poll_s 1 (route-B S1b): the longest wait between two polls of pydra's pool coordinator and of an idle worker, so it is the most a local run adds before a round after a pause; a second keeps a laptop run interactive at one directory listing a second, where the 1.x reproduce controller's 30 s, kept on slurm to spare its controller and file server, would add half a minute per round. first_poll_s 0.25 and poll_cost_factor 20 (#844): pydra's defaults. After progress (a ticket claimed and run, written, first seen claimed or settled, or a worker first seen ready) the waits between polls start at a quarter of a second and double up to poll_s, so a wait after progress is about as long as what it waits for and poll_s bounds only an idle one; a wait is at least twenty times the seconds the last poll spent listing, up to poll_s, which holds the listings (the queues' marks and claims, and the outcomes of each ticket that settled more jobs) to about 5 % of a process's time, or more where twenty times one poll's listings exceed poll_s; reading each job's outcome, once, comes on top. Measured on a cluster node, twenty 2 s calls one after the other at poll_s 30: median time from a call's end to its report 16.7 s before and 0.5 s after (ORCD job 34701783). A worker whose queues stay empty for idle_polls polls exits. Not measured. admit_threads 8 (Task 20R-7a-0 fix round): the threads that ask the result store which of a plan's jobs it would serve, one `admits` (one `context.json` read) per job. The reads are latency-bound, so a thread count bounds open files and not CPU. Measured on local SSD only: 6.9 ms for 1 job and 0.47 ms per job at 10^2 (empty store, 8 threads); not measured on a network file system, where the ORCD run (T20R-10) sets it. The same threads read the header of each input file for one that was cut (#1014), one short read per file: 1,000 made wav files of 160 kB on a network disk, from a node that had not written them, took 0.54 s with one thread and 0.08 s with 16; other counts were not tried. idle_polls 300 (route-B S1b fix round 1, owner ruling): a worker exits after this many polls of poll_s with nothing to claim, so a laptop's workers and their models stay resident for idle_polls × poll_s = 300 s after their last job. The window is what keeps a model loaded from one call to the next in a notebook or script (the process's default session, `default_session`); the ruling sets it at no less than five minutes, the pause between interactive calls a person makes while reading a result. The protocol's floor still holds: a worker must outlast one coordinator gap (one poll), one poll to see the new item and one of margin, so fewer than three would let it exit between a coordinator's reads. Since poll_s is one second here, the window is kept by this count and not by poll_s: lowering poll_s for latency shortens the window unless idle_polls rises with it. The cost of the window is one resident model per class for five minutes after a call, which a closing session ends at once. Not measured. cancel_check_s 0.05: the longest a waiting follower takes to notice a cancel, a human act, so a stated latency (a twentieth of a second is below what a person notices) and not a measurement; its cost is twenty wake-ups a second in the one follower thread of a run, only while it holds an open handle. event_poll_s 0.5: how often `Run.wait` reads the event log of a run another process drives; a stated latency for a person waiting, at one directory read per poll per waiter, which a group on a metadata-limited file system raises. None of the three depends on a resource's speed. execution-profile@6 (fix round 1) dropped first_poll_s, presence_refresh_s and segment_items, which only the deleted senselab pool read. no_progress_s (route-B S1b fix rounds 4 and 5): while a run has jobs in the pool, the driver fails it with `NoProgress` once, for this long, no outcome came back, no job was sent, no worker of a class its jobs wait on was ready or starting (a submitted Slurm worker job that `squeue` still lists counts as starting), and no claim lease of a ticket holding its jobs beat. It names the classes still waiting. Without it a run whose pool never starts a worker waits for ever: ORCD job 30013433 (the S1b GPU tier, a Slurm-substrate pool opened on the node's private /tmp) waited until the test's 700 s timeout ended the process, and the pool's start warnings were lost with it. A job that runs long does not count against the bound while its worker beats its claim, so the bound covers only the time nobody works on the run's jobs: before a worker is ready, or while it is starting. pydra breaks a class whose starts are refused once three have failed and 120 s have passed since the first (its `start_deadline_failures` and `start_deadline_s` defaults, pin `b98cb8a0`), which surfaces as `QueueHeld` naming the start error well inside this bound; the bound catches the silent paths: a pool that starts no worker, a job the pool dropped. start_deadline_s 120 and start_deadline_failures 3 (route-B S1c fix round 1): pydra's own defaults, passed to its `PoolSettings`. A failure is a refused start or a worker that left without a ready mark; a queued Slurm job, or any start still pending, is not one, so a slow queue never breaks a class. Three failures, with their backoff of poll_s · 2^(n-1) between them, separate a broken class from one transient refusal, and 120 s since the first keeps a brief outage (a scheduler restart, a filesystem hiccup) from breaking it; past both, the class's jobs are held with the latest error instead of waiting for `no_progress_s`. A run releases the holds of its plan's classes when it starts, so a break never outlives the run it was seen in. timeout_grace_s (#914, `execution-profile@9.1`, optional): how much longer a call past request_s has to end by itself before the pool expires it, and its worker as long again before it is killed. Null keeps pydra's own 60 s, so a profile without the key behaves as before. Not measured: a site whose scheduler refuses submissions for longer during routine restarts raises start_deadline_s; nothing here depends on one resource's speed. laptop 1800: a cold env build (10 to 20 minutes for an ASR env, the ORCD step-3 figure) plus the largest model load measured (163 s, `tier_budgets.json`) plus margin, the time before a local worker is ready with nobody yet working. Not measured as a stall.

### laptop.sizing

load_share 0.05: a unit's quantum is the fewest jobs whose time keeps its model load and its claim within a twentieth of the quantum's, so loading and claiming cost a worker at most 5 % of its time (the calibrate-then-size design); with neither measured above zero the quantum is the ceiling. A target, chosen, not measured. memory_headroom 0.9: a batch fills at most nine tenths of the worker's memory beside the resident model: on a `cuda` class with a device measure, its memory_cap_bytes against the device pair; otherwise its mem_bytes, else on a local substrate the host's, against the host pair; the tenth left covers allocator fragmentation and a peak above the measured one; the same share is the limit of a class for a unit's resident memory plus `m0` (a class below it leaves no room for the smallest batch, `calibration-probe.md` §7.5), so one derivation holds for both. Not measured; the spread of peak memory over the 10⁴-item ladder point (Task 20 Step 4) replaces it. target_wall_s 1800: the wall time the workers of one queue aim to end its waiting work in, so a queue starts no more workers than end it in half an hour and none for work one worker ends sooner; a target, chosen so a 10⁴-item ladder point ends within one session; laptop's classes have max_workers 1, so it never binds there. calibration_items 4: a unit with no resource-table row first runs four one-job items on one worker; the first carries the model load and the median of the other three, robust to one outlier, is the seconds per item. The least count whose warm items have a median that tolerates one outlier. Batch against throughput (Phase 3 Task 20e, 20g): a batch sized by memory is kept only where items sent in a batch were measured no slower per item than items sent alone; otherwise, and where the batched time is unmeasured, the batch is one (`size` gives both `memory_batch` and the `batch_size` kept). A calibration round whose items include no warm one-job item measures nothing and writes nothing: its load cannot be told from its work. A calibration round measures both: its calibration_items one-job items first, for the load, the claim and the memory; then calibration_items − 1 pairs on the worker the first round warmed, each two items of the memory-sized batch's jobs, one sent as one request and one sent a job per request, so each side has a median of three warm figures (robust to one outlier on each side), each figure one request call over as many jobs and inputs; the batch is kept only where the batched median per-item seconds of that second round is not above the one-per-request median, and at most at the batch that round measured, never the larger memory batch (P-34; Task 20k: speech_to_text~transformers and speechbrain were measured at 16 against a memory batch of 100, the quantum); a larger batch needs a ladder point with jobs enough to measure it, a 10³ GPU point for a batch of 100 (R-237) (Task 20h: one-job items sampled straight after the load read 2 to 5 times the steady cost at 9380b530; Task 20j: one-job items are gathered into one claim and share its wall, so they were one figure carrying a third of a call's fixed cost, R-234). A ladder's tables carry both, since the ladder's pool reads no packaged table and so calibrates every unit in the run. No slack term: the two medians are of one backend on one warm worker, the median absorbs one outlier per side, and a wrong call errs to batch 1, which is never over memory. Cost bound: once per unit per pool (a written row skips it), 2 × (calibration_items − 1) × batch jobs, all real work whose results are kept, and 2 × (calibration_items − 1) claims. Device memory per item is the backend's own request peak over what stays allocated after the request (`torch.cuda.max_memory_allocated` against `memory_allocated`, reported in `done`), divided by the request's items; a server backend, which reports neither, keeps the device read of the worker's processes after each claim (its fixed reservation); a model backend that reports neither (no CUDA initialised in torch) leaves its device memory unmeasured, so its batch is 1, and the pool logs it once per unit. calibration_workers 1: a queue whose units are all unmeasured is given one worker, so the warm items follow the cold one on the same worker and the load is read once; a queue mixing a measured unit with an unmeasured one is sized by the measured one and may run the round on several workers, each giving a cold sample, which `calibrated` reads as well. Workers of a `cuda` class whose substrate shares devices (local: the GPUs the coordinator sees, one per worker as `CUDA_VISIBLE_DEVICES`) are at most devices × floor(memory_cap_bytes / measured device peak), at least one per device and one while the device peak is unmeasured: the measured peak is what one worker holds, so the cap divided by it is how many fit a card. No new key; Slurm workers each hold their own card, so the bound is max_workers there. device_query_s 30: a pool worker reads its processes' device memory once per claim on a `cuda` class with `nvidia-smi --query-compute-apps`, bounded by the hardware probe's `nvidia-smi` bound; not measured, the basis is the command's p99 latency on a loaded GPU node. T20R-6: `size(estimate, grant, config, work, calibration=)` reads these keys as follows. load_share and the item's per-claim cost `a` close an item once its median seconds reach (load_s + a)/load_share; an item also closes before its upper-predicted seconds t·(1 + z·spread) plus `a` pass the grant's quantum_s, with z = calibration.confidence, so about one item in twenty overruns at the configured one-sided 5 %, and at quantum_items jobs; with the slope `u` or the spread unmeasured an item is cut at quantum_items alone and an unmeasured figure is never read as 0. target_wall_s gives the workers: ceil(sum of median predicted seconds / target_wall_s), at most the item count, max_workers and, on shared devices, devices × w_d, where w_d = floor(memory_headroom × cap / P) for the batch peak P = resident + m0 + m1·B*·L_max at the run's longest job, lowered where a measured regime factor says k/ρ_k stops increasing; each worker's memory is cap / w_d, so the workers of one card together stay within memory_headroom of it. calibration.unmeasured_workers gives the workers of a unit with no estimate, which runs the safe values (batch 1, items of quantum_items jobs). No new key. The Pool still reads `size_row` until T20R-7a; calibration_items, calibration_workers and the `Measure`-based derivation above go with T20R-7a′. device_query_s also bounds the host hardware probe (`nvidia-smi`, `sysctl`) that the planner, the pool, a worker's model-cache budget and a worker's hardware class run, each under the profile of its caller; a group whose driver answers slowly raises it once for all of them.

### laptop.calibration

Task 20R-1, design `calibration-probe.md` §11; every value is the design's or a rule stated beside it (ruling O-6).

measures_roots: `${cache_root}/2x/measures`, where `${cache_root}` is senselab's cache root (`SENSELAB_CACHE`, else `~/.cache/senselab/hf`; `revision.cache_root()`), resolved by `resolve_roots`, so the default is written once. A root must be absolute after expansion: a blank root, a repeat and a relative entry are refused at load, and a variable that is unset or empty is no root (logged, never raised), the own root only. Read in order and pooled; writes and leases go to the first writable root, so a read-only member reuses the group's measures and writes its own (§3.3). trust own: a laptop has one user, and another user's records are not read. A run overrides it with the run config's `calibration.trust` (ruling O-3, §3.5). warmup_requests 1: the floor. The first request after a load is cold (it initialises the device and selects kernels), so one request is never evidence, and no resource's measurement raises it. The Estimate carries `warmup_unsettled`, set (True), unset (False) or unknown (None) from the first three warm requests (`since_load` from `warmup_requests`): within one probe's planned length stratum holding both those and `min_requests` later requests, the early requests' median ratio to the baseline `median(later walls) + u·(units − median(later units))`, `u` the single fit's slope (0 when unmeasured), exceeds 1 by more than `confidence × spread` of the single fit, one-sided because a warm-up only slows requests and `confidence` is one-sided; the later level absorbs a cost that is not linear in length across strata, and `u`, fitted across strata, is better determined than a line through one stratum's later requests, whose narrow length range let noise set its slope. Measured by a seeded test over `Probe.plan`'s order (200 LibriSpeech-like or uniform 1-40 s lengths; linear, convex or concave cost; lognormal noise 2-10 %; 30 seeds each): no warm-up effect is flagged at 39/540 = 0.072 (the line-through-later baseline flagged 0.34), and a 1.3x early effect is found at 347/360 = 0.96 at 2-5 % noise and about 0.75 at 10 %; on near-equal lengths the single fit's `u` is arbitrary and the flag rate is 0.22 (register item); `Probe.plan` plans the middle stratum's singles first, so that stratum holds the first warm requests and its multi-job requests are the later ones; None when no stratum holds both, or the fit has no spread or a zero one, and `explain` prints it; a unit whose warm-up is longer than the floor is told so rather than given a larger shared default. length_strata 2: two points fit a line in length (must-fix 8, R-221); the table profile uses 3 to test linearity. min_requests 3: the least count whose median tolerates one outlier. single_item_jobs 2: the schema minimum. The per-item cost `a` is measured per whole probe item (`Estimate.item_s`, the item's wall beyond its requests), so two jobs per item are enough to separate it from the per-request cost and no count of jobs depends on one resource. batched_sizes 1: run time measures B₁ only; the table profile measures 2 (R-237). probe_items is not a key. A probe plans at most `warmup_requests + length_strata × min_requests × (1 + J) + min_requests × single_item_jobs` jobs (`probe_items(config, quantum_items)`, read by `Probe.plan`): its warm-ups, per request of each stratum one single and J batched jobs, and its multi-job items, where J is the jobs of one repetition of a stratum's batched sizes at B₁ = `pool.quantum_items`: B₁, plus round(√B₁) when `batched_sizes` is 2 and that is at least 2 and not B₁. When `plan_batched` plans a smaller B₁ than the device fit allows, because the jobs left or the seconds left refuse the larger, the plan records `over_budget` or `over_seconds`. The batch itself is measured per resource at run time from the unit's device fit. confidence 1.645: one-sided 5 %, the false-batch rate of the batch choice (§5.4 step 6) and the share of items cut past `quantum_s` (§6.2); a wrong batch choice errs to batch 1. drift_confidence 2.576: two-sided 1 %, at most one spurious confirming probe per hundred windows of a stable unit. observations_kept 3: superseded probes kept for audit; three give a median of medians that tolerates one bad probe. unmeasured_workers 1: unmeasured work is not scaled (S5); one worker runs it under the safe values. resolve_s is not a key: `ExecutionProfile.resolve_s` = 2 × (`lease.stale_after_s` + the build lock timeout `locks.TIMEOUT_S`) = 2 × (300 + 600) = 1800 s (Task 20R-7a design amendment, 2026-11-08), so no profile can disagree with its inputs. It is the longest a unit waits in `Resolving` after a worker of its queue is live and not pending, i.e. the longest a live worker takes from its start to its ready mark, which follows the env builds it does first (§7.1, §8): two env builds, each at the build waiter's bound. A queue that needs more builds goes unmeasured, which costs efficiency and changes no result. The 600 s build lock timeout is itself 1.5 times the slowest build measured on one resource (590 s, the lease section above), so `resolve_s` depends on that one measurement until the timeout has a resource-agnostic rule (R-254). Not keys, derived from other keys: `probe_s` = `sizing.load_share × sizing.target_wall_s` (0.05 × 1800 = 90; probe work, like loading, may cost a queue at most a twentieth of its target wall; it counts warm probe requests only, §4.5), `peer_wait_s` = `probe_s + lease.stale_after_s` (90 + 300 = 390; a peer's probe ends within its budget or its lease goes stale) and `drift_window` = `length_strata × min_requests` (6; drift is judged at the precision of the probe's single phase). They are properties, so no profile can disagree with them.

### laptop.lease

Not measured until Task 16, which measures the store root's attribute delay that bounds both values. stale_after_s 300: five times the NFS client's default maximum attribute-cache time (acregmax and acdirmax, 60 s), so a beat directory a live holder made is seen well inside the bound on a shared root. renew_fraction 0.33: the 1.x work pool's rule that a heartbeat is at most a third of the lease, so two missed renewals still leave the lease live. The one place lease settings live: `pool.lease_renew_fraction` and `envs.lease_stale_after_s` were merged here (Task 12), and every lease holder (env build, vLLM start, run manifest, label map) is renewed by pydra's heartbeat every `renew_fraction × stale_after_s`. A beating build needs no bound that covers it, so the env build lease is as stale as any other; a waiter on a build waits stale_after_s plus wait_s (300 + 600 = 900 s) and the lock waits of uv in that build (ADR-003, 2026-12-29). pydra's `LeaseSettings`, which `locks.settings` builds for every lease with missed_beats, refuses a lease where (1 + missed_beats) × renew_fraction × stale_after_s + attribute_delay_s ≥ stale_after_s: the factor allows missed_beats missed beats, and a client may see a beat up to attribute_delay_s late. That is the one bound; the profile's load does not check it (Task 4d-5). attribute_delay_s 0: the laptop profile's roots are on local disk, where a `stat` reads the inode itself and no client attribute cache stands between a beat and a breaker; a floor: a run's leases take the larger of it and the delay pydra's probe measures on the session root and the store root (`warm.check_storage`, Task 4d-5; `locks.measured_delay` for every lease, Task 4d-11). It is also how long the pool keeps the claim of a worker it knows has ended (#962), so that a taker on another host sees what the worker wrote last. 0 is right for a pool used from one computer. The probe runs on one host and does not see the delay between two: on a shared folder it measured 0.0 s where the delay between nodes was 31 s (crossnode-env.md). A pool root on a shared folder that is reopened from another computer may therefore repeat a job whose outcome that computer does not see yet; two live holders never run it. Set 60 for a shared root. missed_beats 1: the beats a live holder may miss without its lease being broken, at least 1. A lease is judged by the age of its newest beat, so a holder whose one beat is late shows an unrefreshed age of two renewal intervals; the bound allows (1 + missed_beats) of them, so 1 survives one missed beat, and a group that wants to survive more sets 2 or more. pydra's lease settings refuse the run when (1 + missed_beats) × renew_fraction × stale_after_s + attribute_delay_s reaches stale_after_s (198 + 60 = 258 < 300 on the slurm template). wait_s 600: how long a taker waits for a live lease, and a floor derived from stale_after_s, not a build time: a taker must outwait a dead holder's lease, which is broken once it is stale_after_s old and may be seen up to attribute_delay_s late, so a wait shorter than that would give up before a break it could make itself, and twice it allows the break and a full retake; 2 × 300 = 600. `JobLease` refuses a wait below stale_after_s + attribute_delay_s at load, and the run's combined lease (a resume under a shorter profile) takes the longest wait_s of its epochs, never less than its combined stale_after_s + attribute_delay_s. The 1.x value, 600, was fitted to one cluster's slowest env build, 590 s (R-254), and is no longer argued from it: a waiter on an env build waits stale_after_s + wait_s and uv's lock waits, and a group whose builds or server starts take longer, measured by its own ladder (`--measures-root`), raises wait_s. `ExecutionProfile.resolve_s` is the env builds a worker waits on before its ready mark (2) times that wait, 1800 s on these profiles. poll_s 0.05: pydra's `poll_min`, the wait before the second attempt to take a held lease, after which the waits double up to pydra's `POLL_MAX`; any positive value is correct, because it trades only handoff latency against stat load, and a group with many waiters on a metadata-limited file system raises it. The keys map one-to-one to pydra's `LeaseSettings` through `locks.settings` (Task 4d-11): stale_after_s, renew_fraction, attribute_delay_s (the floor of attribute_delay), missed_beats, wait_s (timeout, raised to stale_after_s plus a larger measured delay) and poll_s; dir_mode is the lease's mode and record_attempts a caller's retake count. record_attempts 3: a holder displaced before its write takes the lease again and merges; each displacement merged the displacer's entry, so one repeat per concurrent writer finishes the merge, 3 covers two, and a holder displaced on every attempt raises `LeaseLost`, which says its stale_after_s is shorter than the write: the remedy is that bound, never this count. dir_mode '2770': the mode of a lease directory and of its token directory; the lease is made by one process and removed by another of the same group, so it is group read-write-search, setgid so entries keep the root's group, and closed to others; a root only one user touches may narrow it to 0700. The mode is part of the lease section `lease.json` holds, and a worker whose section differs from the run's refuses to start (`LeaseMismatch`).

### laptop.faults

content_attempts 2: the 1.x work pool's DEFAULT_MAX_ATTEMPTS, an item failing for its content twice goes to dead/. infrastructure_replacements 6: the 1.x work pool's DEFAULT_MAX_INTERRUPTS, releases and reaps allowed before an env is reported broken. resource_replacements 0: one per larger memory class the profile lists, and a laptop lists none, so a resource fault fails at once. crashes_charged 2: a protocol rule, not a measurement. One loss of a worker may be the host's (a node fault, a kill from outside), so a first loss of a lone job is retried; a second loss of the same job, alone, on a worker started after the first, cannot be the host's by that argument, so it is charged to the item (`ItemCrashedWorker`, content). Two is the least count that separates the host from the item. Composed with the split: a poisoned item in a request of n jobs loses a worker at each of the ⌈log2 n⌉ levels of the split and then `crashes_charged` times alone, and the pool retries a charged item `content_attempts` times, so at most `content_attempts × (⌈log2 n⌉ + crashes_charged)` workers are lost to one item; a profile on a host known to kill workers raises it, and 1 charges on the first loss.

### laptop.timeouts

Null, no bound: no measurement of the slowest model load or the slowest single request exists. A site's own ladder run (`--measures-root`) gives load_s and the per-input time from which it sets both; a timeout is a resource fault, so a bound set too low re-places work rather than failing it. fetch_s 60: the seconds one network request to fetch a file or read an index may take (the connect, and each read, of the transfer). A stated floor, not a measurement: a minute with no byte is not a slow transfer but a stalled one, and a transient failure is retried under `retry`, so the bound decides how long one try is waited for and not whether the fetch fails.

### laptop.supervisor

start_time_probe_s 5: the longest `ps -o lstart= -p <pid>` may take when a supervisor reads a launched process's start time off Linux (Linux reads /proc/<pid>/stat field 22 and needs no bound). Over 200 calls on a 10-core laptop at load average 4.4 it took a median 2.9 ms and at most 4.8 ms (2026-11-07), so 5 s is about a thousand times the slowest call and only a hung or starved `ps` reaches it. A read that does is an unknown start time; the owner records it as unknown, and the keeper never kills a process whose start time is unknown at launch or at the end, so a bound set too low leaks a process at its owner's death rather than killing one that reused its pid. `lstart` has one-second resolution: a pid reused within the same second as the original start would match, which needs the pid space to wrap within a second. The process-wide supervisor, which no run configures, takes the packaged laptop profile's value. reap_poll_s 0.05: the seconds between the reaper's passes over adopted orphans; any positive value is correct, as it trades the latency of reaping a zombie against one wait call per orphan per pass. exit_bound_s 5: the seconds a leaving supervisor waits for the processes it killed to be reaped; SIGKILL is delivered at once, and only a process in uninterruptible I/O on a hung mount outlasts it, so the bound caps how long an exit waits on such a process, and a group with that failure raises it.

### laptop.services

idle_exit_s 600: ten minutes, twice the pool quantum, so a service outlives a consumer's yield to another queue and the next quantum's requests find it up. Not measured: no measurement of how long consumers leave a service idle exists.

### laptop.store

commit_attempts 3: a `put` that finds its target corrupt quarantines it and commits again. The first attempt finds the corrupt entry, the second replaces it, and the third allows one concurrent writer to have written a corrupt one in between; a target still corrupt after that is the store's fault, raised as `RuntimeError` naming the entry. Counts retries, decides no result.

### laptop.vllm

startup_s 1800: the seconds a server has to be healthy once its start lease is held. Derived from sizing.target_wall_s (1800): a server that cannot be healthy within the wall time a queue's work is aimed to finish in cannot serve that work, so the two are one figure, and a group that changes one changes the other. It replaces `startup_timeout_s`, which the packaged `pii_spans` server settings carried as 1800 s from one H100 test of one 31B model; a model's load time is a resource's, so the backend no longer declares it and a group sets it from its own measured server starts (the probe's load time). poll_s 0.5: the seconds between reads of the server's health while it starts; a stated latency, one loopback request per poll. request_s 600: the seconds one request to the server may take; a stated floor, not a measurement, because a reply's time is the engine's and the resource's; a group sets it from its ladder's per-request time, as it sets `timeouts.request_s`. stop_s 60: the seconds the server's process group is given after SIGTERM before SIGKILL, to release the device memory an engine holds; a stated floor, and a group whose engine takes longer raises it. health_s 5: the seconds one read of `/health` may take on loopback; a healthy engine answers at once, so a read that takes this long is read as not yet healthy.

### laptop.worker

hello_s 60: the seconds a started worker has to send its hello. It also bounds trying the interpreter of an env on the host its workers run on, which is a part of that start. The hello precedes the model load (the load follows `init`), so the bound is a cold interpreter start and the imports of the worker's stack, not a model's size; a stated floor, and a group on a cold shared file system raises it. exit_poll_s 1 (Phase 4 Task 4d-3, fix round 1): the real seconds between two looks at whether the worker process has exited, and one look's bound. pydra's lifeline shim keeps the worker's stdout open while any descendant lives, so without the look a worker that exits under a live descendant leaves its reply awaited until the call's timeout. A look reads only that pid's start time (`/proc/<pid>/stat` on Linux, one `ps -o lstart= -p` elsewhere) and compares it with the one read at the hello; a failed or slow read is unknown and looked at again, never taken for an exit. Measured on a 10-core macOS laptop at load average 1.7 (an upper bound): median 3.6 ms wall and 3.6 ms CPU per look, so one look a second is about 0.4 % of a core per worker; on Linux a look is one small file read. A site that wants an exit under a descendant noticed sooner lowers it, at that cost per second. stop_s 10: in senselab's own close and the provider close (not the pool's stop on a lost claim, an expired call or a drain, which uses pydra's own windows, R-338), the seconds a stopped worker has from its stop line (or, on a host fault, SIGTERM) to SIGKILL; pydra's own `TERM_TIMEOUT`, which with kill_s keeps a stop under Slurm's default KillWait of 30 s. kill_s 5: the seconds a group has to be gone after SIGKILL, which cannot be caught, so only a process in uninterruptible sleep reaches it. join_s 2: the seconds the exit watcher and the pipe readers share to stop once the group is gone; they only drain what is already in the pipes. A close therefore takes at most stop_s + kill_s + join_s + 1 s (pydra's reap of the leader): 18 s; a provider close adds settle_s: 48 s. settle_s 30: the seconds a provider close waits for a stopped worker's device memory to be listed free, pydra's own `gpu_settle_timeout`; a driver releases a dead process's memory within seconds, so it is a hang cap. Not measured on ORCD.

## slurm

The packaged Slurm template. Every value that is one site's (partition, gres, grant sizes, time limit, env roots, the number of workers) is a `<fill: ...>` placeholder, and `ExecutionProfile.load` refuses the profile, naming each key, until a user's copy or override replaces them (P-42). The other values are not one site's: they are the pool's cadence and the lease and fault budgets, derived below.

### slurm.name

The template's name; a copy renames it, since a site profile is named for its site.

### slurm.stack_preferences

Empty: no task has two stacks yet, so the backend order a task declares decides. A profile lists a task's stacks best first once a second stack exists.

### slurm.devices

CUDA first, CPU last. A backend takes the first listed device that the host has and the backend declares; a Slurm cluster with no GPU partition lists `cpu` alone.

### slurm.env_roots

Placeholders: a directory every compute node reaches, which is storage the user chooses and never the home directory, which is quota-limited and slow for many small files. A user's copy may write `${VAR:-fallback}` to let one variable move the root per job.

### slurm.envs

No torch index override: the CUDA index is probed from the host. A site whose probe is wrong sets torch_index. server_start_margin_s 60: a server start lease is taken before the server is launched and its health deadline begins, so a waiter for it waits the start-up timeout plus this margin, plus the lease's stale bound and the lease timeout; the lease itself beats under `lease`. Not measured: the launch (two process spawns) is sub-second, and the margin is padded for the storage clock's mtime granularity and for a loaded host.

### slurm.model_sources

Null: the hub organisations of the catalogue entries. A site that mirrors or restricts models lists organisations here.

### slurm.model_cache_budget_bytes

Null: measured, as laptop.model_cache_budget_bytes: on a GPU node the smallest visible GPU's memory, else the node's physical memory.

### slurm.retry

Three tries and a one second first wait, doubling: the 1.x schedule (1 s, 2 s, 4 s) of SENSELAB_HF_MAX_RETRIES. Not measured: no failure-rate data for the Hub or a mirror exists in this repository. A fault that has not cleared after three seconds of waiting surfaces to the caller rather than stalling the run.

### slurm.network

Online: compute nodes are assumed to reach the Hub and the data mirrors; a user whose nodes do not sets `offline`.

### slurm.resource_classes

Two classes, `cpu` and `gpu`, each with the grant keys as placeholders: cpus, mem_bytes, time_s, partition and max_workers, and on `gpu` the gres of one card. They are placeholders because every one is a site fact: the partition names, the grant a group is allowed, the time limit and the worker count its QOS permits. `gpu` carries no `gpu_type` and no `memory_cap_bytes`: its device memory depends on the card, so no static cap is checked. A user adds typed classes (`gpu:<type>` with a `gpu_type`, gres and `memory_cap_bytes`; `svc:<type>` as the service class a server backend such as vLLM is placed on before any other class, so one worker registers the server and every other worker of that identity on the host consumes it; a larger-memory `cpu:<name>` class that a resource fault moves to), or deletes a class the site lacks. Typed classes are listed before the untyped one, so a plan never chooses `gpu` first when a typed class fits. max_workers: a bound the user sets from the QOS; on a shared device sizing bounds it further by device memory (slurm.sizing). No batch size: a placement records batch 1 (T20R-6); `size` sizes the batch where the work runs, from the unit's estimate and the length of each job, filling sizing.memory_headroom of one worker's share of the class's memory beside the resident model, against the device fit on a `cuda` class (its memory_cap_bytes, else the memory of the device seen) and the host fit otherwise, never the other (calibration-probe.md §6.4); batch 1 is the batching that needs no measurement.

### slurm.substrate

slurm: workers are Slurm jobs submitted per resource class. qos_cpu_cap null: the cap is the account's QOS MaxTRESPU CPU limit, which is the user's to set; exclude_nodes empty, a site lists nodes it has found broken. commands.timeout_s 60, commands.attempts 3, commands.retry_first_s 0.5: one Slurm command may take a minute, is tried three times, and waits half a second, then a second, between tries. Not measured: the constants the substrate carried before (SLURM_TIMEOUT_S, SLURM_TRIES, retry_s); the basis to measure is the p99 latency of sbatch and squeue on the site and the controller's failure rate. A submission is idempotent under these settings: each intended worker's job carries a name of its own, and after a try that fails or times out the name is looked up with squeue before the next try, so a try whose job was queued is never submitted again. The lookup reads `squeue --states=all`, which lists a job until slurmctld purges it MinJobAge after it ends (default 300 s), so the bound is: commands.timeout_s + commands.retry_first_s × 2^(commands.attempts − 1) must stay below the site's MinJobAge (`scontrol show config | grep MinJobAge`). With these values that is 60 + 0.5 × 4 = 62 s against 300 s. A job that started, ended and was purged inside that window never reached its run, so its duplicate is surplus that scale stops. A duplicate the controller registers after the lookup has the same name, is listed by `live` with the run's other jobs, and is cancelled when the fleet closes. One submission holds the scaler thread at most commands.attempts × (commands.timeout_s + one lookup), and a lookup is itself at most commands.attempts × commands.timeout_s plus its waits: (3 × 60 + 1.5) for the lookup, so about 3 × (60 + 181.5) = 725 s in the worst case; the first submission that fails ends that start call, so no further worker is submitted that round. While the substrate backs off, the scaler wakes when the wait ends rather than at the next poll_s. placement_hook null and placement_hook_s 1: senselab ships no site hook, a site names its own as `module:callable` (or a run gives `placement_hook`); the hook is called once per class when a run starts, before its pool session opens, and a call that has not answered within placement_hook_s is a failed hook, whose class keeps its explicit and profile values; a second bounds it well below a worker's start. Provisional: the basis to measure is a real adapter's call time (a hook that reads live idle resources, say), after which the bound is its p99 with margin. execution-profile@6 (fix round 1) dropped start_backoff_first_s, start_backoff_max_s and stop_grace_s, which only the deleted senselab pool read.

### slurm.pool

quantum_items 100 and quantum_s 300 are ceilings: `size` derives each unit's quantum from its measure (sizing.load_share) and holds it to at most a hundred jobs and to the jobs that fit in five minutes after the load (and in the class's time_s), and a pool worker stays on a class for at most that many jobs or seconds, so an older queue waits at most a ceiling quantum. Not measured: the fixed quantum the pool used before sizing; the ladder's per-item cost (Task 20 Step 4) shows whether a ceiling binds. poll_s 30: the 1.x reproduce controller's poll interval; a worker whose queues stay empty for idle_polls polls exits. first_poll_s 0.25 and poll_cost_factor 20 (#844): pydra's defaults. After progress (a ticket claimed and run, written, first seen claimed or settled, or a worker first seen ready) the waits between polls start at a quarter of a second and double up to poll_s, so a wait after progress is about as long as what it waits for and poll_s bounds only an idle one; a wait is at least twenty times the seconds the last poll spent listing, up to poll_s, which holds the listings (the queues' marks and claims, and the outcomes of each ticket that settled more jobs) to about 5 % of a process's time, or more where twenty times one poll's listings exceed poll_s; reading each job's outcome, once, comes on top. Measured on a cluster node, twenty 2 s calls one after the other at poll_s 30: median time from a call's end to its report 16.7 s before and 0.5 s after (ORCD job 34701783). admit_threads 8 (Task 20R-7a-0 fix round): the threads that ask the result store which of a plan's jobs it would serve, one `admits` (one `context.json` read) per job. The reads are latency-bound, so a thread count bounds open files and not CPU. Measured on local SSD only: 6.9 ms for 1 job and 0.47 ms per job at 10^2 (empty store, 8 threads); not measured on a network file system, where the ORCD run (T20R-10) sets it. The same threads read the header of each input file for one that was cut (#1014), one short read per file: 1,000 made wav files of 160 kB on a network disk, from a node that had not written them, took 0.54 s with one thread and 0.08 s with 16; other counts were not tried. idle_polls 3: a worker exits after this many polls of poll_s with nothing to claim. Derived from the protocol, not measured: a coordinator reads outcomes at most poll_s apart and enqueues the dependents after that read, so a worker that is to still be there for them outlasts one coordinator gap (one poll), one poll to see the new item and one of margin; fewer than two would let a worker exit between a coordinator's reads, and a group that wants workers to linger sets more. cancel_check_s 0.05: the longest a waiting follower takes to notice a cancel, a human act, so a stated latency (a twentieth of a second is below what a person notices) and not a measurement; its cost is twenty wake-ups a second in the one follower thread of a run, only while it holds an open handle. event_poll_s 0.5: how often `Run.wait` reads the event log of a run another process drives; a stated latency for a person waiting, at one directory read per poll per waiter, which a group on a metadata-limited file system raises. None of the three depends on a resource's speed. execution-profile@6 (fix round 1) dropped first_poll_s, presence_refresh_s and segment_items, which only the deleted senselab pool read. no_progress_s (route-B S1b fix rounds 4 and 5): while a run has jobs in the pool, the driver fails it with `NoProgress` once, for this long, no outcome came back, no job was sent, no worker of a class its jobs wait on was ready or starting (a submitted Slurm worker job that `squeue` still lists counts as starting), and no claim lease of a ticket holding its jobs beat. It names the classes still waiting. Without it a run whose pool never starts a worker waits for ever: ORCD job 30013433 (the S1b GPU tier, a Slurm-substrate pool opened on the node's private /tmp) waited until the test's 700 s timeout ended the process, and the pool's start warnings were lost with it. A job that runs long does not count against the bound while its worker beats its claim, so the bound covers only the time nobody works on the run's jobs: before a worker is ready, or while it is starting. pydra breaks a class whose starts are refused once three have failed and 120 s have passed since the first (its `start_deadline_failures` and `start_deadline_s` defaults, pin `b98cb8a0`), which surfaces as `QueueHeld` naming the start error well inside this bound; the bound catches the silent paths: a pool that starts no worker, a job the pool dropped. start_deadline_s 120 and start_deadline_failures 3 (route-B S1c fix round 1): pydra's own defaults, passed to its `PoolSettings`. A failure is a refused start or a worker that left without a ready mark; a queued Slurm job, or any start still pending, is not one, so a slow queue never breaks a class. Three failures, with their backoff of poll_s · 2^(n-1) between them, separate a broken class from one transient refusal, and 120 s since the first keeps a brief outage (a scheduler restart, a filesystem hiccup) from breaking it; past both, the class's jobs are held with the latest error instead of waiting for `no_progress_s`. A run releases the holds of its plan's classes when it starts, so a break never outlives the run it was seen in. timeout_grace_s (#914, `execution-profile@9.1`, optional): how much longer a call past request_s has to end by itself before the pool expires it, and its worker as long again before it is killed. Null keeps pydra's own 60 s, so a profile without the key behaves as before. Not measured: a site whose scheduler refuses submissions for longer during routine restarts raises start_deadline_s; nothing here depends on one resource's speed. slurm 2700: the laptop's 1800 plus pydra's start budget at poll_s 30 (about 930 s before six refused starts break a class), so a refused start surfaces as `QueueHeld` first. A queued worker job counts as starting, so the queue wait is not in it. A test tier that runs pool jobs under the 700 s `limits` budget sets 600 in its profile copy (`NO_PROGRESS_S`), which holds only when its envs are already built.

### slurm.sizing

load_share 0.05: a unit's quantum is the fewest jobs whose time keeps its model load and its claim within a twentieth of the quantum's, so loading and claiming cost a worker at most 5 % of its time (the calibrate-then-size design); with neither measured above zero the quantum is the ceiling. A target, chosen, not measured. memory_headroom 0.9: a batch fills at most nine tenths of the worker's memory beside the resident model: on a `cuda` class with a device measure, its memory_cap_bytes against the device pair; otherwise its mem_bytes, else on a local substrate the host's, against the host pair; the tenth left covers allocator fragmentation and a peak above the measured one; the same share is the limit of a class for a unit's resident memory plus `m0` (a class below it leaves no room for the smallest batch, `calibration-probe.md` §7.5), so one derivation holds for both. Not measured; the spread of peak memory over the 10⁴-item ladder point (Task 20 Step 4) replaces it. target_wall_s 1800: the wall time the workers of one queue aim to end its waiting work in, so a queue starts no more workers than end it in half an hour and none for work one worker ends sooner; a target, chosen so a 10⁴-item ladder point ends within one session. calibration_items 4: a unit with no resource-table row first runs four one-job items on one worker; the first carries the model load and the median of the other three, robust to one outlier, is the seconds per item. The least count whose warm items have a median that tolerates one outlier. Batch against throughput (Phase 3 Task 20e, 20g): a batch sized by memory is kept only where items sent in a batch were measured no slower per item than items sent alone; otherwise, and where the batched time is unmeasured, the batch is one (`size` gives both `memory_batch` and the `batch_size` kept). A calibration round whose items include no warm one-job item measures nothing and writes nothing: its load cannot be told from its work. A calibration round measures both: its calibration_items one-job items first, for the load, the claim and the memory; then calibration_items − 1 pairs on the worker the first round warmed, each two items of the memory-sized batch's jobs, one sent as one request and one sent a job per request, so each side has a median of three warm figures (robust to one outlier on each side), each figure one request call over as many jobs and inputs; the batch is kept only where the batched median per-item seconds of that second round is not above the one-per-request median, and at most at the batch that round measured, never the larger memory batch (P-34; Task 20k: speech_to_text~transformers and speechbrain were measured at 16 against a memory batch of 100, the quantum); a larger batch needs a ladder point with jobs enough to measure it, a 10³ GPU point for a batch of 100 (R-237) (Task 20h: one-job items sampled straight after the load read 2 to 5 times the steady cost at 9380b530; Task 20j: one-job items are gathered into one claim and share its wall, so they were one figure carrying a third of a call's fixed cost, R-234). A ladder's tables carry both, since the ladder's pool reads no packaged table and so calibrates every unit in the run. No slack term: the two medians are of one backend on one warm worker, the median absorbs one outlier per side, and a wrong call errs to batch 1, which is never over memory. Cost bound: once per unit per pool (a written row skips it), 2 × (calibration_items − 1) × batch jobs, all real work whose results are kept, and 2 × (calibration_items − 1) claims. Device memory per item is the backend's own request peak over what stays allocated after the request (`torch.cuda.max_memory_allocated` against `memory_allocated`, reported in `done`), divided by the request's items; a server backend, which reports neither, keeps the device read of the worker's processes after each claim (its fixed reservation); a model backend that reports neither (no CUDA initialised in torch) leaves its device memory unmeasured, so its batch is 1, and the pool logs it once per unit. calibration_workers 1: a queue whose units are all unmeasured is given one worker, so the warm items follow the cold one on the same worker and the load is read once; a queue mixing a measured unit with an unmeasured one is sized by the measured one and may run the round on several workers, each giving a cold sample, which `calibrated` reads as well. Workers of a `cuda` class whose substrate shares devices (local: the GPUs the coordinator sees, one per worker as `CUDA_VISIBLE_DEVICES`) are at most devices × floor(memory_cap_bytes / measured device peak), at least one per device and one while the device peak is unmeasured: the measured peak is what one worker holds, so the cap divided by it is how many fit a card. No new key; Slurm workers each hold their own card, so the bound is max_workers there. device_query_s 30: a pool worker reads its processes' device memory once per claim on a `cuda` class with `nvidia-smi --query-compute-apps`, bounded by the hardware probe's `nvidia-smi` bound; not measured, the basis is the command's p99 latency on a loaded GPU node. T20R-6: `size(estimate, grant, config, work, calibration=)` reads these keys as follows. load_share and the item's per-claim cost `a` close an item once its median seconds reach (load_s + a)/load_share; an item also closes before its upper-predicted seconds t·(1 + z·spread) plus `a` pass the grant's quantum_s, with z = calibration.confidence, so about one item in twenty overruns at the configured one-sided 5 %, and at quantum_items jobs; with the slope `u` or the spread unmeasured an item is cut at quantum_items alone and an unmeasured figure is never read as 0. target_wall_s gives the workers: ceil(sum of median predicted seconds / target_wall_s), at most the item count, max_workers and, on shared devices, devices × w_d, where w_d = floor(memory_headroom × cap / P) for the batch peak P = resident + m0 + m1·B*·L_max at the run's longest job, lowered where a measured regime factor says k/ρ_k stops increasing; each worker's memory is cap / w_d, so the workers of one card together stay within memory_headroom of it. calibration.unmeasured_workers gives the workers of a unit with no estimate, which runs the safe values (batch 1, items of quantum_items jobs). No new key. The Pool still reads `size_row` until T20R-7a; calibration_items, calibration_workers and the `Measure`-based derivation above go with T20R-7a′. device_query_s also bounds the host hardware probe (`nvidia-smi`, `sysctl`) that the planner, the pool, a worker's model-cache budget and a worker's hardware class run, each under the profile of its caller; a group whose driver answers slowly raises it once for all of them.

### slurm.calibration

Task 20R-1, design `calibration-probe.md` §11; every value is the design's or a rule stated beside it (ruling O-6).

measures_roots: `${cache_root}/2x/measures` alone, where `${cache_root}` is senselab's cache root (`SENSELAB_CACHE`, else `~/.cache/senselab/hf`; `revision.cache_root()`), resolved by `resolve_roots`, so the default is written once. A group that shares measures lists its shared root first, written `${VAR}` with no fallback (a fallback under `~` would give each member a private root and `trust: group` nothing to pool), and sets `trust: group`. Variables are expanded at load, as in every profile value (`layers.expand_document`): `${VAR}` unset or empty refuses the profile naming the key and the variable, and `${VAR:-}` is an optional root, left out when the variable is unset or empty. A root must be absolute after expansion: a blank root, a repeat and a relative entry are refused at load. Read in order and pooled; writes and leases go to the first writable root, so a read-only member reuses the group's measures and writes its own (§3.3). trust own: the template assumes one user, and another user's records are not read; a group that pools measures sets `group`, and then a record kind that supersedes or caps (`drift`, `supersede`, `regime`, `oom`) acts only for readers whose filter admits it. A run overrides it with the run config's `calibration.trust` (ruling O-3, §3.5). warmup_requests 1: the floor. The first request after a load is cold (it initialises the device and selects kernels), so one request is never evidence, and no resource's measurement raises it. The Estimate carries `warmup_unsettled`, set (True), unset (False) or unknown (None) from the first three warm requests (`since_load` from `warmup_requests`): within one probe's planned length stratum holding both those and `min_requests` later requests, the early requests' median ratio to the baseline `median(later walls) + u·(units − median(later units))`, `u` the single fit's slope (0 when unmeasured), exceeds 1 by more than `confidence × spread` of the single fit, one-sided because a warm-up only slows requests and `confidence` is one-sided; the later level absorbs a cost that is not linear in length across strata, and `u`, fitted across strata, is better determined than a line through one stratum's later requests, whose narrow length range let noise set its slope. Measured by a seeded test over `Probe.plan`'s order (200 LibriSpeech-like or uniform 1-40 s lengths; linear, convex or concave cost; lognormal noise 2-10 %; 30 seeds each): no warm-up effect is flagged at 39/540 = 0.072 (the line-through-later baseline flagged 0.34), and a 1.3x early effect is found at 347/360 = 0.96 at 2-5 % noise and about 0.75 at 10 %; on near-equal lengths the single fit's `u` is arbitrary and the flag rate is 0.22 (register item); `Probe.plan` plans the middle stratum's singles first, so that stratum holds the first warm requests and its multi-job requests are the later ones; None when no stratum holds both, or the fit has no spread or a zero one, and `explain` prints it; a unit whose warm-up is longer than the floor is told so rather than given a larger shared default. length_strata 2: two points fit a line in length (must-fix 8, R-221); the table profile uses 3 to test linearity. min_requests 3: the least count whose median tolerates one outlier. single_item_jobs 2: the schema minimum. The per-item cost `a` is measured per whole probe item (`Estimate.item_s`, the item's wall beyond its requests), so two jobs per item are enough to separate it from the per-request cost and no count of jobs depends on one resource. batched_sizes 1: run time measures B₁ only; the table profile measures 2 (R-237). probe_items is not a key. A probe plans at most `warmup_requests + length_strata × min_requests × (1 + J) + min_requests × single_item_jobs` jobs (`probe_items(config, quantum_items)`, read by `Probe.plan`): its warm-ups, per request of each stratum one single and J batched jobs, and its multi-job items, where J is the jobs of one repetition of a stratum's batched sizes at B₁ = `pool.quantum_items`: B₁, plus round(√B₁) when `batched_sizes` is 2 and that is at least 2 and not B₁. When `plan_batched` plans a smaller B₁ than the device fit allows, because the jobs left or the seconds left refuse the larger, the plan records `over_budget` or `over_seconds`. The batch itself is measured per resource at run time from the unit's device fit. confidence 1.645: one-sided 5 %, the false-batch rate of the batch choice (§5.4 step 6) and the share of items cut past `quantum_s` (§6.2); a wrong batch choice errs to batch 1. drift_confidence 2.576: two-sided 1 %, at most one spurious confirming probe per hundred windows of a stable unit. observations_kept 3: superseded probes kept for audit; three give a median of medians that tolerates one bad probe. unmeasured_workers 1: unmeasured work is not scaled (S5); one worker runs it under the safe values. resolve_s is not a key: `ExecutionProfile.resolve_s` = 2 × (`lease.stale_after_s` + the build lock timeout `locks.TIMEOUT_S`) = 2 × (300 + 600) = 1800 s (Task 20R-7a design amendment, 2026-11-08), so no profile can disagree with its inputs. It is the longest a unit waits in `Resolving` after a worker of its queue is live and not pending, i.e. the longest a live worker takes from its start to its ready mark, which follows the env builds it does first (§7.1, §8): two env builds, each at the build waiter's bound. A queue that needs more builds goes unmeasured, which costs efficiency and changes no result. The 600 s build lock timeout is itself 1.5 times the slowest build measured on one resource (590 s, the lease section above), so `resolve_s` depends on that one measurement until the timeout has a resource-agnostic rule (R-254). Not keys, derived from other keys: `probe_s` = `sizing.load_share × sizing.target_wall_s` (0.05 × 1800 = 90; probe work, like loading, may cost a queue at most a twentieth of its target wall; it counts warm probe requests only, §4.5), `peer_wait_s` = `probe_s + lease.stale_after_s` (90 + 300 = 390; a peer's probe ends within its budget or its lease goes stale) and `drift_window` = `length_strata × min_requests` (6; drift is judged at the precision of the probe's single phase). They are properties, so no profile can disagree with them.

### slurm.lease

Not measured until Task 16, which measures the store root's attribute delay that bounds both values. stale_after_s 300: five times the NFS client's default maximum attribute-cache time (acregmax and acdirmax, 60 s), so a beat directory a live holder made is seen well inside the bound on a shared root. renew_fraction 0.33: the 1.x work pool's rule that a heartbeat is at most a third of the lease, so two missed renewals still leave the lease live. The one place lease settings live: `pool.lease_renew_fraction` and `envs.lease_stale_after_s` were merged here (Task 12), and every lease holder (env build, vLLM start, run manifest, label map) is renewed by pydra's heartbeat every `renew_fraction × stale_after_s`. A beating build needs no bound that covers it, so the env build lease is as stale as any other; a waiter on a build waits stale_after_s plus wait_s (300 + 600 = 900 s) and the lock waits of uv in that build (ADR-003, 2026-12-29). pydra's `LeaseSettings`, which `locks.settings` builds for every lease with missed_beats, refuses a lease where (1 + missed_beats) × renew_fraction × stale_after_s + attribute_delay_s ≥ stale_after_s: the factor allows missed_beats missed beats, and a client may see a beat up to attribute_delay_s late. That is the one bound; the profile's load does not check it (Task 4d-5). attribute_delay_s 60: the NFS client default acdirmax; a floor: a run's leases take the larger of it and the delay pydra's probe measures on the session root and the store root (`warm.check_storage`, Task 4d-5; `locks.measured_delay` for every lease, Task 4d-11). The early takeover of an ended worker's claim (#962) does not apply: the coordinator is not the parent of a Slurm worker, so the claim's age decides. With the defaults, 2 × 0.33 × 300 + 60 = 258 s < 300 s. missed_beats 1: the beats a live holder may miss without its lease being broken, at least 1. A lease is judged by the age of its newest beat, so a holder whose one beat is late shows an unrefreshed age of two renewal intervals; the bound allows (1 + missed_beats) of them, so 1 survives one missed beat, and a group that wants to survive more sets 2 or more. pydra's lease settings refuse the run when (1 + missed_beats) × renew_fraction × stale_after_s + attribute_delay_s reaches stale_after_s (198 + 60 = 258 < 300 on the slurm template). wait_s 600: how long a taker waits for a live lease, and a floor derived from stale_after_s, not a build time: a taker must outwait a dead holder's lease, which is broken once it is stale_after_s old and may be seen up to attribute_delay_s late, so a wait shorter than that would give up before a break it could make itself, and twice it allows the break and a full retake; 2 × 300 = 600. `JobLease` refuses a wait below stale_after_s + attribute_delay_s at load, and the run's combined lease (a resume under a shorter profile) takes the longest wait_s of its epochs, never less than its combined stale_after_s + attribute_delay_s. The 1.x value, 600, was fitted to one cluster's slowest env build, 590 s (R-254), and is no longer argued from it: a waiter on an env build waits stale_after_s + wait_s and uv's lock waits, and a group whose builds or server starts take longer, measured by its own ladder (`--measures-root`), raises wait_s. `ExecutionProfile.resolve_s` is the env builds a worker waits on before its ready mark (2) times that wait, 1800 s on these profiles. poll_s 0.05: pydra's `poll_min`, the wait before the second attempt to take a held lease, after which the waits double up to pydra's `POLL_MAX`; any positive value is correct, because it trades only handoff latency against stat load, and a group with many waiters on a metadata-limited file system raises it. The keys map one-to-one to pydra's `LeaseSettings` through `locks.settings` (Task 4d-11): stale_after_s, renew_fraction, attribute_delay_s (the floor of attribute_delay), missed_beats, wait_s (timeout, raised to stale_after_s plus a larger measured delay) and poll_s; dir_mode is the lease's mode and record_attempts a caller's retake count. record_attempts 3: a holder displaced before its write takes the lease again and merges; each displacement merged the displacer's entry, so one repeat per concurrent writer finishes the merge, 3 covers two, and a holder displaced on every attempt raises `LeaseLost`, which says its stale_after_s is shorter than the write: the remedy is that bound, never this count. dir_mode '2770': the mode of a lease directory and of its token directory; the lease is made by one process and removed by another of the same group, so it is group read-write-search, setgid so entries keep the root's group, and closed to others; a root only one user touches may narrow it to 0700. The mode is part of the lease section `lease.json` holds, and a worker whose section differs from the run's refuses to start (`LeaseMismatch`).

### slurm.faults

content_attempts 2: the 1.x work pool's DEFAULT_MAX_ATTEMPTS, an item failing for its content twice goes to dead/. infrastructure_replacements 6: the 1.x work pool's DEFAULT_MAX_INTERRUPTS, releases and reaps allowed before an env is reported broken. resource_replacements 0: one per larger memory class the profile lists, and the template lists none, so a resource fault fails at once; a user who adds a larger class raises it by one for each. crashes_charged 2: as for the laptop, a protocol rule: one loss of a worker may be the host's, a second of the same job alone on a fresh worker is the item's.

### slurm.timeouts

Null, no bound: no measurement of the slowest model load or the slowest single request exists. A site's own ladder run (`--measures-root`) gives load_s and the per-input time from which it sets both; a timeout is a resource fault, so a bound set too low re-places work rather than failing it. fetch_s 60: the seconds one network request to fetch a file or read an index may take (the connect, and each read, of the transfer). A stated floor, not a measurement: a minute with no byte is not a slow transfer but a stalled one, and a transient failure is retried under `retry`, so the bound decides how long one try is waited for and not whether the fetch fails.

### slurm.services

idle_exit_s 600: ten minutes, twice the pool quantum, so a service outlives a consumer's yield to another queue and the next quantum's requests find it up. Not measured: no measurement of how long consumers leave a service idle exists.

### slurm.supervisor

start_time_probe_s 5: as laptop; the longest `ps -o lstart= -p <pid>` may take when a supervisor reads a launched process's start time off Linux (Linux reads /proc/<pid>/stat field 22 and needs no bound). Over 200 calls on a 10-core laptop at load average 4.4 it took a median 2.9 ms and at most 4.8 ms (2026-11-07), so 5 s is about a thousand times the slowest call and only a hung or starved `ps` reaches it. A read that does is an unknown start time; the owner records it as unknown, and the keeper never kills a process whose start time is unknown at launch or at the end, so a bound set too low leaks a process at its owner's death rather than killing one that reused its pid. `lstart` has one-second resolution: a pid reused within the same second as the original start would match, which needs the pid space to wrap within a second. reap_poll_s 0.05: the seconds between the reaper's passes over adopted orphans; any positive value is correct, as it trades the latency of reaping a zombie against one wait call per orphan per pass. exit_bound_s 5: the seconds a leaving supervisor waits for the processes it killed to be reaped; SIGKILL is delivered at once, and only a process in uninterruptible I/O on a hung mount outlasts it, so the bound caps how long an exit waits on such a process, and a group with that failure raises it.

### slurm.store

commit_attempts 3: a `put` that finds its target corrupt quarantines it and commits again. The first attempt finds the corrupt entry, the second replaces it, and the third allows one concurrent writer to have written a corrupt one in between; a target still corrupt after that is the store's fault, raised as `RuntimeError` naming the entry. Counts retries, decides no result.

### slurm.vllm

startup_s 1800: the seconds a server has to be healthy once its start lease is held. Derived from sizing.target_wall_s (1800): a server that cannot be healthy within the wall time a queue's work is aimed to finish in cannot serve that work, so the two are one figure, and a group that changes one changes the other. It replaces `startup_timeout_s`, which the packaged `pii_spans` server settings carried as 1800 s from one H100 test of one 31B model; a model's load time is a resource's, so the backend no longer declares it and a group sets it from its own measured server starts (the probe's load time). poll_s 0.5: the seconds between reads of the server's health while it starts; a stated latency, one loopback request per poll. request_s 600: the seconds one request to the server may take; a stated floor, not a measurement, because a reply's time is the engine's and the resource's; a group sets it from its ladder's per-request time, as it sets `timeouts.request_s`. stop_s 60: the seconds the server's process group is given after SIGTERM before SIGKILL, to release the device memory an engine holds; a stated floor, and a group whose engine takes longer raises it. health_s 5: the seconds one read of `/health` may take on loopback; a healthy engine answers at once, so a read that takes this long is read as not yet healthy.

### slurm.worker

hello_s 60: the seconds a started worker has to send its hello. It also bounds trying the interpreter of an env on the host its workers run on, which is a part of that start. The hello precedes the model load (the load follows `init`), so the bound is a cold interpreter start and the imports of the worker's stack, not a model's size; a stated floor, and a group on a cold shared file system raises it. exit_poll_s 1 (Phase 4 Task 4d-3, fix round 1): the real seconds between two looks at whether the worker process has exited, and one look's bound. pydra's lifeline shim keeps the worker's stdout open while any descendant lives, so without the look a worker that exits under a live descendant leaves its reply awaited until the call's timeout. A look reads only that pid's start time (`/proc/<pid>/stat` on Linux, one `ps -o lstart= -p` elsewhere) and compares it with the one read at the hello; a failed or slow read is unknown and looked at again, never taken for an exit. Measured on a 10-core macOS laptop at load average 1.7 (an upper bound): median 3.6 ms wall and 3.6 ms CPU per look, so one look a second is about 0.4 % of a core per worker; on Linux a look is one small file read. A site that wants an exit under a descendant noticed sooner lowers it, at that cost per second. stop_s 10: in senselab's own close and the provider close (not the pool's stop on a lost claim, an expired call or a drain, which uses pydra's own windows, R-338), the seconds a stopped worker has from its stop line (or, on a host fault, SIGTERM) to SIGKILL; pydra's own `TERM_TIMEOUT`, which with kill_s keeps a stop under Slurm's default KillWait of 30 s. kill_s 5: the seconds a group has to be gone after SIGKILL, which cannot be caught, so only a process in uninterruptible sleep reaches it. join_s 2: the seconds the exit watcher and the pipe readers share to stop once the group is gone; they only drain what is already in the pipes. A close therefore takes at most stop_s + kill_s + join_s + 1 s (pydra's reap of the leader): 18 s; a provider close adds settle_s: 48 s. settle_s 30: the seconds a provider close waits for a stopped worker's device memory to be listed free, pydra's own `gpu_settle_timeout`; a driver releases a dead process's memory within seconds, so it is a hang cap. Not measured on ORCD.

## test_slack

`packages/senselab-core/tests/data/test_slack.yaml`, layered over the fixture profile `packages/senselab-core/tests/data/profiles/cluster.yaml` by the execution tests. The fixture is a synthetic cluster profile (Slurm classes with typed GPU and service classes, group-trusted measures roots, env roots under a scratch link) that the tests need and the package does not ship; its values are invented, not derived: the Slurm classes of `slurm` plus typed GPU and service classes, group trust and a shared measures root, as the tests need them. The test profile helper (`test_profile` in `packages/conftest.py`) loads `SENSELAB_TEST_PROFILE` untouched when set; otherwise it loads the fixture and, when `SENSELAB_ENV_ROOT` is unset, overrides its env roots with a session temp directory (the process environment is never changed). The loader expands every variable at load and refuses an unset one (`layers.expand_document`), so the fixture names only variables with a fallback: its env roots fall back to `/nonexistent/senselab-test-envs`, a path no test writes, so a test that loads the fixture directly still loads; the group measures root is `${SENSELAB_MEASURES_ROOT:-}`, an optional item left out when the variable is unset; and its partitions are the literal invented names `cluster-cpu` and `cluster-gpu`. Model and GPU tests use `site_profile`, which skips unless `SENSELAB_TEST_PROFILE` names a site profile, so none builds a throwaway env.

The `slack` fixture of `packages/conftest.py` returns the requesting package's `tests/data/test_slack.yaml`.

### test_slack.substrate

commands.timeout_s 1: the time the hang test gives a fake `sbatch` that queues its job and never answers. The fake is one Python process that writes its job with a single rename before it waits, so every positive value leaves exactly one job: killed before the rename it queued nothing and the retry queues one; killed after, the lookup finds its job. The value only decides whether the test exercises the second case, which needs the interpreter to start and rename within it. Starting the interpreter with the fake's imports took a median 24 ms and at most 28 ms over 50 runs on a 10-core laptop at load average 4.6 (2026-11-07); 1 s is about 35 times the slowest, and the test takes about that long. The same timeout bounds the fake `squeue` and `scancel`, which are the same interpreter start with no wait, so the same measurement covers them; a timed-out call there raises `SlurmError` and fails the test, which is the signal that the margin was wrong.

### test_slack.pool

poll_s 10: the device-pinning test reads what its local worker processes wrote and fails after ten seconds. Each worker is one interpreter start and one file write, about 30 ms on a loaded laptop (the measurement in test_slack.substrate); 10 s is over 300 times it, so only a worker that never starts fails the bound. Not measured on CI runners.

### test_slack.tests

Values only tests read; the `slack` fixture leaves them out of the profile override and `slack_tests` returns them.

probe.fit_ops_ratio 25: the most the pooled-fit scaling test lets the slope fit's step count at 10^4 requests reach over its count at 10^3. The test counts the steps the code charges itself (`Work`): each merge level of an inversion count charges its n values, each merge of the final pair listing charges its run, and each pair listed and each tie-path value charges one. The count does not depend on the host. The fit bisects over the doubles, so the number of inversion counts depends on n only through the stop rule (at most n slopes left between the bounds). On the test's seeded data the counts are exact: 461,740 steps at n = 10^3 and 7,558,156 at n = 10^4, a ratio of 16.4 (2026-11-09). An n log n fit is about 13 and an n log² n fit about 18 (10·(log 10⁴ / log 10³)²); a quadratic inversion count or a stop rule that lists a constant fraction of the n(n−1)/2 slopes multiplies by 100. 25 is 1.5 times the measured ratio and a quarter of the quadratic one. Checked by mutation (2026-11-09): an O(n²) inversion count and a stop rule that lists a constant fraction of all slopes each make the test fail.

sizing.relative_tolerance 1.0e-9: the relative slack the sizing-invariants test allows its float comparisons (a cut's upper seconds plus the per-item cost against the quantum, a card's workers' budgets against the headroom of its memory). Those are sums of at most forty jobs' predictions (the test draws up to forty lengths) and one product, each rounding by one part in 10^16 at most; 10^-9 is seven orders above that accumulation, and 10^-9 of a 300 s quantum is 3·10^-7 s, orders below any excess the invariant is there to catch. Not measured.

lease_clock.poll_s 0.0005: the real seconds a test thread parked on an injected `ManualClock` waits between looks at its event. It sets no bound and asserts no time: the clock advances only when a test advances it, and this poll is how a parked thread notices. Small enough that a test of a few hundred lease steps finishes in well under a second; large enough that a parked thread does not spin a core. The hang guard that turns a never-released lease into a failure is `tier_bound`, not this value (testing.md, time in tests).

stop_test.hang_s 5: the real seconds after which a wait nobody ends fails in the stop-path test modules (`worker_stop_test`, `worker_lifecycle_contract_test`, which override the `hang_s` fixture with it) and the scaler-thread leak check. Every guard that fires is recorded on the clock and fails its test at teardown, whoever caught the error. It sets no outcome: the injected clock decides every grace, and this bound only turns a lost wake into a failure within seconds. The work it bounds is one interpreter start, a signal and a reap; a 25-run probe of that path never took more than 0.08 s (R-275), so 5 s is over 60 times it, and a lost wake costs seconds, not half of the logic tier's 900 s budget. Not measured on CI runners.

## pyproject.toml

The root `[tool.ruff.lint]` limits, which `packages/ruff.toml` extends. A site over one carries a `noqa` with its reason;
a script that needs a split carries a per-file ignore naming its register entry.

### tool.hatch.version

`hatch_version.py` gives the version (issue #770). Only `v2.*` tags are read, because the nearest tag of this history is 1.x's
`1.4.0-alpha.14`, which no other pattern of digits keeps out. A tag is `v` and the PEP 440 version as written, which
replaces H-R43's grammar (no `v`, or `X.Y.Z-alpha.N`).

A commit that is not on a tag adds its distance and id to the last tag's version, `2.0.0.dev1+5.g0123abcde`, or to
`2.0.0.dev0` when there is no tag. Such a version sorts after its tag and before the next tag of any kind, names the code
a tester ran, and is refused by PyPI, as is every version with a local segment. setuptools-scm's `guess-next-dev` cannot
serve: it stops with an error on the commit after a tag such as `v2.0.0.dev1`, and with it `uv sync`.

Siblings are pinned to the full version, commit included. A pin on a plain version, such as `==2.0.0.dev1`, also admits a
build of a later commit; no index can hold one, and `senselab_core` refuses at import a worker of another version. The
version enters no stored key: a result is keyed by declared code versions, an environment by the files of the worker, and
the wheel set of the context leaves out senselab's own distributions. With them in it, a tool that runs in the caller's
Python, such as `signal.resample`, computed again after every commit.

A commit can have two tags, a test build and the release made from it, and then the highest is its version. `git describe`
alone takes an annotated tag before a lightweight one, and GitHub's release page makes lightweight tags.

PyPI takes a version once and none with a local segment, so a merge that is uploaded is `2.0.0.devN`
(`scripts/next_test_build.py`, passed to setuptools-scm as its pretend version). N is one more than in the last tag
`v2.0.0.devN`. The tag is set after the tests, the build, and the install check, and before the first upload. A failed
build thus uses no number. An upload that stops halfway keeps its number, and a rerun finishes it: the commit has the tag,
so the number is the same, and the files are, because they repeat to the byte. If the tag came after the uploads, a run
that stopped halfway would leave a used number that no tag shows, and the next merge would build other files under it,
which PyPI refuses. A tag whose upload was never finished is a gap in the numbers, which harms nothing: senselab goes up
last and pins its parts. After a tag such as `v2.0.0a1`, `2.0.0.devN` would sort before the release, so the run stops
until the rule is changed.

Runs that upload wait for each other, and a newer run cancels a waiting one (GitHub's default). With `queue: max`, 12 runs
of 30 minutes waited on 2026-12-29: a merge would have reached PyPI six hours later, and the runs took the machines of the
pull requests. The newer build holds the change of the merge it replaced. The packages are compared with those of the last
tag, and not with the commit before the push, so a change whose run was replaced or failed, or whose pull request had the
label, goes up with the next merge that has no label, as on `alpha`.

If the newer merge has the label `skip-release`, the change it replaced waits as well. The plan could look at all merges
since the last tag and upload if one has no label, but it can only upload the newest commit, which holds the labeled
change too. The label would then no longer keep a change off PyPI. A replaced run never set a tag, so no number is lost or
given twice. A rerun of an old run counts as a new one: it replaces a waiting merge, and stops if a later build has its tag.

GitHub refuses a tag from a workflow's token when the commit holds a workflow file that is on no branch. The branch holds
the files of its last commit, so this can stop only a run during which a later merge changed a workflow file; then
nothing is uploaded, and the later run takes the number. GitHub starts no workflow for a tag that a workflow's token set.

No person approves an upload, by the owner's choice: whoever can merge into the branch can cause one. PyPI's trusted
publishing still needs one environment for each new package, limited to the branch.

### tool.ruff.lint.mccabe

max-complexity 10: McCabe's own recommended ceiling (McCabe 1976, IEEE Trans. Software Eng. SE-2(4), 308-320, doi:10.1109/TSE.1976.233837) and
ruff's default. The packages met it before it was enforced from the root, except the sites that carry a `noqa`.

### tool.ruff.lint.pylint

max-statements 50: the size budget's function limit of 100 lines at two lines a statement (engineering.md, size
budgets). max-branches 12, max-returns 6 and max-args 5: pylint's defaults, which the packages met before they were
enforced from the root, except the sites that carry a `noqa`.

## scripts/data/size_budget.yaml

### src_file_max_lines

A reviewer reads a module whole in one pass (P-32). The read tool returns 2000 lines at a time; 1200 leaves the reviewer's own notes and the module's test beside it inside one window. Derivation: engineering.md, size budgets.

### test_file_max_lines

A test file is read beside its subject, so it may exceed the source limit by one function limit: 1200 + 100. Derivation: engineering.md, size budgets.

### src_function_max_lines

ruff caps a function at 50 statements (PLR0915); at two lines a statement, for a wrapped call or a literal, that is 100 lines. Derivation: engineering.md, size budgets.

### test_function_max_lines

The same 100 as the source limit: a test function past it is a scenario that wants splitting. Derivation: engineering.md, size budgets.

### exempt

A function or file over its limit on purpose, each with its reason in the file: a literal table, or vendored code kept diffable (engineering.md, size budgets). Each exemption is re-read at each phase gate.

## scripts/data/fixture_budget.yaml

### file_max_bytes

docs.md, "Data policy: toy fixtures versus pulled data", budget (design call): at most 256 KB per file. KB is read as 1000 bytes. It applies to every tracked file under packages/, code included, since no source file of ours approaches it and a file that does is data.

### data_total_max_bytes

docs.md, same section and design call: at most 2 MB in total. MB is read as 1000 * 1000 bytes. It totals the data files, every file that is not .py, .pyi or .ipynb, because the policy budgets fixtures, and code is bounded by the per-file limit.

### exempt

The budget covers test fixtures. The env locks are package data, generated by scripts/lock_envs.py from pinned, hashed requirements; the vllm-server lock is 408 KB and cannot be made smaller without dropping pins. The code-version record is generated by scripts/record_code_versions.py and grows with every task, 259 KB at 147 tasks and backends; it is exempt by its exact path, so files beside it still count. The task API is generated by scripts/generate_task_api.py from the declarations and grows with every task in the same way, 257 KB at 71 tasks. These paths count against neither limit.

## scripts/data/license_policy.yaml

### on_missing

`raise`: a package with no license record fails the gate (P-23). `warn` is a relaxation, made only as a visible edit of the file.

### sets

permissive: OSI-approved licenses with no copyleft condition on the code that links or imports them: attribution and notice only. CC0-1.0 (a public-domain dedication) and 0BSD and Zlib appear because numpy's wheel lists them for vendored sources.

permissive-other: Notice-only licenses outside `permissive` that the locked env packages carry: MIT-CMU (pillow), CNRI-Python (regex, with Apache-2.0), the LLVM exception to Apache-2.0 (llvmlite, nvtx) and the Repoze BSD-derived license (supervisor). None carries a copyleft condition.

vendor-eula: NVIDIA's end-user agreements for the CUDA runtime libraries and the CUTLASS DSL, which a backend env installs at run time as dependencies of torch and vllm and which senselab never redistributes. Proprietary and not open source; named so only the env locks, never a shipped distribution, accept it.

runtime-exception: GPL-3.0-or-later with the GCC Runtime Library Exception, which lets code that is not GPL link the compiler's runtime libraries (libgfortran, libgcc_s) that numpy's Linux wheels bundle. The exception removes the copyleft condition for the program that uses them.

weak-copyleft-ok: File-level or library-level copyleft: changes to the licensed files, or to the library itself, are shared under the same license, and linking from other code is permitted. MPL-2.0 is file-level, LGPL is library-level (libsndfile, libquadmath).

copyleft-ok: Strong copyleft: the GPL and AGPL families. No shipped package may need these today; the set is named so a policy can opt in to it. Only the `env-lock/praat` entry allows it (2026-12-15), because praat-parselmouth is GPL-3.0-or-later. The env is isolated: a worker process imports it and no senselab distribution links it. A GPL or AGPL package in any other env's lock fails the `licenses` gate.

non-commercial-ok: Licenses that forbid commercial use. Not allowed for any shipped distribution; named so a policy can opt in.

research-license: Licenses that allow research and non-commercial use and require a commercial license for the rest. Today only `LicenseRef-audEERING-Research`, the audEERING Research License Agreement that the openSMILE core library (`libSMILEapi`) of the `opensmile` wheel carries in its `licenses/LICENSE`, though the package's trove classifier reads MIT. Only the `env-lock/opensmile` entry allows it. The license is in the env's records (`commercial_use: no`), so a run whose policy refuses `LicenseRef-audEERING-Research` is refused the `opensmile` backend at plan time; the owner decided on 2026-12-15 to ship it, flagged.

### distributions

The sets each 2.x distribution allows for its locked runtime dependencies, and `allow_bundled` for the native libraries its wheels bundle. senselab-worker, senselab-core and senselab allow the permissive sets and weak copyleft; the env locks also allow the vendor EULAs, which senselab never redistributes (P-23). A lock is checked as `env-lock/<name>` when that entry exists and as `env-lock` otherwise, so a license one env needs (`env-lock/praat`: the GPL; `env-lock/opensmile`: the audEERING research license) is allowed in that env's lock alone.

### aliases

Spellings of a license in a package's `License` field mapped to SPDX ids, as found in the locked packages; the field is used only when it is one line and parses as an expression of known ids or aliases.

### classifiers

Trove license classifiers mapped to SPDX ids, for packages whose metadata carries no expression.

### manual

Dated records for a package whose installed metadata names no license, or that is not installed on every platform; each names its source and how it was verified. A manual record is the fallback and never overrides metadata.

### overrides

A dated record that stands in place of the license a package's metadata declares, where the package's own license file says otherwise: `opensmile` 2.6.0 declares MIT in its trove classifier, and its wheel's `licenses/LICENSE` is the audEERING Research License Agreement, which grants non-commercial use only. The file is what binds a user, so it wins.

### bundled_libraries

The license of each native library a wheel bundles, found from the wheel's RECORD, keyed by the bundling package; each names its source and how it was verified. `opensmile`.`SMILEapi` is the openSMILE core, `LicenseRef-audEERING-Research`, from the wheel's licenses/LICENSE (opensmile 2.6.0); `audresample`.`audresample` is MIT (audresample 1.3.6 licenses/LICENSE), a dependency of opensmile.

### vendored

The third-party code vendored into a distribution's source tree, not installed as a package: pydra, Apache-2.0 in its `LICENSE`, shipped by senselab-core (whose `license-files` names that file). Its source record (`SOURCE.json`, written by `scripts/vendor_pydra.py`) names the commit; the `host` env record repeats the commit and license blob, so a refresh without a re-read of the license fails the gate.

## scripts/data/default_python.yaml

### default

The owner's ruling: senselab has a single default Python, the Google Colab default runtime Python. Colab runtime 2026.10 ships Python 3.13.18; the upgrade went live on 2026-08-25 (googlecolab/colabtools#6081). Source: https://research.google.com/colaboratory/runtime-version-faq.html (runtime 2026.10, Python 3.13.18).

## packages/senselab-core/src/senselab_core/runtime/data/store_policy.yaml

### world_readable

Store entries hold participant-derived outputs, and fetch blobs may hold participant recordings. Neither is shared outside the group that runs the analyses by default, so committed objects and the directories above them carry no world bits. A site that publishes a public store sets this to true; that adds read (and, on directories, search) for others and nothing else.

### quarantine_retention_s

Seven days. Quarantine holds only entries that failed a completed verification; nothing reads them, so the age bounds disk use, not correctness. One week lets someone inspect what was quarantined after a weekly batch before `collect` removes it.

### staging_stale_s

One day, as before this policy existed. A staging directory or download lives for one `put` or one transfer. A transfer of the largest dataset in a manifest is the longest of these; a day is above any single transfer we run, so an older staging entry belongs to a writer that crashed. Ages are judged against the storage's own clock, so clock skew between nodes does not shorten it.

### collect_interval_s

One hour. A collection makes and removes a probe directory to read the storage clock and lists quarantine/ and tmp/, which costs metadata round trips on NFS; running it on every put multiplied them by the put rate. What it removes is at least a day old (staging_stale_s) or a week old (quarantine_retention_s), so collecting hourly delays a removal by at most an hour against ages of a day or more.

### measures_file_bytes_max

4 MiB. The most one measures file a reader takes; a larger file is malformed (quarantined by its owner, skipped by anyone else), so a group member's oversized file cannot exhaust a coordinator's memory. The largest legitimate file is one probe's observations: at most one observation per request of the derived probe budget (`probe_items(config, pool.quantum_items)`, 613 jobs on slurm and 1006 on the table profile; a request holds at least one job) of under 0.5 KiB each (429 bytes serialised with a cuda `HardwareClass`), about 0.1 MB. The bound is that times forty, headroom for a larger derived budget, longer hardware strings and a later minor's added fields, still far below a size that matters to a process's memory.

## packages/senselab-core/src/senselab_core/runtime/launch.py

### OPT_OUTS

Read from the sources of the locked versions (2026-12-27). Each value is one the readers below take as "off".

| Variable | Read by | Where | What it stops |
|---|---|---|---|
| `HF_HUB_DISABLE_TELEMETRY` | `huggingface-hub` 0.23.5 to 2.8.0 | `constants.py` | usage calls; what `huggingface_hub` adds of torch and the agent to the user agent (`transformers` still gives torch's version and a random id of the process, read from a request); from 1.33.0 the daily request for `/api/agent-harnesses` (`utils/_detect_agent.py`), also made when the wanted file is cached |
| `HF_HUB_DISABLE_TELEMETRY` | `hf-xet` 1.7.0, 1.8.2 | `xet_runtime/src/utils/configuration_utils.rs` | a summary of each transfer to `/v1/telemetry`; 1.6.0 has no such code |
| `DO_NOT_TRACK` | the same two, and `vllm` 0.31.0 and 0.32.0 | as above; `vllm/envs.py` | the same reports, should a library stop reading its own variable; vLLM takes only `1` |
| `VLLM_NO_USAGE_STATS` | `vllm` 0.31.0, 0.32.0 | `vllm/envs.py`, `vllm/usage/usage_lib.py` | a report of the hardware and the engine's settings to `stats.vllm.ai` at the start, then one every 10 minutes; takes only `1` |
| `PYANNOTE_METRICS_ENABLED` | `pyannote.audio` 4.0.7 | `telemetry/metrics.py:156` | the spans below; on by default (`telemetry/config.yaml`). 3.3.0 has none |
| `OTEL_SDK_DISABLED` | `opentelemetry-sdk` 1.45.0 to 1.46.2 | `opentelemetry/sdk` | everything sent through OpenTelemetry, in six of the environments; for pyannote see below |
| `WANDB_ERROR_REPORTING` | `wandb` 0.30.0, in the `nemo` environment | `wandb/env.py:168` | reports of its own errors; on by default |
| `NO_ET` | `etelemetry` 0.3.1 | `client.py:65` | pydra's question whether a newer version exists; any value stops it |
| `DISABLE_SAFETENSORS_CONVERSION` | `transformers` 4.57.6 to 5.27.1 | `modeling_utils.py` | the requests below; 4.57.6 takes only `true` |

- **pyannote 4.0.7** sends spans to `https://otel.pyannote.ai/v1/traces`. Each holds its version and a random id of the
  process (`metrics.py:40`). A loaded model adds its origin (`:63`), and a loaded pipeline its origin and name
  (`:83-84`). Each run of a pipeline adds the recording's duration in seconds, read for the purpose (`:114`, `:130`), and
  the number of speakers and its bounds as asked for (`:131-133`). `core/pipeline.py:587` calls it on every run, also
  offline: `HF_HUB_OFFLINE` does not stop it. `PYANNOTE_METRICS_ENABLED=false` stops these spans. In 4.0.4,
  which 1.x locks, it does not stop the exporter, whose thread starts at import and sends OpenTelemetry's figures about itself to the
  same host about every 60 s (a traffic capture, #989); 4.0.7 has no such exporter. `OTEL_SDK_DISABLED=true` before the import
  stops both. Measured on 4.0.4 on ORCD (job 34781078), idle for 130 s with `PYANNOTE_METRICS_ENABLED=false`: a lookup of
  `otel.pyannote.ai`, and none with `OTEL_SDK_DISABLED=true` as well. So `HOLD_S` is long enough to see this timer. Measured on 4.0.7 on ORCD (job 34774522), idle for 130 s after the import: no
  contact, whatever the variables; after `track_model_init`, `otel.pyannote.ai`, and none with either variable. A worker has no OpenTelemetry of a user's to keep.
- **transformers**, loading weights by name from a repository with a `.bin` file and no safetensors, online, starts a thread
  that asks the Hub about the model and posts its name, whether it is private, and the token `from_pretrained` was given
  to `https://safetensors-convert.hf.space` (5.18.0, `safetensors_conversion.py:26-48`). senselab gives none there. Of the
  models of the catalog, `facebook/wav2vec2-base` and `superb/wav2vec2-base-superb-er` are such. This was read in the source,
  not seen on the wire. 4.57 ignores the variable when `use_safetensors=True` is passed; no backend passes it.
- They win over the user's own values: they are set last, and a backend that declares one is refused. An ambient
  `HF_HUB_DISABLE_TELEMETRY=0` would otherwise pass with the `hugging_face` family.
- They are not in the launch digest, as `ISOLATED` is not: they change what is reported, never what is computed.
- A pool worker loads the host backends in its own process, which pydra starts, so `worker_classes` sets the same variables
  on each class. The user's own process is left as it is: it loads no model, and its one request, for a model's commit
  (`revision.hub_commit`), is made with the hub client's session but not through `HfApi`, whose headers cost the request
  for the list of agents. No parameter of `HfApi` avoids that.
- `ultralytics`, which reports to Google Analytics and has no variable for that alone, is in no lock of 2.x (1.x uses it).
- pydra's version check is on by default in `Submitter`. Every `Submitter` senselab makes passes `telemetry=False`, also in the user's
  process. The two that do not are in the vendored copy: a pydra task called directly (`compose/base/task.py:256`), which no code of
  senselab does, and `worker_job` (`workers/pool/codec.py:245`), which nothing calls. `NO_ET` covers both in a worker.
- Not found to report: `gradio` (reports from its web apps, which only `qwen-asr`'s demo imports), `sentry-sdk` (started only by the
  FastAPI command line), NeMo's OneLogger (a training callback), OpenTelemetry (needs an endpoint). These were searched for
  known names of such settings and services in the 514 locked wheels that could be read. torch, TensorFlow, `opencv-contrib-python`,
  the NVIDIA wheels and a few packages without a wheel were not; of vLLM only the two files above were read.

## packages/senselab-core/src/senselab_core/runtime/data/launch_environment.yaml

### linker

Cluster CUDA, cuDNN and MPI libraries are found through the dynamic linker's search path, set by `module load`; without it a torch or vLLM import fails to load its shared objects. It selects which build of a library is loaded, not what a pinned library computes.

### tls

Sites behind an inspecting proxy install their own certificate authority; a model or data download without it fails verification. Trust roots change whether a connection opens, not the bytes a content-addressed fetch keeps.

### proxy

Compute nodes without direct egress reach the Hub only through the site proxy. Both spellings are read by different HTTP clients. A proxy changes the route, not the pinned bytes.

### hugging_face

The Hub cache location, token and offline switch. Every model load passes a commit, so these change where the weights are read from and whether they may be fetched, never which weights are loaded.

### gpu

The scheduler hands a job its devices as `CUDA_VISIBLE_DEVICES`; a worker that drops it sees every device or none. These select devices and CUDA behaviour (`CUDA_LAUNCH_BLOCKING`, `CUBLAS` workspace via `CUDA_`), which can change numerics, so they are recorded. They are not `measured`: which device a worker is given changes no cost, and the hardware class names the device (calibration-probe.md §3.1).

### threads

Slurm jobs set thread counts to their CPU allocation; without them BLAS oversubscribes the node. Thread counts can change the order of floating-point reductions, so they are recorded. The three counts (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`) also set per-item time, so they are `measured`: a measure unit holds them (calibration-probe.md §3.1). The family's other variables are not: they name paths (`OMP_TOOL_LIBRARIES`), CPU placements (`OMP_PLACES`) that would split a unit by slot, or diagnostics.

### locale

Text decoding of tool output and file names follows the locale. Results are computed on decoded values, not on locale-formatted text.

### process

The home directory holds caches and credentials, the temporary directory holds scratch files, and the path finds tools such as ffmpeg. None of them reaches a value a backend computes.

### never

These choose which interpreter, packages and startup code run, so a caller's own would shadow the locked env and make its recorded `env_lock` and `wheel_set` false. No family may pass them.

## packages/senselab-core/src/senselab_core/runtime/data/run/default@1.yaml

### thresholds

time_ns: One millisecond, in the nanoseconds every kernel time is held in. The ORCD runs behind the retired tolerance profiles found no difference in turn and segment times across repeat, batch, CPU and CUDA (diarize pyannote, jobs 27661203 and 27661204; speech_to_text transformers, 27661289 and 27661304; crisperwhisper, 27661305, 27661306 and 27661308). A boundary that moves by a millisecond or more is a different boundary.

probability: A confidence in [0, 1]. The largest CPU-against-CUDA difference measured in a segment confidence was 0.00385 (speech_to_text transformers, jobs 27661289 and 27661304) and 0.00079 (crisperwhisper, jobs 27661305, 27661306 and 27661308); 0.01 is above both and below any change a reader of a confidence acts on.

score: A span or annotation score. PII span scores did not differ across repeat and batch (pii_spans transformers, job 27661205; vllm, job 27661206), so the bound is float32 rounding: six significant digits.

embedding: Each component of an embedding vector or trial row. The largest CPU-against-CUDA difference measured in a speechbrain speaker embedding was 0.0858 (jobs 27663219 and 27663927, at 9d4a3304); repeat and batch differed by 0. 0.1 is the next written value above it.

samples: A signal sample. Resampled series did not differ across repeat and batch (signal.resample numpy-sinc, job 27663928). 1e-6 is about eight float32 steps at full scale (float32 epsilon is 1.19e-7).

value: Any other number a kernel type holds: a metric or annotation value, an uncertainty or a clock drift. Nothing was measured for these; the bound is agreement to six significant digits.

`<type>.frames` (`transcript@3`, `intervals@3`, `events@2`): not written here, so each takes comparison.yaml's `frames: 1`; the derivation is under that file's `### types`. An exact run config sets each to 0.

### identity

`policy` is `close`: each type that comparison.yaml gives a `close` field is keyed on its content at that precision, so a value recomputed on other hardware within its tolerance is reused. It became the default when the cross-hardware noise run (`benchmarks/identity/noise.py`, Task 4b-4 Step 3 at c44ba519a; GPU job 32720502 on one H100, CPU job 32720505 on a CPU node, one run each on a shared cluster) showed no type over its tolerance. Its digest-share column is what reuse gets: 1.000 for `intervals@2`, `metric@2` and `regular-group@3`, 0.875 for `transcript@3`, whose one differing transcript moved word edges by one 20 ms frame, and 0.000 for `embedding@1`, whose 192 components each risk a 0.1 bucket edge (largest difference 0.034). A difference within tolerance that crosses a bucket edge is a miss, never a wrong hit (owner ruling 2026-12-11). `bytes` stays one setting away. A user's own policies go under `identity.policies` and are chosen by name here; they are part of the run config's hash, so a run under another policy is another run.

## packages/senselab-core/src/senselab_core/runtime/data/identity_policies.yaml

### policies

`bytes` hashes every type exact and `close` quantises each type that comparison.yaml gives a `close` field, at the thresholds of the run config: a field's `atol` is the grid's `step` and its `rtol` the grid's `relative`, so a policy never states a tolerance the comparison does not. A field whose `atol` is 0 is kept exact: a grid needs a step, and keeping the field exact costs a miss and never a wrong hit. `absent@1` has no `close` field and is exact in both. `embedding@1`, `embedding-rows@1`, `embedding-groups@2`, `layer-embeddings@1`, `trials@1`, `recording@3`, `regular-recording@1`, `regular-group@3`, `accelerometry@1`, `reduced-embeddings@1` and `metric@2` are not listed under `close` and are exact: their values are in units the policy does not know, so one absolute step can be larger than a value it buckets (an MEG recording in tesla is about 1e-13, below the `samples` step of 1e-6, so every such recording would share one identity). The cost is a miss for a value recomputed on other hardware. `audio@5` stays quantised at the `samples` step: its full scale is 1 and a 16-bit step is 3.1e-5, thirty times the bucket. No type is listed `exact` under `close` for being bytewise stable across hardware: none has measured evidence of it yet, and a type is listed so when an ORCD run shows identical bytes on two platforms.

What a type is not made of is left out under every policy and is declared by the type (`Frozen.identity_ignore`), not by a policy: a recording's `identity` is a digest of its own bytes, so under `close` it would make equal samples differ by their rounding, and `anchor.*` is where the recording sits on a clock, which is no part of the samples (P-14). A policy cannot omit or change it. A grid with `relative` 0 is linear to 2**40 steps and relative above, so past 2**40 times `atol` (about 1.1e6 for the samples threshold) a bucket is wider than `atol`; no full-scale recording reaches it.

`recognizer-agreement@1` is not listed, so every policy hashes it exact: it has no `close` field of its own, only values nested in it that do. The cost is a miss, never a wrong hit.

A frame tolerance (`{close: frames, frames: n}` in comparison.yaml, or the run config's `thresholds.<type>.frames`)
becomes a `FrameGrid` of `n` frames, resolved per value to the `Grid` of step `n * time_step_ns` and `relative` 0;
`n = 0` keeps the times exact. A time is an integer, so it takes the integer
rule: buckets are centred on multiples of the step, two times in one bucket are less than the tolerance apart, and
no bucket is wider than it. The step is a field of the value, hashed exact, so two values on different grids never
share an identity.

`accelerometry@1` is not listed under `close`, so it is hashed exact. A `close` field takes the run config's `samples` threshold, `atol` 1e-6 at full scale, which is audio's: about eight float32 steps of a signal in [-1, 1]. Accelerometry is held in `g` or `m/s^2`, and a threshold in the value's own unit is a tenfold different physical tolerance between them (about 9.8 `m/s^2` per `g`); in `m/s^2` a float32 step is about 9.5e-7, so 1e-6 is one step and `close` collapses to exact. No evidence yet gives a physical tolerance for accelerometry: the public recording's samples are quantised at about 3.9 mg (steps of 0.0039 g between adjacent readings), a property of that sensor, and no cross-hardware run produces accelerometry. The type goes under `close` when a unit-aware tolerance (converting to one unit before bucketing, or a per-unit `atol` derived from a sensor's quantisation) is derived from such a run (R-346).

## packages/senselab-core/src/senselab_core/runtime/data/comparison.yaml

### types

A time a model produced on its frame grid compares within `frames: 1` of that grid's step (`time_step_ns`): the
spans of `transcript@3`, the columns of `intervals@3` and `events@2` (owner ruling of 2026-12-11). Task 4b-3's
cross-hardware run (Step 0 at d3bd637b4; GPU job 32635062, CPU job 32635064) found one of eight Whisper
transcripts whose word edges moved by 20 ms between an H100 and a CPU node: one Whisper frame, twenty times the 1 ms
`time_ns` bound. The model cannot place an edge finer than one frame, so a difference of one frame is the smallest
difference it can produce, and two frames is a different edge. `n = 1` admits that one-frame move in the comparison.
Identity does not absorb it: buckets are one frame wide, so two times exactly one frame apart always fall in two
buckets, and under `close` such a value is a miss for reuse, never a wrong hit. The owner accepted these misses on
2026-12-11 and chose `n = 1`; `n = 2` would make a one-frame move hit about half the time, at twice the tolerance.

`n` is a run-config threshold, `thresholds.<type>.frames`, defaulting to comparison.yaml's: it is in `config_hash`,
and an exact run config sets it to 0 (P2-95), so an exact comparison is exact. A comparison and a parity decision
record the frames each type was judged within.

The value columns of `intervals@3` (`values`) compare under the run config's `value` threshold, the one `events@2`'s `value` and `metric@2` read: a measurement of a span is a number of the same kind whichever type holds it. Their names and units compare exact, because a column renamed or re-united is another measurement.

`time_step_ns` is a resolution, not a lattice: a time need not be a multiple of it. CrisperWhisper (2.0.1,
`split_interword_gaps`, `max_gap_s=0.1`) moves both edges of every gap shorter than 100 ms to the gap's midpoint,
so an edge after a gap of an odd number of frames lies at `k * 20 ms + 10 ms`, exactly between two bucket centres,
and its forced alignment spaces words at any millisecond. pyannote's turn edges are frame middles, a fixed phase of
the step. No bucketing that assumes times are multiples of the step is used; such a time costs misses only. A time that is not on a model grid (a transcript's `extent`, an annotation span, a time
map) keeps `time_ns`.

The step a backend writes is read from its model, never written as a literal:

- **Whisper** (`transformers`, `crisperwhisper`): `chunk_length / max_source_positions`, the transformers ASR
  pipeline's own `time_precision`. At the pinned commits both models state `chunk_length: 30`
  (preprocessor_config.json) and `max_source_positions: 1500` (config.json), so the step is 20 ms. `transformers`
  reads both from the loaded pipeline, `crisperwhisper` from the pinned snapshot's two files; the stubs declare the
  same geometry (`whisper_frontend.CHUNK_LENGTH_S`, `MAX_SOURCE_POSITIONS`).
- **pyannote** (`pyannote`): the segmentation model's frame step, `receptive_field_size(2) - receptive_field_size(1)`
  samples at `hparams.sample_rate`, read from the loaded pipeline. The pinned
  `pyannote/speaker-diarization-community-1` ships its segmentation as a checkpoint with no config file; its SincNet
  front end strides 10, 3, 3 and 3 samples, so the step is 270 samples at 16 kHz, 16.875 ms. The stub declares
  that (`SEGMENTATION_STEP_SAMPLES`), and an env test checks it against the loaded model.

- **Transformers audio encoders** (`audio.embeddings`, `layer-embeddings@1`): the samples between frames,
  `math.prod(config.conv_stride)` for a wav2vec2-style model (5 · 2 · 2 · 2 · 2 · 2 · 2 = 320) and the extractor's
  `n_samples` over the config's `max_source_positions` for a model with a decoder (480 000 / 1500 = 320); the worker
  refuses a model whose step is not a whole number of samples. At 16 kHz that is 20 000 000 ns, exact. A frame is the
  cell `[j * step, (j + 1) * step)` of the item's clock, the last ending with the audio; a pooled result is one cell
  spanning the item. The `states` of `layer-embeddings@1` compare under the `embedding` threshold, as `embedding@1`
  does: a stack is that many embeddings of one model, and its layer indices and `space` compare exact.

No VAD, forced-alignment or event backend is shipped in 2.x yet; one that is states its model's step the same way.

`recognizer-agreement@1` compares only its format by a rule of its own; its measures compare as the `intervals@3` and its `estimate` as the `absent@1` they are.

`accelerometry@1` compares its samples `exact`, not under the run config's `samples` threshold: that threshold is audio's, in full-scale units, and means a different physical tolerance in `g` and in `m/s^2` (see identity_policies.yaml, R-346).

## benchmarks/data/equivalence.yaml

### backends

The table is a group's file, not package data (T24-6): the runtime reads none by default, and a caller passes the one it measured (`load_equivalence(path)`, `ResultStore(equivalence=)`). This copy is the development one. The lines `scripts/regenerate_equivalence.py` prints beside the table it writes, one per class: the verify evidence that joined its members.

pyannote.class-0: verify sampling: 2 agreements and 0 disagreements over 2 keys, runs p2cmd-27735059, thresholds 674c9fc33cbd23871f5e182c9fc244d562a2fbdff4b66d31d201cc5cc72045c7

transformers.class-0: verify sampling: 6 agreements and 0 disagreements over 6 keys, runs p2cmd-27735057, p2cmd-27735059, thresholds 674c9fc33cbd23871f5e182c9fc244d562a2fbdff4b66d31d201cc5cc72045c7

## benchmarks/data/parity_broadband.yaml

The broadband items the Step 8 parity adds at each source rate other than the held-out audio's own, so the anti-aliasing band of the resampler is exercised (the speech there has no content above 8 kHz).

### unit_prefix

The split unit of an item is the id up to its first `-`; the prefix with the least number that makes the harness's split put it in `heldout` (parity is held-out only).

### seed

Seed of `synth.noise`, so the clip is the same on every run and in both the 1.x and 2.x runs; 0 is `synth`'s own default.

### duration_s

Two seconds: long enough that the filter's start and end transients, about 4 ms at 16 kHz, are a small part of it, short enough for a 44.1 kHz pair to run in seconds.

### chirp_start_hz

50 Hz, the bottom of the speech fundamental range, so the sweep covers the whole band.

### chirp_stop_fraction

0.98 of the source Nyquist frequency: as near it as a linear sweep goes without aliasing in the source, reaching past the stop-band edge of the resampler's lower Nyquist for every target below the source rate.

## benchmarks/scale/budgets.yaml

### flat_ratio

1.25, still: one plus the largest spread of a per-item wall time between full runs of the same point under the same sizing, rounded up to a quarter. Spread is (max − min) / min per (task, backend, point) over the runs that hold its result file: d0c1203e (CPU ladder 28257809, fake stack 28257810, H100 28257811), e801bc6c (28262078, 28262079, 28262080) and 11e55ebd (28266570, 28266571, 28266572). The first two sized their pool by calibration rounds; 11e55ebd sized it from the packaged tables generated at e801bc6c, so for the packaged backends the third run is a change of sizing, not a repeat. The fake stack has no packaged table and was sized by calibration in all three: fake.echo~fake reads 0.02653, 0.02840 and 0.02673 s at 10² (7.06 %) and 0.01535, 0.01817 and 0.01565 s at 10⁴ (18.36 %). Between the two calibration-sized runs the packaged backends read at most 2.49 % at 10² (pii_spans~transformers; signal.resample 0.32 %, diarize 0.50 %, speaker_embeddings 0.42 %, speech_to_text~crisperwhisper 0.07 %) and 1.32 % at 10⁴ (signal.resample). The largest, fake.echo~fake at 10⁴ (18.36 %), rounds up to 25 %. Excluded: speech_to_text~transformers and pii_spans~vllm at d0c1203e (files lost to the result-name collision, fixed at e801bc6c); the one-item points, which carry a worker's start; the `long` point (R-225). Under the table sizing of 11e55ebd, signal.resample ran faster (0.0138 against 0.0175 s at 10⁴) and two GPU entries slower (speech_to_text~crisperwhisper 2.141 against 1.365 s, speaker_embeddings~speechbrain 0.150 against 0.104 s at 10²): a change of batch, registered as R-226, not spread. Peak-memory flatness stays over the ratio in all three runs (signal.resample 1.487, 1.662, 1.442; fake.echo 2.864, 2.896, 2.952): R-224's growth with plan size. The files and bytes ratios agree between runs to three places but for signal.resample files at 11e55ebd (0.151 against 0.156), where the table's quantum changed the item count. The regression band measured from repeated idle-node runs replaces this ratio once the nightly ladder repeats a point.

### synthetic tree

The `signal.resample` ceilings are measured on `bids_tree.synthetic` at seed 0: 16 kHz triangle tones, lengths drawn in samples between 1 and 4 s without replacement (48 001 lengths, so every tone's content is its own; R-232) and periods of 16 to 400 samples, pinned by the digest of `synthetic(root, 3, 0)`, `d9fabd59a9907c1ffd7afea617a5327ba9deb56d5be2947e7a80d49a9e63ebb9` (`TREE_DIGEST`, Task 20i); ceilings measured on the earlier tree (1 540 distinct tones) are not of 10⁴ items.

### regression_band

Empty: no module has repeated idle-node runs under one sizing yet; each is set from the spread of repeated runs once the per-PR ladder runs.

### per_item

Basis (Task 20R-8): the wall seconds per item are `per_item_s`, the throughput wall per production job, which `scale-result@2.0` computes as the production span (first production claim to last production commit, both on the workers' clock from the items' samples) over its production jobs. It is the quantity the ceilings below were measured as (wall across all workers per job), with the idle time between items in it; `worker_s_per_item`, worker seconds per job, is a separate figure that no ceiling reads. A ladder re-derives a ceiling it re-measures.

Per suite entry label, the per-item ceilings: wall seconds, peak memory bytes, files and bytes written per item, each a measured value times 1.25 (flat_ratio's spread), rounded up to three significant figures (Task 20k). The ladder judges each ceiling at the basis it was set from and names it on the line (`flatness`).

- CPU and fake entries, from their 10⁴ point at a9fc9adc (jobs 28300055, 28300056): the wall seconds per item after calibration, the peak memory, files and bytes written per item. The 10² point's per-item seconds carry the pool worker's idle poll (R-233) and are not a basis. signal.resample~numpy-sinc 0.04151 s, 410 476 544 B, 3.10, 84 864 -> 0.0519, 514 000 000, 3.88, 107 000; fake.echo~fake 0.01190 s, 287 432 704 B, 2.17, 3 681 -> 0.0149, 360 000 000, 2.72, 4 610.
- GPU entries, from their 10² point at b7c25c4c (job 28305384, H100): the wall seconds are the calibration's second-round median in the regime it chose (`calibration_per_item_s`), since its round took every new item at 10² (four one-job items and three pairs of two 16-job items), or all but 24 (pii_spans transformers, pairs of 12), and the other items after it are retries of failed documents; the other three are the 10² point's. speech_to_text~transformers 0.1967 s, 2 691 407 872 B, 2.83, 5 640 -> 0.246, 3 370 000 000, 3.54, 7 050; crisperwhisper 1.1079 s, 372 764 672 B, 2.83, 5 958 -> 1.39, 466 000 000, 3.54, 7 450; speaker_embeddings~speechbrain 0.03286 s, 376 365 056 B, 3.83, 6 468 -> 0.0411, 471 000 000, 4.79, 8 090; diarize~pyannote 0.04479 s, 380 145 664 B, 5.83, 6 284 -> 0.056, 476 000 000, 7.29, 7 860; pii_spans~transformers 9.791 s, 422 572 032 B, 6.84, 11 627 -> 12.3, 529 000 000, 8.55, 14 600; pii_spans~vllm 2.893 s, 401 915 904 B, 6.76, 12 488 -> 3.62, 503 000 000, 8.45, 15 700.

Flatness at these results: per-item seconds at 10⁴ over 10² read 0.118 (resample) and 0.037 (fake), not a flatness figure while the 10² point carries the poll wait (R-233); peak memory reads 1.73 and 2.80, above flat_ratio, as in every ladder since e801bc6c (fake 2.80 to 2.95; R-235); files and bytes per item read 0.83 to 0.98. Every ceiling holds at its basis. The CPU peak-memory ceilings, set at 10⁴, carry R-235's growth (fake 2.80 times its 10² figure) and are derived again once R-235 is fixed.

## Measured resources

There is no `packages/senselab/src/senselab/data/resources` directory: senselab ships no measured rows (§3.7 of `calibration-probe.md`, owner ruling 2026-11-09). A measure is read only on a unit's whole identity, so a row shipped with the package answered for one configuration and every other machine probed anyway. A group that wants its resource measured runs the scale ladder on it with `--measures-root` naming a shared measures root and lists that root in its profile's `calibration.measures_roots`; the root is ordinary measures data, not config, and carries no derivation section. The seven `@1.0` tables written at Task 20k and the `@2.0` format that replaced them are deleted.

## benchmarks/scale/suites/table.yaml

Also `benchmarks/scale/suites/gpu-table.yaml`, whose `calibration` and `point_wall_s` are these, over the Phase 2 backends at 10³ items, the point at which the table profile's memory batch and second batch size are measured (R-237, R-221). `suites/ladder.yaml` and `suites/gpu.yaml` carry no table profile: they are the flatness ladders, whose points keep production items.

### calibration

The suite's table profile; it overrides `length_strata` and `batched_sizes` and no seconds key. `length_strata` 3: the run-time probe fits a line through two strata, so a third tests its linearity in length (§11). `batched_sizes` 2: the batched phase measures two batch sizes (R-237), so the chosen batch rests on a measured pair. The job budget follows from these, `batched_sizes` 2 and the profile's `warmup_requests` 1, `min_requests` 3, `single_item_jobs` 2 and `pool.quantum_items` 100: J = 100 + 10, so 1 + 3·3·(1 + 110) + 3·2 = 1006. A test pins the arithmetic.

### point_wall_s

900 *provisional*: the seconds of warm probe work a point's probe may take, `Probe.plan`'s seconds budget in place of the profile's `probe_s` (`load_share × target_wall_s` = 90). The table probe runs up to 923 jobs at two batch sizes over three strata, which 90 s would end early; 900 is half of `sizing.target_wall_s` (1800), the most of a worker's target wall one unit's probe should take. Task 20R-10 replaces it with the maximum measured warm probe seconds over the ORCD ladder's points.

## packages/senselab/src/senselab/data/env_locks/inputs.yaml

### quarantine

PyPI withdrew lightning 2.6.2 and 2.6.3 as malicious; a resolution must never pick them, whichever package pulls lightning in. The constraints are part of every lock's digest, so changing them stales every lock.

### base_requirements

The worker runtime (senselab_worker.codec and every backend's arrays) imports numpy, and the worker overlay adds no distribution, so the lock must provide it whether or not the backend requires it.

### envs

Each backend env's Python, requirements, upload cutoff (`exclude_newer`) and optional CUDA ceiling (`max_cuda`). The requirements are the backend's own; `exclude_newer` pins the resolution so a relock reproduces it; vllm-server caps CUDA at 13.0, the newest index its wheel supports. `praat` and `opensmile` (2026-12-15) bound their one library to the major series that resolved at the cutoff (praat-parselmouth 0.4.7, opensmile 2.6.0); `opensmile` needs no torch, and `praat` gained torchfcpe (2026-12-16, below). Every field enters the lock digest.

## packages/senselab/src/senselab/data/env_grouping.yaml

### groups

Which backend envs share one env and one lock (P-24, owner decision 3). An env in no group is its own group, so the empty list is one env per backend; no pair has been adopted yet, because adoption needs the resolution report of `scripts/env_grouping.py` (network, run on ORCD) and a group is added only where it shows the union resolves. A group's lock is compiled from the union of its members' requirements at the latest member's upload cutoff, and members must share one Python and one CUDA ceiling. A group's name names its lock and may not be another group's member.

## packages/senselab/src/senselab/signal/data/resample.yaml

`signal.resample`@3 reproduces 1.x `resample_audios` as 1.x PR #660 (`87401965`) computes it: torchaudio's `kaiser_best` resampling in float64, output float32. The owner ruled the kernel on 2026-12-01 after the Task 1b Step 8 parity run (job 31045362) found the @2 Kaiser design (A = 80 dB, 10 % transition) 3e-3 away on speech, far beyond the `samples` bound of 1e-6, and ruled float64 after the review found the float32 run of `c4bb902b` 3e-6 to 1e-5 away from the kernel at 44.1, 22.05 and 11.025 kHz (float32 kernel evaluation, a difference between CPU vendors that #660 measured). The kernel's three parameters are torchaudio's constants as 1.x passes them (`RESAMPLE_KAISER_PARAMS`). The output differs from @2, so the task and backend are version 3 and a result keyed under 2 is not reused; the output dtype is float32 whatever the input's.

### lowpass_filter_width

`lowpass_filter_width` of `kaiser_best`: the kernel is the sinc truncated at 64 zero crossings of the cutoff on each side, and zero beyond.

### rolloff

`rolloff` of `kaiser_best`, 0.9475937167399596: the cutoff as a fraction of the lower of the two Nyquist frequencies. The value is torchaudio's, not fitted here.

### beta

`beta` of `kaiser_best`, 14.769656459379492: the Kaiser window's shape. Kaiser's formula A = 8.7 + beta / 0.1102 puts its stop-band level near 143 dB.

### passband_edge_fraction

The fraction of the lower Nyquist frequency up to which the ripple bound is stated, the widest on a grid whose worst deviation from unit gain is below one 16-bit step at full scale, 20 * log10(1 + 2^-15) = 2.65e-4 dB: a gain error under the step is not representable in a 16-bit output. Measured on the FFT (2^22 points) of the taps of every pair of 8000, 11025, 16000, 22050, 32000, 44100 and 48000 Hz and of ratios 2, 3, 5 and 8 each way from 8000 and 22050 Hz, the worst deviation is 5.0e-7 dB up to 0.85, 5.7e-7 up to 0.87, 1.19e-5 up to 0.88, 1.6e-3 up to 0.89, 6.8e-3 up to 0.895 and 0.0223 up to 0.90. 0.88 is the widest below the step.

### passband_ripple_db

The worst deviation from unit gain over those pairs up to `passband_edge_fraction`, 1.19e-5 dB, rounded up to 2.0e-05 (a headroom of 68 %).

### stopband_attenuation_db

The least attenuation, over the same pairs, of the taps above 2 - `passband_edge_fraction` of the lower Nyquist frequency, where a component aliases into the pass band: 149.34 dB, rounded down to 149. The bound does not hold below that frequency: the transition band straddles the Nyquist frequency, and the gain at the FFT bin nearest it is at worst 61.8 dB below the pass band over the same pairs, so a component at Nyquist is not claimed to be rejected.

### filter_cache_entries

The filters one process keeps designed, one per ratio, the least recently used going first. 42 is the number of ordered pairs of the seven standard rates 8000, 11025, 16000, 22050, 32000, 44100 and 48000 Hz, so a worker resampling between any of them designs each filter once. One filter is `2 * int(64 * max(up, down) / 0.9476) + 1` float64 taps: at most 1.32 MiB over those pairs (32000 to 11025 Hz), 56 MiB for all 42; a ratio of two coprime rates near 48 kHz is about 50 MiB, and the bound is a count, not bytes, so a run that feeds many such ratios holds at most 42 of them.

### max_block_elements

The most (channels x outputs x taps) values one gather holds at once, 2**22 float64 values (32 MiB): a memory bound that changes no output.

## packages/senselab/src/senselab/signal/data/filter.yaml

### default_order

The order of a call that gives none. 4 is the usual Butterworth order for physiological and audio signals: with the forward and backward pass of `sosfiltfilt` its effective roll-off is 48 dB per octave and it stays well conditioned in second-order sections. The notch is 2 because its stop band is narrow (`notch_half_width`) and a higher order widens the transition on either side of the line. `detrend` is the polynomial degree: 1 removes an offset and a drift and leaves everything faster than the recording length. A design default, not a fit to any recording.

### notch_half_width

The notch stops `f0 * (1 +- notch_half_width)`. Mains frequency stays within 1 % of nominal in normal operation (EN 50160: 49.5 to 50.5 Hz for 99.5 % of a year), so 0.02 covers the line and its drift with a factor 2 of margin and leaves 20 Hz and 100 Hz untouched at a 50 Hz line (gain 1 to better than 1e-6). A design choice, not a fit.

## packages/senselab/src/senselab/signal/data/spectrum.yaml

One entry per channel type; `signal.spectrum` refuses a type with none. A window shorter than `frame_s` is one transform of its own length, so its bins are coarser; `band_power` is a one-sided density, so its level does not depend on that length. A band whose top edge is above Nyquist is refused, not truncated: `audio`'s `high` band needs a rate of 16 kHz or more, and `accel`'s `tremor` band one of 24 Hz or more; a call at another rate passes `bands`. Every value is a convention carried from 1.x or a design choice, not a fit to any recording.

### audio

`frame_s` 0.02 and `hop_s` 0.005: the narrowband geometry of 1.x's `band_profile` (20 ms window, 5 ms hop), which resolves harmonics (50 Hz bins at 16 kHz) and averages enough frames for a stable mean power. `remove_mean` false: 1.x did not remove it and a DC offset in audio is a recording property the low band should show. `rolloff_quantile` 0.95: conventional, as in 1.x. `ltas_low_hz` 50 and `ltas_bands` 24: 1.x's `band_profile` settings; below 50 Hz is rumble, not content, and 24 is a size, not a threshold. `bands`: `low` 50 to 500 Hz holds the fundamental and first-formant region of speech, `mid` 500 to 2000 Hz the first and second formants, `high` 2000 to 8000 Hz fricatives and bursts. Conventional speech-acoustics ranges, not fitted. `gammatone`: 40 ERB-spaced channels from 80 to 7800 Hz with a 5 ms hop, the conventional auditory filterbank settings of 1.x.

### accel

`frame_s` 2.0 and `hop_s` 0.5: a 2 s transform has 0.5 Hz bins, fine enough to separate a 4 Hz tremor from a 3 Hz gait harmonic; a 0.5 s hop overlaps the Hann frames by 75 %. `remove_mean` true: gravity is a constant 1 g on one axis, which is a posture and not a movement frequency, and it would otherwise hold most of that axis' energy and set its roll-off at about 1 Hz. `rolloff_quantile` 0.95: as for audio. `ltas_low_hz` 0.5 and `ltas_bands` 8: log-spaced bands from the lowest frequency a 2 s frame resolves to Nyquist, 8 being a size. `bands`: `locomotion` 0.5 to 3 Hz holds the step and stride rate of walking and running (about 1 to 3 Hz); `tremor` 4 to 12 Hz holds Parkinsonian rest tremor (4 to 6 Hz) and essential tremor (4 to 12 Hz). Conventional movement-science ranges, not fitted.

## packages/senselab/src/senselab/signal/data/qc.yaml

One entry per channel type; `signal.qc` refuses a type with none. Every value is a convention carried from 1.x or a design choice, not a fit to any recording, and `signal.qc` gives numbers and intervals, so none of them is a pass mark. `units` is the unit `range` and `clip.minimum_extreme` are written in; a call can set `valid_range` (in the channels' units), `gap_min_s` and `flatline_min_s` for its sensor; a channel in another unit of the same family is converted by `signal/data/units.yaml`.

### audio

`range` -1 to 1 in `FS`: decoded float audio lies within full scale, so a sample beyond it is outside the format, not loud. `at_range_tolerance` 2^-15: one int16 step, the tolerance ClipDaT already uses for full scale. int16 audio decodes its positive rail to 32767/32768, 3.1e-5 under 1.0, so half a float32 step at 1.0 (3e-8) misses it: a hard-clipped file read 0 at the range, or only the negative rail's share when that is -32768/32768. A type without one takes half a float32 step at the bound, the spacing of the floats about it. `clip.minimum_extreme` 1e-4, `clip.near_threshold` 0.995 and `clip.leniency_samples` 3: 1.x's `clipping.*` (ClipDaT, Hansen, Stauffer and Xia, Speech Communication 134 (2021) 20-31, section 3); the paper's own two constants are 0.995 and 3, and 1e-4 is 1.x's guard against a file whose extreme is at or near zero, where 99.5 % of the extreme excludes almost nothing. `gap_min_s` 0.01: 1.x's `disruptions.min_dropout_ms` (10 ms), conventional: a run of exact zeros shorter than that is a zero crossing or a quiet passage of a coarsely quantised file. `flatline_min_s` 0.02: twice the gap minimum, 320 identical non-zero samples at 16 kHz, longer than a period of the lowest speech fundamental (50 Hz) so no waveform holds one value that long; a design choice. `discontinuity_local_factor` 10 and `discontinuity_window_s` 0.02: 1.x's `disruptions.discontinuity_local_factor` and `discontinuity_window_ms`, from `specs/20260817-triage-workflow-dag/benchmarks/disruptions.md`: a step 10 times the larger deviation of the 20 ms either side. `snr_frame_s` 0.02: the audio transform length of `spectrum.yaml`, one frame of the speech analysis. `snr_noise_percentile` 10: 1.x's spectral-gating percentile of `qc_spectral_gating_snr`, the quiet tail of the frame powers. `line_half_width_hz` 1: mains frequency stays within 0.5 Hz of nominal for 99.5 % of a year (EN 50160), and a 1 s window has 1 Hz bins, so the band holds the line and its drift; a window shorter than 1 s has coarser bins and the band may hold one bin or none. `silence_threshold` 0.01 FS, -40 dBFS: 1.x's `qc_proportion_silent` default, the level below which a sample counts as silent. `spectral_frame_s` 0.128 and `spectral_hop_s` 0.032: 1.x's frame length 2048 and hop 512 samples at 16 kHz. `entropy_bins` 256: 1.x's `qc_shannon_entropy_amplitude` default, the number of bins over the window's range.

### accel

`range` -16 to 16 in `g`: the widest of the selectable ranges (2, 4, 8 and 16 g) of the motion sensors worn on a body, so a sensor of a smaller range sets `valid_range`; a reading beyond it is a sensor fault, not a movement. No `clip` entry: ClipDaT takes a sample within 0.995 of the extreme as part of the clip, which is relative to zero, so on an axis holding 1 g every sample at the gravity level counts and a quantised sensor at rest reads 95 % clipped. The method is unmeasured off audio, so `clipped_fraction` is refused on `accel` and `out_of_range_fraction` is its ceiling measure. `gap_min_s` 0.5 and `flatline_min_s` 1.0: 50 and 100 samples at 100 Hz; a worn sensor reports gravity and noise, so exact zeros for half a second are a dropped stream and one repeated value for a second a stuck one; a design choice. `discontinuity_local_factor` 10: as for `audio`. `discontinuity_window_s` 0.5: the accelerometry hop of `spectrum.yaml`, the shortest stretch of movement that has a variation. `snr_frame_s` 1: half the 2 s accelerometry transform, so a window of a few seconds has several frames. `snr_noise_percentile` 10: as for `audio`. `line_half_width_hz` 1: as for `audio`; a mains line is at 50 or 60 Hz, which needs a rate above 102 Hz to measure. No `silence_threshold`: silence is a sound level in FS, and an accelerometer at rest reports gravity, not silence. `spectral_frame_s` 2.0 and `spectral_hop_s` 0.5: the accelerometry frame and hop of `spectrum.yaml`. `entropy_bins` 256: as for `audio`.

## packages/senselab/src/senselab/signal/data/synchronize.yaml

### min_correlation

0.5: the normalised correlation a window's best lag must reach to count as evidence of a lag. A window of matching signal reads near 1 at its true lag; windows of unrelated band-limited signal read 0.08 to 0.13 at their best lag over a search range of a second (600 s of noise at 100 Hz, 30 s windows), so a lag beyond the search range, which matches nowhere in it, reads far under the floor. 0.5 is a correlation of two signals with equal power in the match and the noise, a factor of four above what chance gave and half the way to a perfect match. A design choice, not a fit to any recording; a recording whose two sensors share less than that is not synchronisable by correlation.

### max_sidelobe_ratio

0.4: a window's lag is taken only when the lags at or above this share of a correlation peak are one stretch, the peak's own main lobe, in two correlations. In the cross-correlation of the window with the other series over the search range, a signal that repeats itself with a period inside the range has an alias one period from the best that reads 0.9 or more of the peak, so the lag is known only to a period. In the reference window's own autocorrelation, over lags to half the window, a second stretch means the signal repeats at a period beyond the search range (a 0.6 Hz tone at a search of 1 s, breathing at 0.25 Hz) or holds a delayed copy of itself (a signal and its echo read 0.5 at the echo's delay, so the ratio must be under it), and a lag past the search range then has an alias inside it that is unique there and correlates near 1. Correlation cannot resolve a lag known only modulo a repeat, in range or not, so the window is left out. Windows of broadband signal have sidelobes of 0.08 to 0.13 in the cross-correlation against a peak near 1 (600 s of noise at 100 Hz, 1 s of search) and about 0.05 in the autocorrelation of a 30 s window, so 0.4 is three times what chance gave and four-fifths of the way to the echo of equal gain. One number and no separate minimum separation: the main lobe is as wide as the signal's bandwidth makes it, so it is read from the correlation itself, where a fixed separation would split a lowpass signal's wide lobe or merge a wideband one's neighbours. The check sees repeats up to half a window (`window_s / 2`); a repeat longer than that is not seen. A design choice, not a fit to any recording.

## packages/senselab/src/senselab/signal/data/peak_profiles/ecg_rpeak.yaml

One profile of `signal.detect_peaks`, the R wave of an electrocardiogram. Every value is a convention, not a fit to any recording, and a param of the task can replace it. The prominence is not here: it is in the units of the recording (mV, a count, a gain) and depends on the sensor and the person, so no packaged number holds, and the task requires it as a param (#959).

### channel_type

`ecg`: the channel type the profile reads; a series of another type is refused.

### band

5 to 15 Hz: the pass band Pan and Tompkins chose to keep the energy of the QRS complex and drop the P and T waves and baseline wander (IEEE Trans. Biomed. Eng. 32 (1985) 230-236). The detector applies it as `signal.filter`'s zero-phase bandpass, so the peak stays at its sample.

### wlen_s

1.0, five refractory periods: the window, centred on a peak, in which its prominence is measured. It holds several beats (a resting R-R interval is 3 to 5 refractory periods), so a base is the trough between beats and not a distant one, and a prominence is local, so a block of the series computes the one the whole series would. A design choice.

### refractory_s

0.2: the ventricular refractory period, the dead time Pan and Tompkins also use; two R waves are never nearer.

### max_rate_hz

200 beats a minute, 10/3 Hz: the highest sustained heart rate of all but the youngest healthy adults (about 220 less the age in years). A series with more peaks a second on average keeps the most prominent, so a noisy stretch cannot read as a tachycardia; for a recording of a younger subject or a bird, give `max_rate_hz`.

## packages/senselab/src/senselab/signal/data/peak_profiles/accel_step.yaml

One profile of `signal.detect_peaks`, the steps of walking and running in the magnitude of a body-worn accelerometer. The values are as for `ecg_rpeak.yaml`.

### channel_type

`accel`: the channel type the profile reads; take the magnitude of three axes with `signal.channels` first.

### band

0.5 to 3 Hz: `signal/data/spectrum.yaml`'s accelerometry `locomotion` band, which holds the step and stride rate of walking and running (about 1 to 3 Hz) and drops gravity and the slow posture changes.

### wlen_s

1.25, five refractory periods: the window in which a step's prominence is measured, as for `ecg_rpeak.yaml`; at 1.8 steps a second it holds two steps either side. A design choice.

### refractory_s

0.25: no step follows another within a quarter of a second, a cadence of 4 steps a second, above any sustained run; a design choice.

### max_rate_hz

3.5 steps a second, 210 a minute: above the cadence of a fast run (about 3 steps a second) and below the point where a stride is no longer a step; a design choice, not a fit.

## packages/senselab/src/senselab/signal/data/units.yaml

### families

Each unit's size in its family's base unit. Standard gravity, 1 g = 9.80665 m/s^2, is exact by the definition of the unit (CGPM 1901, ISO 80000-3). Only acceleration is listed because it is the only dimension a typed recording (`Accelerometry`) holds in units other than full scale; a family is added with the recording type or task that first reads it.

## packages/senselab/src/senselab/metrics/data/detection.yaml

### tiou_thresholds

The thresholds an average precision without a given temporal IoU averages over: 0.3 to 0.7 in steps of 0.1, the set the ActivityNet and OpenTAD convention reports and the one `TIOUS` carries in the 1.x module at #636's head (`video/tasks/event_localization/metrics.py`). It is a convention, not a fit to any recording.

### default_tiou

The temporal IoU at which precision, recall and F1 count a detection as a match when a call gives none: 0.5, the middle of `tiou_thresholds` and the single threshold ActivityNet-style localisation reports as `mAP@0.5`. It is a convention, not a fit; a call states the threshold it means.

### event_tolerance_frames

How many frames of the reference's `time_step_ns` two events may be apart and still match when a call gives none: 1, the slack `runtime/data/comparison.yaml` grants a model's event times (`time_ns: {close: frames, frames: 1}`). 1.x's `event_prf` has no default (`tol_s` is required); a call states the tolerance it means.

## packages/senselab/src/senselab/metrics/data/boxes.yaml

### min_overlap

0.5, the overlap at which PASCAL VOC and MOTChallenge count a box as found, and the first of COCO's ten. It is a convention, not a fit; a call states the overlap it means.

### tolerance_s

0.005 s, so that a labeled frame and the tool's reading of it are one although their times were rounded differently: a container that counts in milliseconds is off by up to 0.5 ms, and labels written in hundredths of a second by up to 5 ms. It is less than half the time between two frames at up to 100 frames a second, so the neighbor is never taken.

## packages/senselab/src/senselab/metrics/data/poses.yaml

### min_oks

0.5, the first of the ten likenesses at which COCO counts a pose as found. It is a convention, not a fit; a call states the one it means.

### min_oks_to_match

Without a bound, any pose to spare is given to a person whom the tool missed, however far off it is, and the miss is not counted. The bound was read off the stored poses of six tools for the 6,352 labeled people of COCO val2017, each made in the box of one person, so that whose it is is known. Left: the share of people whose own pose is alike by less than the bound, and so is lost. Right: the share of people in pictures with others who, if their own pose is taken away, get one of somebody else.

| Tool | Lost at 1e-6 | 0.05 | 0.1 | 0.2 | Somebody else's at 1e-6 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|---|---|---|
| RTMW | 0.005 | 0.014 | 0.016 | 0.021 | 0.600 | 0.164 | 0.105 | 0.056 |
| ViTPose | 0.004 | 0.012 | 0.014 | 0.023 | 0.597 | 0.162 | 0.101 | 0.056 |
| HRNet | 0.004 | 0.014 | 0.017 | 0.025 | 0.599 | 0.167 | 0.104 | 0.060 |
| Keypoint R-CNN | 0.007 | 0.018 | 0.023 | 0.031 | 0.615 | 0.192 | 0.131 | 0.070 |
| MoveNet | 0.038 | 0.096 | 0.113 | 0.143 | 0.611 | 0.255 | 0.190 | 0.125 |
| MediaPipe | 0.048 | 0.178 | 0.216 | 0.278 | 0.590 | 0.173 | 0.125 | 0.087 |

A bound near 0 stops only poses that are far off. At 0.1 few right poses of the better tools are lost, and most of the misses are counted. The bad poses of the weaker ones count as none, which changes `oks` by less than 0.1 for each such person. Not checked on videos, or on small children.

### spread

COCO's constants for its 17 points (`kpt_oks_sigmas` of `pycocotools`): the standard deviation of the places that several people gave the same point, as a share of the root of the person's area. COCO judges a distance by twice the constant. The factor 8 in the task's formula has that in it, so the numbers here are those of `pycocotools`.

## packages/senselab/src/senselab/metrics/data/asr_agreement.yaml

Both values are inherited from 1.x (`src/senselab/audio/tasks/speech_to_text_evaluation/data/accuracy_calibration.yaml` at `156acfc2a3befcca4d38fb44d240e61bd89c0ca5`; derived in `specs/20261017-104000-asr-apple-silicon/design.md` section 5, commit `31b5e8f1a8c0bb83b457424961bc1324ecdd3a06`). **Neither is fitted, or checked, on a transcript of a 2.x backend.**

The rest of that 1.x file, a linear map from these measures to an error rate, is not packaged. It was fitted on two recognisers as 1.x ran them, the task cannot read which call produced a transcript, and no 2.x backend is established to run as they did. `metrics.asr_agreement` therefore predicts no error rate. Restoring it needs #850 (a port that declares a read of its producing call's provenance), #849 (workers record their real precision) and #832 (the refit).

The task holds both transcripts whole, so its memory grows about linearly with their words: 84 MB at the peak for 10,000 words in each, measured once on a loaded laptop, so an upper bound.

### filler_words

Hesitations, removed from both transcripts, since one recogniser writes them and another leaves them out inconsistently. The list is a choice of 1.x, not fitted.

Texts are divided into words by `senselab.words`, which `audio.word_consensus` uses too. Version 1 of the task had the rule of 1.x: lowercase, and cut at whatever Python's `\w` and the straight apostrophe do not match. Version 2 differs in these, found by comparing both rules on every assigned character between two letters and on the cases named here:

- Division. A letter or digit of a script written without spaces is a word of its own (a Chinese sentence was one word). A vowel sign or other mark stays in its word (Hindi words were cut at them, and an accent written as a character of its own was dropped). A curly apostrophe is an apostrophe (it cut the word). A soft hyphen or another invisible format character is left out (it cut the word). `snake_case` is two words (it was one), and `_` alone is none.
- Apostrophes at the edge of a word are left out: `'quoted'` is `quoted`, and `goin'` and `dogs'` lose theirs. One that stands alone is no word (it was one).
- Spelling. Case is folded, not only lowered: `ß` is `ss`, and a final `ς` is `σ`. Letters and digits that Unicode calls compatible are the same: ligatures (`ﬁ` is `fi`), full and half width, the Arabic letter forms, mathematical letters, and raised or lowered letters (`5º` is `5o`). An accented letter is the same whether written as one character or two.

A number that is no digit, such as `½`, `²`, `①` or `Ⅳ`, stays itself, as in version 1. Unicode's compatible form would make `1½` eleven halves and `10²` 102.

### low_confidence_threshold

0.45: the highest confidence on a 0.05 grid below which the words of 1.x's CrisperWhisper 2.0 turbo were wrong at least half the time (51 % below 0.45, 47 % below 0.50), over 18,082 words of AMI meetings. It sets `low_confidence_fraction` only, and is unfitted for any other recogniser.

## packages/senselab/tests/metrics/asr_agreement_test.py

- **Golden cases** (`data/asr_agreement_1x.json`; its words have a straight apostrophe, since 1.x cut a word at a curly one and 2.x does not; written by `benchmarks/asr_agreement_golden_1x.py` in a 1.x checkout at `156acfc2a3befcca4d38fb44d240e61bd89c0ca5`; a rerun gives the same bytes): 12 pairs, 1.x's measures of random synthetic words (seed 799, the issue number) of 1, 5, 20 or 60 primary words. The script's vocabulary, gaps, word lengths and shares of words dropped, replaced and scored are choices, not measured: enough to give primaries with and without confidences, spans with and without words, fillers, markers and punctuation. Each has three spans: the first third, the rest, and one past the end.
- **`abs=1e-12`** on them: both sides do the same double-precision arithmetic on values of at most a few units or on exact counts, so the bound allows rounding only. It is not a measured tolerance.
- **`max_size=80`** of the edit-distance property: past 64, so that the bit-parallel row is longer than one machine word.
- **`extent_s` 1000**: longer than every synthetic transcript, so every word lies in the extent. `PRIMARY`, `SECONDARY` and the span bounds are invented, chosen so that the counts can be checked by hand.
- **The property that no estimate is given** draws up to 6 words and 3 spans, inside the first 10 s: small choices, enough to give empty, unscored and overlapping cases.
- **The pinned defaults** are 1.x's, restated so that an edit of the data file fails a test.

## benchmarks/exit/exit.yaml

### plan_profiles

`laptop` and one site profile file: the profiles Phase 3 Task 21 Step 2 plans one scenario under (`plan --profile FILE` adds the site's; senselab packages none). They differ in substrate, resource classes and env roots, which are all placement, so the check is that nothing but placement differs.

### steps

The scenarios of Task 21 Steps 2 and 3 as the plan states them: `Resample(target_rate=8000)` over `bids_tree.synthetic(n=1000, seed=0)`, and `SpeechToText()` with its default model over the first 1000 utterances of the `librispeech-test-clean` manifest. 8000 Hz is half the tree's 16 kHz, so every tone is resampled; 1000 items is the plan's count and sits between the ladder's 10² and 10⁴ points.

### bounds

Per executor, the wall seconds and resident bytes the coordinator and its workers may use. `in-process` and `pool-local`: Task 21 Step 2's laptop bound, 15 minutes (900 s) and 2 GB (2 × 1024³ B, 2147483648). `pool-slurm`: null, the allocation's: the coordinator's `sbatch --time` and `--mem` on the submit line bound it, and the workers' bounds are their resource classes' `time_s` and `mem_bytes`.

### pool_local_workers

2, Task 21 Step 2's "`Pool` on `local` (2 workers)": the workers on each cpu class of the local profile, which is its `max_workers`.

### watch_poll_s

1 s, the finest cadence the `slurm` template's coordinator used to read outcomes at (`pool.first_poll_s`, dropped in execution-profile@6), so the watch costs no more reads than a coordinator's. One `ps -A -o pid=,ppid=,rss=` took 18 ms on the laptop (mean of 20 calls), 1.8 % of one core at this cadence; not measured on a cluster node.

### interrupt_share

1/3, Task 21 Step 4's "a third of the items are committed". The interrupt target is that share of the items rounded up.

### progress_s

60 s, the interval between a run's progress lines. A line a minute is 60 lines an hour of a multi-hour run and a
visible stall within two minutes. The run's events are read once per line, so the read is not a cost at 1,000 items.
Not measured; the Step 2 run that ended at its 6 h limit having printed nothing is the reason a value exists at all.

### test_slack.observations

wall_slack_s 0.04: the seconds a request may take beyond the sleep its test backend was asked for, over four requests of 0.05 to 0.2 s; one request is a thread hand-off and a file write, a few milliseconds, and 0.04 s is over ten times that. first_bound_s 1.0: with a poll of 3 s the first-poll wait must claim an item within a second, a third of the poll, over the 0.1 s the item is put after and the 0.01 s first poll; a worker without the short wait takes the whole 3 s. put_later_s 0.1 and watch_poll_s 0.005: the item is put a tenth of a second after the worker starts, so the worker is waiting, and the test looks for the worker's progress every 5 ms, below the first poll. first_poll_s 0.01, poll_s 0.05, long_poll_s 3: the worker's polls in the tests that need it to finish fast, and the long poll the first poll must beat. presence_refresh_s 100: longer than any test, so a worker reuses its first read of the run's probe queues. Not measured on CI runners.

### test_slack.held_lease

stale_after_s 60 and timeout_s 0.2: the fault-message test holds a lease that must not go stale while a second
acquirer waits 0.2 s and times out; a minute is longer than any test, and the timeout only needs to end the wait. Not
measured.

### test_slack.probe_queue

stale_after_s 0.4 and renew_fraction 0.25: the serve lease goes stale in 0.4 s and is beaten every 0.1 s, as the queue tests' lease; peer_lifetime_s 60: a stand-in peer process sleeps for a minute and is killed by its test, so it outlives any test of this file. Not measured.

## benchmarks/identity/noise.yaml

### manifest

`librispeech-test-clean`, the utterances Phase 3's `stt` exit step read (`benchmarks/exit/exit.yaml`): real read speech, so the speech-to-text, embedding and diarization backends make the decisions whose numerics can differ across hardware.

### items

8 utterances, first in archive order: two runs per backend class fit one job's time, and eight outputs per type give a fraction equal under `close` in steps of 1/8. Not a sample size for a rate; a type that differs on one of eight is flagged all the same.

### texts

Three synthetic sentences carrying a name, a phone number, an address and a card number, the categories the packaged PII profile names. No real person; written for this table.

### target_rate

8000 Hz, the `resample` exit step's target, half of LibriSpeech's 16 kHz, so every utterance is resampled.

### seed

7, any seed: the stored-bytes row needs one fixed value set that both hosts hash, not a particular one.

### edges_per_grid

256 bucket edges per `close` grid, half in the linear region and half above the seam, each read as the two adjacent floats whose buckets differ. A host whose arithmetic moved any edge changes that grid's digest; a value away from an edge never would.

### decades

12 decades above the seam: past the largest values the shipped backends give for every relative grid (`metric@2`, `annotation@1.value`, `events@1.value`, `timemap@1.drift_ppm`, whose seam is 0.001).

## packages/senselab-core/src/senselab_core/runtime/data/absent_causes.yaml

### content

The causes under which an item cannot have the value, so the absence is itself a result and is reused: `unfitted` (a threshold or profile the dataset has not fitted), `no-verified-producer` (a prediction holds only for the models it was fitted on, and the task cannot read which call produced its input: the `estimate` of `metrics.asr_agreement`), `not-routed` (a gate switched the element off; pydra's own cause for it), `no-speech` (the recording holds nothing the task measures), `out-of-protocol` (the record is outside the task protocol) and `not-measured` (the task has no method for this type of input, so the result is not an empty one: an empty set of clips reads as none found, which `signal.qc` must not say of an accelerometer). `no-video` (the file has no video stream), `no-frames` (its video stream decodes no frame) and `unreadable` (`ffprobe` cannot read the container), of `video.standardize`: the item cannot have the value, so the absence is a result and is reused. They are the 1.x error codes of those names; `empty-file`, `no-pts`, `encode-failed` and `timeout` are content faults, a failure of the call and not a property of the item, and `ffmpeg-missing` is the env's (an infrastructure fault). A new content cause is a new entry here, not a string a task invents.

### environment

The causes under which the run could not produce the value now: `awaiting-review` (a person has to decide first) and `resource-unavailable` (a device, model or service was not there). Nothing about the item prevents the value, so such an absence is never served from the store and the job is recomputed on the next run.

## packages/senselab/tests/audio/tasks/voice_features/data/cross_host.yaml

### thresholds

The run-config bounds of a summary and of frame times, under which a golden committed from one host (1.x on macOS, Praat 6.1.38) is compared with the result of another (Linux). They loosen `value` (rtol 1e-3) and tighten `time_ns` (0); every other bound, and every rule of `comparison.yaml` (which fields are close and which exact), is the packaged one, so the comparison is `senselab_core.runtime.compare.compare`, the one users run. `samples`, the bound of a track's values, is set per group of tracks (`track_groups`). Bitwise equality is asserted only against a live 1.x run on the same host (the LibriSpeech usecase test).

Measured on 2026-12-15 (ORCD job 33193059, Linux x86_64 CPU, the same Praat 0.4.7 build, against the committed macOS golden; the 2 s fixture voice and the same voice cut at 16021 samples). Frame times, frame counts and NaN positions agreed exactly on both. The 37 summary features differed by at most 3.2e-5 relative on the 2 s voice (`std_intensity_db`; every other feature below 6e-7) and 3.8e-4 on the 16021-sample voice (`std_b1_loc`; 15 of 37 beyond the packaged rtol 1e-6). `value` is 1e-3, 2.6 times the largest, 3.8e-4. `time_ns` is 0: a frame time that differs at all is a defect, not a host.

### track_groups

The `samples` bound (`rtol`, `atol`) each group of tracks is compared under, so that a group whose values hosts agree on closely is not held to the bound of one they do not. Each rtol is about 2.4 times the largest relative difference measured in that group between Linux and macOS (job 33193059), over both voices and every channel of the group; `atol` stays the packaged 1e-6. On the 2 s voice every channel differed by less than 1e-10.

| group | channels | largest measured (16021 samples) | rtol |
|---|---|---|---|
| `f0` | `f0_hz` 1.1e-7, `f0_strength` 4.5e-6 | 4.5e-6 | 1e-5 |
| `hnr` | `hnr_db` | 4.2e-4 | 1e-3 |
| `formant_frequencies` | `f1_hz` 3.6e-3, `f2_hz` 1.1e-2, `f3_hz` 1.4e-3, `f4_hz` 2.6e-3 | 1.1e-2 | 3e-2 |
| `formant_bandwidths` | `b1_hz` 1.8e-2, `b2_hz` 1.6e-2, `b3_hz` 1.4e-2, `b4_hz` 4.1e-2 | 4.1e-2 | 1e-1 |

The formant frequencies and bandwidths are split because the bandwidths differ about four times as much as the frequencies. The f0 bound is the tightest because the f0 tracks agree to 1e-7 apart from the strength; a 10% shift of an f0 track is refused (`test_the_cross_host_bounds_accept_what_hosts_differ_by_and_refuse_more_and_any_time`).

## audio.voice_features (params and backend params, not a data file)

### features

`None` is every feature of the backend's list for the chosen `output`, and a name outside that list is refused at plan time (`BackendSpec.offers`). A feature the recording leaves undefined is NaN, as in 1.x, and the others of the item stay: a group that fails fails alone. The `praat` summary names are 1.x's output names of `extract_praat_parselmouth_features_from_audios`, so a 1.x column and a 2.x column are the same word; `pitch_failed` is not a feature, because a failed analysis is a fault of the item. The `opensmile` names are the 88 eGeMAPSv02 functionals in the library's order (opensmile 2.6.0), each with the unit its rule in the worker gives (`F0semitone` in semitones, loudness and spectral flux dimensionless, `*stddevNorm` dimensionless, rising and falling slopes per second). The `slope*` functionals are `dB/Hz`: the eGeMAPSv02 configuration computes them on the log power spectrum (`useLogSpectrum = 1`), and a probe on noise shaped to a known exponential spectrum scales them per Hz (0.027 and 0.056 for natural-log slopes of 0.004 and 0.010 per Hz), so the unit is a level in dB per Hz. Praat's `spectral_tilt` is `dB/Hz` (its report says so), and `spectral_slope`, a difference of band means, `dB`.

### output

`summary` is 1.x's one row per recording; `track` is the phonation tracks of 1.x (`f0_track`, `hnr_track`, `formant_track`). A track is one `recording@3.0` of irregular groups in whole ns (1.x's shape): `f0` holds `f0_hz` and `f0_strength` at FCPE's own frame times (10 ms; a `hop_length_s` with an f0 track feature is refused at plan time, `Offers.fixed`), `hnr` holds `hnr_db` and `formants` holds `f1_hz` to `f4_hz` and `b1_hz` to `b4_hz`, both at Praat's frame times. `f0_strength` is FCPE's latent peak, the confidence the voicing threshold is applied to. A frame with no value is NaN: an unvoiced f0 and Praat's -200 dB for a silent frame are not values. Where neither FCPE nor the wide search places a pitch, the hnr group runs over the search range and every f0 is NaN.

FCPE's frame k is labelled `k * hop` (0, 10, 20 ms) and torchfcpe's frame at the end of a whole number of hops, which it appends, is dropped. The review of Task 13b read the mel window of frame k as centred at `k * hop + 5 ms` (an impulse at 0.505 s peaks in the mel of frame 50) and asked for that label. The model's output is not aligned to its mel window: on harmonic glides of 300 Hz per second (100 to 400 Hz, 400 to 100 Hz, 200 to 500 Hz, 1 s, frames above 0.3 confidence between 0.15 s and 0.85 s) the mean absolute difference between FCPE's f0 and the glide's f0 at the frame's time is 0.32, 0.53 and 0.33 Hz at the label `k * hop`, and 1.42, 2.0 and 1.4 Hz at 5 ms before it and 1.58, 1.0 and 1.6 Hz at 5 ms after it (signed bias at the label -0.08, -0.5 and -0.1 Hz); a fitted lag over a 0.5 ms grid is -0.5, +1.5 and +0.0 ms. The label stays `k * hop`; `test_each_f0_frame_is_labelled_with_the_time_its_f0_is_that_of` holds a glide's f0 to 0.8 Hz at the label, under the 1.0 to 2.0 Hz a 5 ms shift gives. The benchmark's FCPE tracker uses the same label and its glide self-check lag for FCPE is 0 to 1 ms.

### f0_range_hz

`None` derives the recording's own range from FCPE's voiced f0, and only for the groups that read it (not `duration`, not `pitch`, not the formant track): the 1st percentile divided by 1.2 to the 99th percentile times 1.2, over the voiced f0 that lies in the search range of 50 to 600 Hz, clipped to it (owner, 2026-12-16: FCPE for pitch, Praat for the rest; this replaces the provisional 1.x narrowing of 2026-12-15, register R-366). Where FCPE has no voiced f0 in the search range, or the range is not ordered (floor under ceiling), it is 1.x's `derive_f0_range`: a wide autocorrelation pass over the search range, narrowed by the percentile rules of the backend params, and where that finds no pitch either the groups that read the range are NaN. `pitch_range_from_fcpe` is 1 for the first and 0 for the fallback. `pitch_frames` counts the voiced frames the range came from (all of FCPE's, including those outside the search range), `pitch_frames_outside_range` those of them outside it (clipping, or the fallback's narrowing, leaves some), and `pitch_range_fell_back` is 1 where the fallback's narrowing was pinned to the search range. Every group that reads the range reads the one derived. A given range replaces the derivation and is used exactly by Praat, and does not touch FCPE (owner, 2026-12-16): the f0 track and the f0 mean and deviation are over all of FCPE's voiced frames, and `pitch_frames_outside_range` counts those outside the given range, so nothing is cut silently (register R-363). `pitch_floor` and `pitch_ceiling` echo it, and `pitch_frames`, `pitch_range_fell_back` and `pitch_range_from_fcpe`, which describe the derivation, are NaN.

The change from 1.x is deliberate (owner, 2026-12-16): 1.x parity is not a goal for the range or the f0 columns. The Praat measures themselves still equal 1.x's over a given range, which the parity tests run (`test_member_features_librispeech_parity` runs 1.x pass 2 over the range 2.x derived).

### FCPE pitch (fcpe_voicing_threshold, fcpe_range_*)

`mean_f0_hertz` and `std_f0_hertz` are the mean and sample standard deviation (n - 1, as Praat's `Get standard deviation`) of the f0 of FCPE's voiced frames, in Hz; the `f0` track is those frames. FCPE is torchfcpe 0.0.4 on the CPU, its bundled weights `fcpe_c_v001.pt` pinned by the sha256 `b9aeaeb673436eeda50ceafd632aa681aa63417e52eae4207503d180c9b10015` (checked when the worker loads; the same file hashed in the benchmark runs). The f0 of a frame is the local-argmax decoding of the latent, and the frame is voiced where the peak of the latent is over `fcpe_voicing_threshold`.

**`fcpe_voicing_threshold` is 0.3.** It is the threshold of minimum voicing error on PTDB-TUG (4718 recordings), chosen by a sweep, and scored on Keele (10 recordings), which the choice never saw. torchfcpe's own default is 0.006. The sweep on PTDB-TUG (voicing decision error, VDE):

| threshold | 0.002 | 0.006 | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.7 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VDE | 0.0601 | 0.0516 | 0.0479 | 0.0429 | 0.0368 | 0.0326 | 0.0299 | **0.0298** | 0.0313 | 0.0344 | 0.0493 |

Scores against the laryngograph reference, all speakers, 95% speaker bootstrap in the study (`fcpe-threshold.md`; benchmark branch `2x/pitch-benchmark`, commit c6bd0015f, ORCD campaign fcpe-study-c6bd0015):

| corpus | threshold | GPE | VDE | false voiced | false unvoiced | excursion GPE | excursion false unvoiced |
|---|---|---|---|---|---|---|---|
| PTDB-TUG (chosen on) | 0.006 | 1.13% | 5.16% | 4.73% | 0.43% | 3.90% | 1.41% |
| PTDB-TUG (chosen on) | 0.3 | 0.97% | 2.98% | 1.62% | 1.36% | 3.28% | 6.94% |
| Keele (held out) | 0.006 | 1.37% | 15.16% | 14.80% | 0.36% | 5.80% | 1.26% |
| Keele (held out) | 0.3 | 0.89% | 6.54% | 4.05% | 2.49% | 4.27% | 7.68% |

The trade-off: 0.3 removes most false voiced frames (Keele 14.8% to 4.0%, voicing error 15.2% to 6.5%) and costs frames of a fast excursion that are called unvoiced (Keele 1.3% to 7.7%, PTDB-TUG 1.4% to 6.9%). A reader who needs the excursions kept sets the parameter lower; the f0 of a frame that stays voiced is not changed by it.

**The range rule (`fcpe_range_low_percentile` 1, `fcpe_range_high_percentile` 99, `fcpe_range_margin` 1.2).** The study measured Praat's own f0 (pitch by autocorrelation over the range) against the laryngograph for three margins `m` of the range [p1 / m, p99 * m] of FCPE's voiced f0 at threshold 0.3, and for 1.x's narrowing. `m` was chosen on PTDB-TUG by the lowest Praat gross pitch error (GPE): 1.0 gave 2.89%, 1.1 gave 1.783% and 1.2 gave 1.782%; 1.x's range gave 2.20%. On Keele the difference from 1.x was not significant (1.04% for 1.x, 1.10% for 1.2). Against the range of 1.x, over the 4718 recordings of PTDB-TUG at `m` 1.2, local jitter changes by a median of 4.9% (90th percentile 16%), local shimmer by 2.3% (8.6%) and mean HNR by 0.58 dB (90th percentile 1.07 dB). FCPE gave a range for every recording of both corpora, so the fallback never ran in the study.

The percentiles 1 and 99 are the study's (`robust_percentiles` of the benchmark settings), not tuned. Two choices are ties within the study's noise: the threshold 0.2 against 0.3 (VDE 0.02994 against 0.02984) and `m` 1.1 against 1.2 (GPE 0.01783 against 0.01782), and the PTDB-TUG gain of Praat's GPE over 1.x (2.20% to 1.78%) lies inside overlapping bootstrap intervals; 0.3 and 1.2 are the minima, not a measured separation.

### FCPE chunks (fcpe_chunk_s, fcpe_overlap_s)

FCPE runs in chunks of `fcpe_chunk_s` seconds with `fcpe_overlap_s` seconds of context either side, and the frames of each chunk's own span are kept (`stitched`). The memory of a pass is that of a chunk, not of the item.

**A different chunk size changes the result.** The input stack of the model normalises with a `GroupNorm` over the whole pass it sees, so a frame's f0 and voicing depend on the level and the content of everything else in that pass, whether the pass is a chunk or the whole item. An item of `fcpe_chunk_s` seconds or less is one pass and equals the single pass exactly. A longer item is normalised chunk by chunk, so its frames depend on where the chunks fall. `fcpe_chunk_s` and `fcpe_overlap_s` are therefore method params, not tuning knobs: they are backend params and so part of the call identity, and results of different chunkings never share a cache entry. The overlap carries the context of the convolutions (below), not the normalisation.

Measured on a loaded laptop (upper bounds), CPU, peak resident memory above the memory after the weights are loaded, one pass over audio of the length given (a chunk plus two seconds of context):

| audio of a pass | 32 s | 62 s | 122 s | 242 s | 482 s | 962 s |
|---|---|---|---|---|---|---|
| peak above the weights | 81 MiB | 159 MiB | 410 MiB | 840 MiB | 1760 MiB | 3430 MiB |

A pass costs about 3.5 MiB per second of audio, so one pass over a recording of 570 s fills a budget of 2 GiB above the weights (the per-worker budget set for this task, about 2 GB above the weights, as the span limits of Task 17). Chunked over 240 s with 1 s of context, 240, 480, 1200 and 2400 s of audio peak at 833, 897, 1315 and 1500 MiB above the weights, which include the item's own float64 samples (31, 61, 154 and 293 MiB); without them 802, 836, 1161 and 1207 MiB: it rises by about 400 MiB over the first chunks (the allocator keeps what a pass released) and is then flat in the length of the item. `fcpe_chunk_s` is 240, the largest chunk of the table whose pass (840 MiB) with that 400 MiB stays under half the budget; 480 s would not (1760 + 400 MiB).

`fcpe_overlap_s` is 1.0, over the receptive field of the convolutions: the input stack (two convolutions of kernel 3, 2 frames either side), six conformer layers of one depthwise convolution of kernel 31 each (15 frames each, 90) and the mel window of 1024 samples (about 4 frames) are 96 frames, 0.96 s, and the parameter may not be below it.

How much the chunking matters, single pass against chunked at 1 s of context, CPU, real weights (review of Task 13b):

| recording | chunk | voicing flips | f0 relative, max | confidence, max | mean f0, single against chunked |
|---|---|---|---|---|---|
| 600 s LibriSpeech, tiled | 240 s | 0 | 2.0e-5 | 0.000 | same |
| 600 s LibriSpeech, tiled | 120 s | 0 | 2.3e-5 | 0.000 | same |
| 600 s LibriSpeech, tiled | 60 s | 0 | 3.1e-3 | 0.003 | same |
| 130 s quiet noise, then 130 s speech | 120 s | 19 of 6629 | 6.6e-3 | 0.059 | 93.116 against 93.139 Hz |
| 110 s speech, 30 s loud tone, 110 s speech | 120 s | 24 of 14204 | 6.3e-3 | 0.115 | 165.949 against 166.054 Hz |
| 130 s speech at gain 0.05, then 130 s at full gain | 120 s | 722 of 11151 | 1.3e-2 | 0.69 | 94.767 against 94.400 Hz |

On a homogeneous recording the chunking changes nothing a threshold sees; where the level or the content changes between chunks, as in a session with a quiet start and a louder task, 6.5% of the voiced frames change their voicing and the mean f0 moves by 0.4 Hz. A method whose results do not depend on the chunking (a fixed grid anchored at the item start, or a level normalisation per chunk before the model) is a design change, register R-377, and not part of this backend.

Two tests hold what is true: the same item at the same chunking gives identical output (`test_fcpe_at_one_chunking_gives_the_same_output_twice`), and an item of the chunk length or less equals the single pass (`test_an_item_no_longer_than_the_chunk_equals_the_single_pass`). The `limits` test `test_no_model_call_holds_more_than_a_chunk_and_its_overlap_whatever_the_length` checks the mechanism: whatever the length, no pass is given more than a chunk and its context, and the passes are the chunks. It runs in the `limits` tier, which CI skips, so its evidence is the cluster run.

### win_length_s, hop_length_s

`None` takes `praat`'s 0.025 s window and 0.005 s step, the defaults of 1.x's `extract_praat_parselmouth_features_from_audios` (`window_length`, `time_step`). `opensmile` fixes its own framing and refuses both.

### praat backend params

`fcpe_voicing_threshold`, `fcpe_range_low_percentile`, `fcpe_range_high_percentile` and `fcpe_range_margin` are FCPE's (above). `search_floor_hz` 50 and `search_ceiling_hz` 600 are 1.x's wide search and the clip of the FCPE range. `pitch_floor_divisor` 1.5, `pitch_ceiling_quartile_multiplier` 2.5, `pitch_pinned_percentile` 95, `pitch_excursion_multiplier` 1.5 and `pitch_pinned_octave_ratio` 2.0 are 1.x's `DEFAULT_PITCH_*` constants, now the fallback's, taken from Hirst (2011) and the senselab triage derivation (`praat_features` in `specs/20260817-triage-workflow-dag/config-derivations.md`). `max_formants` 5, `maximum_formant_hz` 5000 and `pre_emphasis_from_hz` 50 are 1.x's `measure_f1f2_formants_bandwidths` defaults, Praat's own for an adult voice. The percentiles of the narrowing (5 and 75) and the arguments Praat's own commands take (the 0.0001 s, 0.02 s and 1.3 period limits of jitter and shimmer, the 1.6 amplitude factor, the harmonicity silence threshold 0.1 and 4.5 periods per window, the long-term-average-spectrum and slope bands) are Praat's documented defaults, copied from 1.x and constants of the worker.

### shares left out

`jitter_periods_left_out` and `shimmer_periods_left_out` apply the rules by which Praat chooses the periods it compares (`PERIOD_LIMITS`, `AMPLITUDE_FACTOR`) to Praat's own pulses. Computed on the pairs those rules keep, local jitter equals Praat's, and local shimmer is within 2% of it. On decaying pulses at 125 Hz, whose periods and amplitudes vary by a share, Praat's local jitter falls again when the voice is roughest, as more is left out (praat-parselmouth, one 2 s signal per row):

| Spread of the periods | Local jitter | Periods left out of jitter | Local shimmer | Periods left out of shimmer | Time without periods |
|---|---|---|---|---|---|
| 0 | 0.000 | 0.00 | 0.000 | 0.00 | 0.05 |
| 0.02 | 0.019 | 0.00 | 0.085 | 0.00 | 0.05 |
| 0.05 | 0.051 | 0.00 | 0.165 | 0.06 | 0.05 |
| 0.1 | 0.090 | 0.13 | 0.210 | 0.41 | 0.21 |
| 0.2 | 0.114 | 0.30 | 0.195 | 0.71 | 0.36 |
| 0.35 | 0.051 | 0.21 | 0.374 | 0.50 | 0.44 |

These are at the default settings; the signal has 0.1 s of silence, the 0.05. `time_without_periods` is there because the share for jitter falls too in the last row, as Praat finds fewer pulses. It is a share of the recording and not of its voiced frames: FCPE takes most frames of the last two rows for unvoiced, so a share of the voiced ones was 0 at 0.2 and undefined at 0.35. No share has a limit above which a value is wrong.

### minimum input

3 periods of the 50 Hz search floor, 60 ms: Praat's pitch analysis window. `opensmile` takes the same minimum.

### members left open

`praat_speech_rate`, `praat_cpp_descriptors` and `phonation_period_marks` are ported with the values of 1.x as defaults. The `speech_rate_*` settings are those of the syllable-nuclei script of de Jong and Wempe (doi:10.3758/BRM.41.2.385), version 3; the `cpp_*` settings are derived in `specs/20260817-triage-workflow-dag/config-derivations.md`, under `praat_features`. The period marks take the f0 range of the call, and have no setting of their own. Equality with 1.x is checked by `new_measures_parity_test.py`.
## packages/senselab/src/senselab/data/catalogue.yaml (Task 14)

### facebook/wav2vec2-base, openai/whisper-large-v3

The two models the `transformers` backend of `audio.embeddings` serves, pinned by the commit the hub reported on 2026-12-15 (0b5b8e868dd8…, 06f233fe06e7…; the latter is the revision alpha PR 649 pins). wav2vec2-base is 1.x's documented SSL example (`ssl_embeddings/doc.md`); whisper-large-v3 is the model PR 649 makes 1.x embed through its encoder. Neither repository ships a license file, so each license is its README's `license:` field at the pinned commit (`apache-2.0` for both), recorded `hf-card`, verified 2026-12-15. Neither is `default_for`: the default `audio.embeddings` model stays the speaker model, and a call to the `transformers` backend names its model.

## packages/senselab/src/senselab/audio/tasks/embeddings/transformers.py (Task 14)

CONV_KERNELS (10, 3, 3, 3, 3, 2, 2) and CONV_STRIDES (5, 2, 2, 2, 2, 2, 2): the `conv_kernel` and `conv_stride` of `Wav2Vec2Config`, the feature encoder shared by wav2vec2, HuBERT and WavLM. The samples one output frame depends on are 1 + Σ (kernel − 1) × (product of the strides before it) = 400, so MIN_INPUT_NS is 400 samples at 16 kHz, 25 ms; an input shorter yields no frame. Whisper's encoder pads to its 30 s window and needs no minimum, so the one declared minimum is the stricter. EXPECTED_RATE 16000: the `sampling_rate` of both models' feature extractors; the worker refuses an extractor of another rate at load. The vector is the mean over frames of the output layer (`last_hidden_state`) in float32, the one-vector configuration of `audio.embeddings` (`layers="output"`, `pool="mean"`); a model with a decoder runs its encoder over consecutive windows of the extractor's `n_samples`, a window's frames cut to the samples it holds (`ceil(samples × frames / window)`), as alpha PR 649 does. The weights load as float32 by explicit `dtype`, where 1.x (`from_pretrained` with no dtype) used the checkpoint's own: float16 for whisper-large-v3. The 1.x reference of the parity run (`ssl_embeddings_golden_1x.py`) is therefore forced to float32 and records its dtype, so the comparison is float32 against float32; its bound stays the packaged `embedding` threshold, since no float32-against-float32 difference has been measured to derive a tighter one. A model with a decoder keeps its encoder only, so the memory budget counts the encoder's parameters.

## packages/senselab/src/senselab/audio/tasks/embeddings/transformers.py (Task 14b)

`layers` is `output` (the model's last hidden state, one layer) or `all` (every hidden state, the embedding layer's output first: `num_hidden_layers + 1` layers, indices `0..N`). The last of `all` is the output layer, byte for byte: both encoders' final state is the one `last_hidden_state` reads (the Whisper encoder's after its final layer norm). `pool` is `mean` (one frame, the mean over the item's frames in float64, kept as float32) or `none` (a frame per cell of the model's grid). The default, `output` with `mean`, is the one `Embedding` of Task 14; any other choice is a `LayerEmbeddings`, because an `Embedding` is one 1-D vector. The type is new rather than a group of one channel per layer, a list of `Embedding`s or an `Intervals` with value columns: a group's channels are scalars per sample, so the hidden axis would become 768 or 1280 channels per layer, each with its own metadata; an `Embedding` is 1-D and carries no time; `Intervals.values` is one row per span with a named column per value, so 13 × 768 named columns. The stack is `(layers, frames, hidden)` with a span per frame on the item's clock in exact ns. It is float32 as the model computes it; 1.x's `extract_ssl_embeddings` returns the same tensor in the weights' dtype, and the parity run forces both to float32.

The memory limit of `audio.embeddings` (`transformers`) is derived, not packaged: `data/embedding_memory.yaml` holds the measured cost of a pass above the loaded weights, per model, device kind and `layers`, as a line `fixed_bytes + bytes_per_second * seconds`, and `memory.limit_samples` gives the longest item whose cost is within `default_pass_bytes` (4 GiB) and not past the longest length the cost was measured at. There is no code literal of the budget and no backend param: a param would enter the call identity and split the cache key and the batch evidence, and under the cap (180 s) it changes no output. The execution profile's `resource_classes.<name>.mem_bytes` is not read: a host backend's loaded state is shared by every task and profile (its provided spec carries only its identity), so a profile value cannot reach it without splitting that state. The default one-vector call of wav2vec2-base is therefore length-bound, at 180 s, where it was unbounded.

The ladder is ORCD job 33739622 (an H100 node, Linux, real weights at the pinned commits, one process per length, the worker given unlimited memory so that no length is refused). A pass peaks at the larger of the process's peak resident set (`VmHWM` after a reset past the load, less the resident set after it) and, on `cuda`, the allocator's peak above the weights; the stack of an unpooled pass is held on the host. The fit is the least squares line raised to the point furthest above it (`benchmarks/fit_embedding_memory.py`):

| Model | Device | `layers` | Peak MiB at 30 / 60 / 120 / 180 s | Fixed MiB | MiB per second | Line's limit at the default, s |
|---|---|---|---|---|---|---|
| facebook/wav2vec2-base | cpu | all | 675 / 959 / 1911 / 2846 | 231 | 14.79 | 261, held at 180 |
| facebook/wav2vec2-base | cpu | output | 549 / 959 / 1906 / 2848 | 86 | 15.43 | 260, held at 180 |
| facebook/wav2vec2-base | cuda | all | 522 / 754 / 1507 / 2261 | 167 | 11.82 | 332, held at 180 |
| facebook/wav2vec2-base | cuda | output | 407 / 754 / 1507 / 2261 | 35 | 12.40 | 327, held at 180 |
| openai/whisper-large-v3 | cpu | all | 961 / 1580 / 2863 / 3602 | 717 | 17.89 | 189, held at 180 |
| openai/whisper-large-v3 | cuda | all | 865 / 1365 / 2333 / 3299 | 393 | 16.20 | 229, held at 180 |

The line is trusted over the lengths it was measured at, so a limit stops at the longest of them, 180 s. ORCD job 33741512 ran a pass at each line's own limit and found the extrapolation wrong for wav2vec2-base: 4407 MiB on the CPU at 261 s, 4176 on cuda at 332 s (attention grows faster than the line past the ladder); Whisper's were inside (3817 MiB at 189 s on the CPU, 4078 on cuda at 229 s).

The one-vector path (`layers="output"`) of wav2vec2-base costs as much as `all` (attention over the whole item, not the stack, dominates: 13 layers x 768 x 4 bytes x 50 frames is 2 MiB per second of the 13 to 16 MiB per second), so one limit covers both. Whisper's windows are run one at a time, so its one-vector path is flat in the length (228 to 474 MiB over 30 to 180 s, the audio and its features) and has no entry: it is not length-bound. Whisper's `all` grows with the stack, 33 layers x 1280 x 4 bytes x 50 frames is 8 MiB per second, twice that while the windows are joined. The figures are Linux's; this Mac read 3663 MiB for wav2vec2-base at 90 s under psutil sampling, where this fit gives about 1.6 GiB at that length, so a host with another allocator should measure its own ladder (the test prints the lines and the script fits them).

`all_layers_limit_test` runs the pass at the limit the default pass bytes give, per model, device and `layers`, alone in a process, and asserts at most `default_pass_bytes` above the weights. It runs on Linux only, standard library only (the core import contract refuses psutil).

The forward runs with TF32 off (`senselab.float32.exact_float32`: convolution and matmul TF32 off, matmul precision `highest`, restored after). Under PyTorch's defaults the convolutions run in TF32 on a GPU, and any import can switch it on for the process (speechbrain does): 1.x's cuda states were 0.24 from fp32 and 2.x's 0.095 on three utterances, a 5% margin under the 0.1 `embedding` bound, so a cuda result cached under a key that ignores the device could cross the bound. With TF32 off 2.x is 1.6e-3 from fp32 (measured by a reviewer on the ORCD node). The golden of the parity run disables the speechbrain quirk before any import, clears the flags after them, records them and the test asserts them; against it 2.x on cuda differs by at most 3.7e-4 (wav2vec2-base, layer 10 of 13) and 1.6e-4 (whisper-large-v3, layer 31 of 33) over every layer, and the last layer's mean by 7.4e-7 and 1.4e-6. The cost of running without TF32, the median of five 30 s items on an H100 (job 33738089), TF32 off against the process's flags: wav2vec2-base 22.9 against 17.5 ms (`output`) and 49.2 against 42.6 ms (`all`); whisper-large-v3 65.5 against 65.4 ms and 177.5 against 171.7 ms.

`pool="mean"` with `layers="all"` holds every layer in memory before pooling, so its limit is the same. `STUB_OUTPUT_LAYER` 2 and `STUB_STEP_SAMPLES` 320: the stub is a model of two blocks (three hidden states) with wav2vec2's frame step, so that the fake stack exercises every choice.

## packages/senselab/tests/audio/tasks/embeddings/ssl_embeddings_parity_test.py (Task 14b)

`UTTERANCES` 3 as in Task 14. The all-layers parity compares each layer of each frame of the first three LibriSpeech test-clean utterances with 1.x's `(layers, frames, hidden)` tensor, both float32 (the golden forces and records `torch.float32`, and records the commit `main` resolved to in 1.x's own resolver, which the test checks against the catalogue's), within the run config's `embedding` threshold (atol 0.1), the packaged bound; the maximum absolute difference and the layer it is at are recorded. The Whisper reference is alpha PR 649's head, which returns every hidden state of the encoder over windows; wav2vec2's is alpha, which returns `torch.cat(hidden_states)`. The golden saves the tensor as a float32 `.npy` beside its record, since three utterances of Whisper's 33 layers are hundreds of MB.

## packages/senselab/src/senselab/data/embedding_memory.yaml

### default_pass_bytes

The bytes one pass over one item may use above the loaded weights (`default_pass_bytes`): 4 GiB, the per-worker budget set for the span limits of `audio.align`, so that one worker stays inside about 8 GiB with the largest weights here and a 16 GB host runs two.

### models

The measured cost of a pass above the weights, per model, device kind and `layers`: `fixed_bytes + bytes_per_second * seconds`, the least squares line through the measured peaks raised to the point furthest above it (`benchmarks/fit_embedding_memory.py`), so that no measured peak is above it. A `layers` with no entry for a model is not length-bound. The peaks are the lines `embedding-memory` that the ladder test (`all_layers_limit_test.py`) prints on ORCD at 30, 60, 120 and 180 s, the CPU peak read from `VmHWM` after a reset past the load and the CUDA peak from the allocator. A longer item than `(default_pass_bytes - fixed_bytes) / bytes_per_second` seconds, or than the longest measured length, is a content fault; the fault says which.

## packages/senselab/src/senselab/data/catalogue.yaml (Task 16)

### MIT/ast-finetuned-audioset-10-10-0.4593, superb/wav2vec2-base-superb-er, jh4574/yamnet

The three models `audio.classify` serves, pinned by the commit the hub reported on 2026-12-15 (f826b80d28…, 441a7599c3…, da4cc123b2…). `max_input` is the longest audio a model takes: AST's feature extractor cuts input to `max_length` 1024 fbank frames of 25 ms every 10 ms, 400 + 1023 × 160 = 164 080 samples at 16 kHz, 10.255 s. Features of longer input equal those of its first 164 080 samples, and one sample fewer changes the last frame (probed on the real extractor at transformers 5.22), so the limit is exact; the SUPERB model takes any length and declares none. The AST AudioSet model is the scene classifier 1.x's analysis config names, and is `default_for` the task; the SUPERB IEMOCAP model is a categorical emotion model that loads under `AutoModelForAudioClassification` with its own head, the one emotion route this task carries. YAMNet has no hub-hosted original: Google publishes it on TF Hub, whose archives carry no commit, so the entry is the hub repository `jh4574/yamnet`, whose README says it is a copy of `tfhub.dev/google/yamnet/1` and whose `yamnet_1.tar` is that archive. The tar wrapper is not Google's (a GNU tar of 2020; Google's current archive is a POSIX tar of 2023), but each of its four member files is byte-identical to the one in Google's published archive, downloaded from `https://tfhub.dev/google/yamnet/1?tf-hub-format=compressed` on 2026-12-15 and compared by sha256: `saved_model.pb` 672af6e1…, `variables/variables.data-00000-of-00001` d6753f22…, `variables/variables.index` 0bc2ca10…, `assets/yamnet_class_map.csv` cdf24d19…. The catalogue's `files` records the four full digests and the worker refuses to load a file that differs (the worker holds the same digests, which a test pins to the catalogue, since a worker receives no catalogue). The commit is what a later change to the mirror cannot move, and the digests are what a project-controlled copy must reproduce. YAMNet is published by Google under the Apache License 2.0, which is the mirror's README `license:` as well. None of the three repositories ships a license file, so each license is its README's `license:` field at the pinned commit (`bsd-3-clause`, `apache-2.0`, `apache-2.0`), recorded `hf-card`, verified 2026-12-15.

## packages/senselab/src/senselab/data/env_locks/inputs.yaml (Task 13b)

### envs.praat

`torchfcpe==0.0.4`, `torch>=2.8` and `torchaudio>=2.8` join `praat-parselmouth`: FCPE is the pitch of the `praat` backend (owner, 2026-12-16), and a backend runs in one env, so FCPE runs in the env of the Praat worker. `torchfcpe` is pinned exactly because its weights ship in the wheel and the worker checks their sha256; torch and torchaudio take the bounds of the other torch envs, and the lock fixes them (torch 2.11.0, the index state of the shared cutoff). The lock adds einops, local-attention, hyper-connections, torch-einops-utils and the torch dependencies (filelock, fsspec, jinja2, networkx, setuptools, sympy, typing-extensions); every licence is recorded (`env_licenses.yaml`, 2026-12-16), torchfcpe from the `LICENSE` its wheel ships (MIT, Copyright 2023 CN_ChiTu), which also covers the bundled weights, and the GPL of parselmouth stays scoped to `env-lock/praat`.

The env is not grouped (`env_grouping.yaml` stays empty, P-24): a group needs the union-resolution report of `scripts/env_grouping.py`, which has not been run for it, and the other torch envs would carry parselmouth's GPL into envs the scoped policy keeps free of it, or this env's torch pin into theirs. The `praat` env is therefore its own group, and FCPE runs on the CPU.

## packages/senselab/src/senselab/data/env_locks/inputs.yaml (Task 16)

### envs.yamnet

Python 3.12 and the `exclude_newer` of the other envs, so the locks compiled together agree on the index state. `tensorflow>=2.16` loads a SavedModel with `tf.saved_model.load` and needs no `tensorflow-hub`, whose `pkg_resources` import 1.x worked around with `setuptools<70`; `huggingface-hub>=1.0` downloads the pinned archive. There is no torch: the env is the one 1.x built for YAMNet, less TF Hub.

## packages/senselab/src/senselab/audio/tasks/classify/transformers.py (Task 16)

FRAME_MS 25: the kaldi fbank frame length of the AST feature extractor. 400 samples at 16 kHz is also the receptive field of the wav2vec2 feature encoder (derived under `audio.embeddings` from its kernels and strides), so MIN_INPUT_NS is one frame, 25 ms, for both models; shorter input yields no frame, and 1.x refused it as `AudioTooShortForAST`. The extractor cuts input longer than the model's catalogued `max_input` without a word, so 1.x scored the first 10.255 s of a longer recording. Here `win_length_s` above the limit is refused at plan time (`TaskSpec.bounded_by_input`), and with no `win_length_s` a model with a limit gets tiling windows of that length, the last pinned to the end, so a long recording has one score set per window; a model with no limit gets one window over all. `function_to_apply` `softmax` is 1.x's `classify_audios` default, applied to every model, AST's multi-label head included; `sigmoid` and `none` are the other values the transformers pipeline takes. `hop_length_s` None is half of `win_length_s`, 1.x's `win_length / 2`. Windows are `signal.windows` with `tail="pin"`: whole windows from the start and one more ending at the audio's end when the hop does not tile it, where 1.x added shorter and shorter windows to the end; a window starts at the first sample at or after its start. Each window is scored alone, a forward pass of one, so its scores do not depend on its neighbours, the batch or the number of windows. Weights load float32, the dtype the 1.x parity reference is loaded in (`benchmarks/classify_golden_1x.py` records it), not the checkpoint's own. A head weight the checkpoint did not fill fails the load: 1.x's `SENSELAB_STRICT_HEAD_LOAD` default, with its switch to a warning dropped.

## packages/senselab/src/senselab/audio/tasks/classify/yamnet.py (Task 16)

PATCH_NS 960 000 000 and HOP_NS 480 000 000: YAMNet's `patch_window_seconds` 0.96 and `patch_hop_seconds` 0.48, which 1.x wrote as `WINDOW_SECONDS` and `HOP_SECONDS`. A frame starts at k × HOP_NS and ends PATCH_NS later, clamped to the audio. MIN_SAMPLES 15 600: the model pads a waveform to `patch_window + stft_window - stft_hop` = 0.96 + 0.025 - 0.010 s, then to a whole number of hops, so `frame_count` is one patch and one frame per further hop, rounded up; the Task 16 env run checks the real model's count against it at several lengths. The window and hop are not params of this backend. The unpacked files are checked against the catalogue's digests before the model loads. `min_input_ns` is not declared: the model pads any input.

## packages/senselab/src/senselab/labels/tasks/membership.py (Task 16)

`top_k` 1: 1.x's `top_label` is the top of a window and `top_k_labels` its first k; the triage member's `floor` is not a parameter. A tie is broken by the earlier column, so the kept labels are the same on every host. Columns in different units are refused, not ranked.

## scripts/data/license_policy.yaml (Task 16)

### namex

The yamnet env's lock pulls in `namex` 0.1.0 (a keras dependency), whose installed metadata and PyPI release name no license; its wheel ships `dist-info/licenses/LICENSE`, the Apache License 2.0, recorded manually on 2026-12-15.

## packages/senselab/src/senselab/data/catalogue.yaml (Task 17)

### speechbrain/sepformer-wham16k-enhancement, pyannote/brouhaha

The two models `audio.enhance` and `audio.scene_quality` serve, each the default of its task, pinned by the commit the hub reported on 2026-12-15 (90b3c5c3ff…, c93c9b5376…). The SepFormer entry runs in the `speechbrain` env, the one `audio.embeddings` uses, so it adds no lock. 1.x loaded it as `revision="main"`; the commit is the one `main` resolved to on that date. Neither repository ships a license file, so each license is its README's `license:` field at the pinned commit, recorded `hf-card`, verified 2026-12-15: `apache-2.0` for SepFormer and `openrail` for Brouhaha. Brouhaha's repository is gated (`auto`: the account accepts the conditions on the hub, and `HF_TOKEN` names it), and its card does not reproduce the OpenRAIL text, so the record is `LicenseRef-openrail`, whose commercial use the license table leaves unknown.

## packages/senselab/src/senselab/data/env_locks/inputs.yaml (Task 17)

### envs.brouhaha

Python 3.11, the CUDA ceiling 12.1 and the `torch>=2.0,<2.3` and `torchaudio>=2.0,<2.3` pins are 1.x's (`_BROUHAHA_PYTHON`, `_BROUHAHA_MAX_CUDA_VERSION`, `_BROUHAHA_REQUIREMENTS`): `brouhaha-vad` requires `pyannote.audio>=3.1,<3.3.1`, `speechbrain<1.0` and `numpy<2.0`, and the PyTorch wheels below 2.3 are served only on the `cu121` index and older, so a newer ceiling leaves no installable pair. The lock resolves them to pyannote.audio 3.3.0, speechbrain 0.5.16, numpy 1.26.4 and torch 2.2.2. `huggingface-hub>=0.19,<0.24` keeps the `use_auth_token` argument pyannote 3.x still passes to the hub. `brouhaha` is the package `brouhaha-vad` builds, pinned to commit 9132cbe62a… of its repository, the head of its default branch on 2026-12-15, where 1.x installed the branch unpinned. The package is not on PyPI, so its record is manual (`scripts/data/license_policy.yaml`). `exclude_newer` is the other envs' cutoff.

## packages/senselab-core/src/senselab_core/runtime/data/spdx_licenses.yaml (Task 17)

### LicenseRef-openrail

A group of its own: the generic OpenRAIL license a hub card names `openrail`. It is use-based, so the grant depends on behavioural restrictions its text states and the card does not reproduce; commercial use is unknown and a redistribution keeps the notice.

## packages/senselab/src/senselab/audio/tasks/enhancement/speechbrain.py (Task 17)

The segment an item is cut into, each segment enhanced alone and joined, is `segment_s` seconds when that backend param is given, else the longest segment whose modelled memory fits `memory_budget_gb`, else the one of `DEFAULT_MEMORY_BUDGET_GB` (2.0); it is never longer than the model's own limit (below). Giving both is refused, in the worker and when the params are built, so no param is ignored and none is a dead input to the call identity. Both params decide where the cuts fall, so both change the output and both are in the call identity (a backend param); a call that gives neither records both as null, so a change of the default budget or of a coefficient is a change of the backend's version, not of the identity. A budget is a per-call setting the caller sets for the memory of their device; the segment is derived from the budget alone, never from the host's free memory, so one budget gives one result on every host and device. 1.x cut at 60 s (`MAX_DURATION_SECONDS`), a size for a large GPU with no measurement behind it.

`MEMORY_GB_PER_SECOND` and `MEMORY_GB_PER_SECOND_SQUARED` (0.16655 and 0.0057482, not rounded) model the peak memory above the loaded model of one `separate()` call over `s` seconds as `a s + b s^2`. Unit: GB is 1e9 bytes (not GiB), in the data, the CUDA test, the budget and the param. They are not literals: `senselab/audio/tasks/enhancement/data/sepformer_memory.py` holds the measured peaks (device, platform, torch, length, peak, source) and the default budget, and `fit_envelope` (`speechbrain.py`) fits them when the module loads, so a new measurement is a new row and the test reads the same rows. `fit_envelope` returns the pair of least relative slack, the sum over the rows of (model - peak) / peak, among those with `a, b >= 0` that bound every peak; the optimum of that linear program is where two bounds meet or one meets an axis, which it enumerates exactly. Relative slack weighs every length alike: an unweighted area let the 45 and 60 s rows pull the optimum to `0.28 s + 0.00197 s^2`, 1.9 times the CPU peak at 10 s and 1.6 times at 1 s, with 92 GB at the 156 s limit. The file is Python, not YAML, because the worker is placed in its env as modules and reads no file. Rows: macOS arm64 CPU (torch 2.11 CPU wheels, a 32 GB idle host, real weights at the catalogue commit, one fresh process per length, `benchmarks/sepformer_peak.py`: peak resident set above the resident set after load, 0.56 GB) at 1, 2, 3, 5, 7.5, 10, 12.5, 15, 16, 17.5, 18.75, 20, 22.5, 25 and 30 s, 0.171 to 9.715 GB (a second run at 10 and 15 s gave 1.586 and 2.367; the larger is the row); the Task 17 review's CPU peak at 30 s, 10.17 GB, which is 4.7 % above the 9.715 GB of the run here at the same length (another run of the same quantity, torch not recorded), so both rows are in and the fit bounds both; the H100 device peak above the allocation after the call (job 33718896, torch 2.11, `peak - allocated`) at 5, 10, 15, 16, 20, 30, 45 and 60 s: 0.671, 1.331, 1.998, 2.226, 3.256, 6.641, 13.936 and 23.876 GB; and the Linux x86-64 CPU peak (job 33729890, an `ou_bcs_normal` node, the env's torch 2.11 CPU wheel, `benchmarks/sepformer_peak.py` in the `cpu-peak` tier of the ORCD step) at 5, 10, 20, 30, 45 and 60 s: 0.836, 1.288, 3.227, 6.657, 13.947 and 23.888 GB. The Linux CPU peaks are under the model at every length, so no refit followed, and they agree with the CUDA peaks (within 0.5 % from 30 s); there is no Linux CPU row at 15 and 16 s, so the step is seen on macOS only. The CPU peak is linear in the segment up to 15 s, then steps by 1.7 GB between 15 and 16 s and follows a steeper curve (the inter-chunk attention grows with the square of the segment); CUDA has no step. One quadratic cannot follow a step, so the model is an upper envelope: it overestimates the CPU by 41 % at 10 s and 60 % at 15 s and by 0 to 2 % from 16 to 30 s, and the CUDA peaks by 1.3 to 1.9 times. One set serves every device, so the segment, which decides the output, does not depend on the device. Validated range: macOS CPU 1 to 30 s, Linux CPU and H100 CUDA 5 to 60 s; beyond them (the limit is 156 s, where the model gives 166 GB) it is an extrapolation, and a CUDA fit of the 20 to 60 s peaks (about `0.044 s + 0.00589 s^2`) stays under it to that limit. `test_cpu_peak_of_one_segment_with_real_weights` measures the CPU peak at 5, 10, 20, 30, 45 and 60 s in the env of the backend on whatever host runs it and fails when one exceeds the model, and `test_cuda_peak_of_one_segment_with_real_weights` does the same on CUDA at 5 to 60 s; a failure means the new rows are added and the model refitted, which `fit_envelope` does from the file. `default_budget_gb` 2.0 (the data file; `DEFAULT_MEMORY_BUDGET_GB`) is the per-worker budget above the weights ruled for the Task 17 span limits (about 2 GB), so that several workers share a 16 GB host or a GPU shared with other jobs. By the model it gives a segment of 146 092 samples (9.13 s); the measured peak at 10 s, 1.59 GB, would fit, the envelope puts it at 2.24. The budget is memory above the loaded model: a host adds the weights (0.56 GB resident on CPU). The 10 s default of the first fix round gave way to this budget on 2026-12-17 (owner decision: enhancement takes as much audio as fits a memory budget, unless SepFormer limits it).

The limit of SepFormer itself. The model encodes with kernel 16 and stride 8, cuts the frames into chunks of `K` 250 overlapping by half and runs a transformer over the chunks (the inter-chunk sequence, of length `S`) and one over each chunk. Both transformers add SpeechBrain's sinusoidal `PositionalEncoding`, whose table holds `POSITION_LIMIT` 2500 positions (`max_len` default; it returns `pe[:, :n]`, so a longer sequence does not broadcast and fails). The intra-chunk sequence is `K`, so only `S` is bounded. `inter_chunks(n)` is the model's own `S` for `n` samples (frames `(n - 16) // 8 + 1`, padded by the model's `_padding`, then doubled by the overlap), checked against `_Segmentation` of the pinned model at 16, 17, 1 000, 1 008, 2 008, 3 000, 3 008, 16 000, 160 000, 2 000 000, 2 499 007 and 2 499 008 samples (2, 2, 2, 4, 4, 4, 6, 18, 162, 2 002, 2 500 and 2 502); `PositionalEncoding(256)` applied to 2 501 positions returned 2 500. The longest segment is the largest `n` with `inter_chunks(n + 15) <= 2500`, 2 498 992 samples (156.19 s), where the 15 is the longest tail that joins the segment before it. By the memory model that segment needs 166 GB, so only a budget beyond that reaches the limit, and a `segment_s` over it is refused. `load` refuses a model whose encoder kernel and stride or masknet chunk length differ from 16, 8 and 250, the values the limit is derived for. The model card (README at the pinned commit) states no length or duration limit.

An item longer than its segment is cut where 1.x, at 60 s, did not (unless `segment_s` is 60), so the two differ throughout the item: SepFormer's attention spans the whole segment and the peak gain is computed over the whole item. On 20 s of noisy audio, whole against two 10 s segments, the output differs by 1.2 to 2.1 % in seconds 3 to 8, 8 to 13 % in seconds 0 to 2 and 3 to 73 % in seconds 10 to 16; the parity runs both sides at the same segment (the golden takes it in seconds as an argument, 1.x rounds the segment to samples as 2.x does), at the default budget's 9.13 s, which holds each utterance, and at a 0.5 GB budget's 2.74 s, which cuts each into two or three. A last segment under `MIN_INPUT_SAMPLES` joins the one before it; 1.x appended such a tail unenhanced. `ENCODER_KERNEL_SAMPLES` 16 is `kernel_size` of the encoder in the model's `hyperparams.yaml`, the shortest audio it convolves, so `min_input_ns` is 1 ms and a segment is never shorter. `DEFAULT_SILENCE_PEAK` 1e-4, about -80 dBFS, is 1.x's `silence_threshold`: SepFormer can return speech-shaped output for silence, so an input whose peak is under it returns exact silence. The output is limited to the input's peak by a gain of at most 1, never amplified, as 1.x did, because the model's output scale is arbitrary and can exceed full scale; an output of zero peak is returned as it is. The model loads float32, the dtype of the 1.x parity reference (`benchmarks/enhance_scene_golden_1x.py` records it). 1.x's other SpeechBrain route, `SpectralMaskEnhancement` (MetricGAN+ and MTL-mimic), is not carried and stays an open member. `residual` is not declared (owner decision 33).

## packages/senselab/src/senselab/audio/tasks/scene_quality/brouhaha.py (Task 17)

`FRAME_STEP_SAMPLES` 270 and `RECEPTIVE_FIELD_SAMPLES` 991: the frame step and receptive field of the SincNet front end the pyannote segmentation models share (strides 10 × 3 × 3 × 3, 16.875 ms and 61.9 ms at 16 kHz), which Brouhaha's own model reports as `receptive_field.step` and `.duration`; the load refuses a model whose step is not a whole number of samples or whose field is not 991, so rows are never placed on a grid the model does not have. A row is the step cell centred on the middle of its frame's receptive field, `k × step + field / 2`, clamped to the audio, so the last ends with it and a tail row may have no width (`brouhaha-frame-times.md`); 1.x read frame `i` as the cell `[i × step, (i + 1) × step)` (`BrouhahaFrames.mean_in_window`). Brouhaha's sliding inference tiles an audio shorter than its 6 s window, so a model returns frames for audio of any length, measured as `ceil(n / 270)` frames, the step cells of the audio, at most lengths and one more at some (96 000, 96 120, 216 000, 240 000, 288 000 and 432 000 samples among them): that frame starts at or past the audio's end and reads only padding, so it is dropped, and a model returning fewer frames than step cells or more than one extra fails the item. 1.x kept the extra frame at those lengths, so 2.x has one row fewer there; `min_input_ns` is one receptive field, the least audio a frame reads whole, and 1.x refused nothing. The columns are `vad` (probability), `snr` (dB) and `c50` (dB), the model's three outputs in its order; a value that is not finite fails the item. The checkpoint is downloaded at the pinned commit and built from that local file; 1.x passed the model name and relied on a staged cache.

## scripts/data/license_policy.yaml (Task 17)

### brouhaha, antlr4-python3-runtime

`brouhaha` 0.9.0 is built from a git commit, so the lock carries no version to read its metadata by; its wheel ships `dist-info/licenses/LICENSE`, the MIT License, recorded manually on 2026-12-15. `antlr4-python3-runtime` 4.9.3 (a pyannote 3.x dependency, built from its sdist) names the license `BSD` with no version; the ANTLR project's `LICENSE.txt` at tag 4.9.3 is the BSD 3-clause license, recorded manually on 2026-12-15.

## packages/senselab/src/senselab/data/catalogue.yaml (Task 19)

### Qwen/Qwen3-ASR-1.7B, drivendata/pasketti-word, Qwen/Qwen3-ForcedAligner-0.6B, facebook/mms-1b-all, drivendata/pasketti-phonetic

The five models of `qwen-asr` (`audio.speech_to_text`), `qwen-aligner`, `mms` and `pasketti-phonetic` (`audio.align`), pinned by the commit the hub reported on 2026-12-16 (7278e1e70f…, 7756647568…, c7cbfc2048…, 3d33597edb…, 675dfe392a…). None of the five repositories ships a license file (each holds a README, configs, a tokenizer or vocabulary and weights), so each license is its README's `license:` field at the pinned commit, recorded `hf-card`, verified 2026-12-16: `apache-2.0` for the two Qwen3 models, `cc-by-nc-4.0` for MMS-1B-All (commercial use not granted) and `bigcode-openrail-m` for the two child-speech models, recorded `LicenseRef-bigcode-openrail-m`. `drivendata/pasketti-word` is a model of the `qwen-asr` backend (the second of its two); the Qwen3 aligner is a model of `qwen-aligner` and also the companion `qwen-asr` loads for word times, which the worker pins by the same commit (`ALIGNER`, tied to this entry by a test).

`max_input` is the longest span of one segment a worker places, each under a budget of 4 GB of resident memory above the loaded weights, so one worker stays inside about 8 GB with the largest weights (MMS-1B-All, 3.9 GB in float32) and a 16 GB host runs two. One CPU pass on this Mac, real weights, a loaded machine (an upper bound), peak resident GB and seconds, each length in its own process:

| model | weights (GB) | 15 s | 30 s | 60 s | 120 s | 180 s | 240 s | 300 s |
|---|---|---|---|---|---|---|---|---|
| Qwen3 aligner | 6.2 loaded | 0.8 s | 2.2 s | +0.15 GB | +1.5 GB | +3.2 GB (18 s) | | +12.6 GB (36 s) |
| MMS-1B-All | 3.9 | +1.2 GB | +2.0 GB | +3.5 GB (7 s) | +6.1 GB | | +9.8 GB (59 s) | |
| pasketti-phonetic | 1.3 | +1.3 GB | +2.2 GB | +5.4 GB | +16.6 GB | | not run | |
| Qwen3-ASR, untimed, one chunk at a time | 9.0 loaded | | +1.1 GB (28 s) | +1.95 GB (62 s) | +3.7 GB (134 s) | | not run | |

The memory grows faster than the span for the Qwen3 aligner and pasketti-phonetic and about in step with it for MMS-1B-All and Qwen3-ASR. The Qwen3 aligner takes 180 s (+3.2 GB, and the length its library hands the aligner at most, `MAX_FORCE_ALIGN_INPUT_SECONDS`; its card says five minutes, which is +12.6 GB); MMS-1B-All 60 s (+3.5 GB; 120 s is +6.1 GB); pasketti-phonetic 30 s (+2.2 GB, and the length it was trained on: its card says clips of at most 30 s, and for best results 60 s or less, which is +5.4 GB). The 240 s pasketti-phonetic pass was stopped when swap had grown 3.2 GB over its start, the run's stop rule being 4 GB. Qwen3-ASR (and `drivendata/pasketti-word`, the same architecture) takes 120 s (+3.7 GB; the 240 s pass was not run, at the table's rate it is about +8 GB). The library runs the chunks of an item in one batch (up to 32 by default), so the worker sets `max_inference_batch_size` 1 and an item of at most 120 s is one chunk (the library cuts at 180 s with times, 1200 s without). A span longer than the limit is a content fault naming the limit and saying to segment the audio first (for example by voice activity detection) and give each segment its span; only a segment that names no span fails its item, one with a span is left unplaced and the others are placed. The ORCD step measures the CUDA peaks.

## packages/senselab/src/senselab/data/env_locks/inputs.yaml (Task 19)

### envs.qwen-asr

Python 3.12 and the `torch>=2.8,<2.9`, `torchaudio>=2.8,<2.9` and `numba>=0.60` pins are 1.x's (`_QWEN_PYTHON`, `_QWEN_REQUIREMENTS`): `qwen-asr` 0.0.6 pulls `transformers` 4.57.6, `gradio` and `nagisa`, and without a floor on `numba` uv backtracks `librosa` to an `llvmlite` with no 3.12 build. The lock resolves them at the `exclude_newer` cutoff 2026-10-02 (the other envs'). One env holds the `qwen-asr` backend and the `qwen-aligner` backend; the library's vLLM engine (`qwen-asr[vllm]`) is not in it (R-372).

## scripts/data/license_policy.yaml (Task 19)

### sets

`gpl-3-only`: the one id `GPL-3.0-only`, which the `env-lock/qwen-asr` entry allows for `soynlp` (below). It is a set of its own, not `copyleft-ok`, so the one lock that needs it does not also admit the GPL-2.0, GPL-3.0-or-later and AGPL ids `env-lock/praat` allows.

### distributions

`env-lock/qwen-asr` allows what `env-lock` does and `gpl-3-only`, because the lock holds `soynlp` 0.0.493, a dependency of `qwen-asr` that the aligner imports for Korean text. The env is isolated: a worker process imports it and no senselab distribution links it. Any other lock, and the three published distributions, fail a GPL-3.0-only package.

### manual

`soynlp` 0.0.493: its wheel ships no license file, its `License` field reads UNKNOWN, and its trove classifier names `GNU General Public License v3 (GPLv3)`; the classifier does not say "or later", so the record is `GPL-3.0-only`, dated 2026-12-16.

## packages/senselab-core/src/senselab_core/runtime/data/spdx_licenses.yaml (Task 19)

### LicenseRef-bigcode-openrail-m

A group of its own: the BigCode OpenRAIL-M license a hub card names `bigcode-openrail-m`, with no license file in the repository. It is use-based, so the grant depends on behavioural restrictions its text states and the card does not reproduce; commercial use is unknown and a redistribution keeps the notice, as for `LicenseRef-openrail` (R-371).

## packages/senselab/src/senselab/audio/tasks/speech_to_text/qwen_asr.py (Task 19)

`BATCH_SIZE` 1: the library runs the chunks of an item, and the pieces it aligns, in batches of up to 32, so an item of minutes would put several chunks through one pass; at 1 the memory is that of one chunk, inside the 4 GB budget up to 120 s (`MAX_INPUT_SAMPLES`, in the catalogue as `max_input`). A cut-off answer is looked for in every row of every call of an item, a row being cut off when it has `max_new_tokens` generated tokens and none of them an end token (the pad is an end token, so a row that ended is padded with one). `MAX_NEW_TOKENS` 512 is the library's own `max_new_tokens` and 1.x's, which loaded it with the library's default: an answer that reaches it with no end token fails the item (1.x returned the cut text), found by wrapping the model's `generate` and reading its last token. `MIN_INPUT_NS` 12 562 500 (201 samples at 16 kHz): the audio features reflect-pad 200 samples on each side, so 200 samples fail (`Padding size should be less than the corresponding input dimension`) and 201 run; the env test sweeps six lengths around the boundary on the pinned processor. The aligner's step, 80 ms, is its config's `timestamp_segment_time`; the worker reads it from the loaded aligner and the env test reads it from the pinned config. The models load in float32, the default of the `transformers` 4.57.6 that 1.x ran on CPU and CUDA (1.x's float16 MPS settings are not carried: MPS is not a declared device). `LANGUAGES` are the 28 of the library's 30 that have an ISO 639-1 code (Cantonese and Filipino have none), as the library names them; `qwen_aligner.LANGUAGES` are the 10 of the aligner's 11 with one, read from the pinned config by the env test.

## packages/senselab/src/senselab/audio/tasks/forced_alignment/ (Task 19)

`RECEPTIVE_FIELD_SAMPLES` 400 and the step of 320 samples (20 ms at 16 kHz) of `mms` and `pasketti-phonetic` are those of the convolutional feature encoder both models share (kernels 10, 3, 3, 3, 3, 2, 2 and strides 5, 2, 2, 2, 2, 2, 2: the field is 1 + the sum of (kernel - 1) times the strides before it, the step their product); the step is read from the loaded model's `conv_stride` and the env tests read both from each pinned config, so a frame is never placed on a grid the model does not have. 1.x stretched `duration / frames` per segment instead of using the step, which differs from it by under one frame at every length. `MIN_INPUT_NS` of `mms` is the receptive field, the least audio with a frame; no minimum is declared, since text needs a frame for each character. `ctc.py` finds the likeliest CTC path (`align`, see "Search of `mms`" below), in numpy so that it imports in any env; it began as the trellis of 1.x (derived from WhisperX, whose BSD notice it carries); a word's span is from the first frame of its first character to the last frame of its last, and a character the adapter's vocabulary lacks is dropped from the target. The MMS adapters are 1.x's `ISO_1_TO_3` minus Japanese and Chinese, which 1.x romanised with `uroman` (R-373), with the names of the Norwegian and Urdu adapters corrected. `MARGIN_SAMPLES` 8000 (0.5 s) and `NOISE_RMS` 1e-4 are shared by the three backends (`common.window`): a segment is decoded among up to 0.5 s of the audio on each side, the words found in that window are in samples of the audio, and `common.confine` keeps what is the segment's. A word that reaches across the segment's edge, or has no length, keeps its text and has no span (a part of it that lies inside the segment keeps its own); a word wholly in the context is the transcript's own word for a forced aligner (`mms`, `qwen-aligner`), which keeps it with no span, and a word the recogniser heard (`pasketti-phonetic`) that is no part of the segment, which drops it; every other word is in samples of the segment. The words `confine` leaves without a span are counted in one note of their segment, which names none. `pasketti-phonetic` pads the window with noise of rms 1e-4, from a fixed seed, where the recording ends; `mms` and `qwen-aligner` take the real context only, which ends where the recording does. `pasketti-phonetic` emits a phone at the first and the last frame of its window wherever the speech is, so the first phone of a recording lies in the noise before it and joins the first word, which then reaches into the margin and has no span; so has the last word of a recording. The margin and the noise were chosen with the margin's frames set to blank, when the first and last word were placed from their own phones, as follows. Measured on the three fixture utterances with a second of silence added before, after or both, and the silence cut to one frame of the speech (seven variants each), the pasketti-phonetic first start and last end against MMS-1B-All's on the same variant, worst over utterances and variants, in 20 ms frames, and against its own shift (the variant's time minus the original's minus the silence moved):

| context, noise rms | vs MMS first start | vs MMS last end | own shift, start | own shift, end | median vs MMS |
|---|---|---|---|---|---|
| none | 79 | 28 | 50 | 28 | 12.0 |
| 0.25 s, 1e-4 | 6.5 | 4.5 | 0 | 5 | 2.5 |
| 0.25 s, 1e-3 | 6.5 | 4.5 | 7 | 3 | 1.5 |
| 0.5 s, 1e-4 | 6.0 | 4.0 | 5 | 2 | 1.0 |
| 0.5 s, 1e-3 | 6.0 | 5.0 | 7 | 3 | 1.0 |
| 1.0 s, 1e-4 | 6.0 | 5.0 | 5 | 2 | 2.0 |
| 1.0 s, 1e-3 | 6.0 | 5.0 | 7 | 2 | 1.0 |

No setting meets 2 frames of MMS: the 6.0 frames at the start of the chosen setting are the size of the phone the margin took (the first word was placed from its second phone), not MMS's own movement. The setting with the smallest worst case against MMS, the smallest shift of its own and the smallest median is 0.5 s and 1e-4, which is kept. With the words that reach into the margin left without a span instead, the largest difference between the start of a `pasketti-phonetic` word and the start of the MMS word at the same index (the counts agree, 8, 9 and 17, on the three utterances and on every variant), over the first and last word excepted, is 3.25 frames, and `EDGE_FRAMES` is 4; an MMS word ends where the next one starts, so of the ends only the last word's is compared. On spans cut inside the first words of `6930-75918-0000` (frames 45-175, 35-72 and 0-70 of 20 ms; MMS's CONCORD is frames 29 to 61, RETURNED 63 to 83), a word the span cuts has no span in all three backends and every other word is placed inside the span: `mms` within 1 frame of MMS's words (`CUT_FRAMES` 1), `qwen-aligner` within 6 frames, one step of its 80 ms grid and the largest of its words differing from MMS's (`CUT_FRAMES` 6), `pasketti-phonetic` within 4 (`CUT_FRAMES` 4). In the first span `pasketti-phonetic` also leaves the last word (TENTS) without a span, the recording ending in it, and in the third the first, CONCORD, which starts at the recording's start; no other backend does. With the text of the whole utterance and spans that start after CONCORD (frames 62-175 and 70-175), `mms` keeps CONCORD with no span (RETURNED too from 70, which it places at 63-83 in the context) and places the rest within 1 frame of MMS. The Qwen3 aligner gives a word no length on the clean, uncut utterance as well: PLACE 112-112, and stretches the word before it, ITS, to 88-112 where MMS has 90-97 (1.x does the same, PLACE 2.24-2.24 s); the cause is the aligner's own, not text that does not match the audio. A word of no length is no placement, so it has no span, nor have the words that share its boundaries unless the model itself gave the times of both (`Word.own`, see "Words of no length" below; the times of `qwen-asr` are never known to be), and they are named in a note (`unspan_collapsed`, applied by `confine` to an aligner and to the word times of `qwen-asr`, which do not pass through it). In the two spans `qwen-aligner` keeps CONCORD, RETURNED, ITS, PLACE and AMIDST with no span (TO too from 70) and places TO, THE and TENTS within 6 frames; `WHOLE_FRAMES` is retired. The parity comparison requires a word 1.x gives no length to have no span, and lets a neighbor of it have none (ITS and PLACE in the first utterance). The Qwen3 aligner's 24 frames at the start and 32 at the end, when the audio was cut to a frame of the speech, were a word cut by an edge, which it now leaves without a span when the edge is a segment's; it and `mms` are not padded at a recording's end, so a recording that ends in a word has the word placed as it was. `DTYPE` float32 is the one precision `pasketti-phonetic` runs in: its card says WavLM's relative position bias gives NaNs in half precision, so the backend's `dtype` param admits no other value and the load refuses a model that is not float32.

### Words of no length of `qwen-aligner`

For every word the model gives a start and an end on its 80 ms grid, each chosen alone. The library then looks for the longest series of times that do not decrease and replaces every other time by one near it (`fix_timestamp`, run by its `align`, so by 1.x too). A word can thus have no length because the model gave one time twice, or because the library made it so. No word is without an entry. 1.x kept every one of these times.

Measured on the 9,467 words of 480 LibriSpeech clips (dev-clean and dev-other) and the 7,118 words of all speakers of three AMI meetings (ES2004a, IS1009a and TS3003a) from the table microphone, in segments of about 10 s. The error is that of the start and the end of the word against the reference, median / 95th percentile in seconds; "outside" is the share of the words wholly outside their time widened by 0.3 s:

| | LibriSpeech words | start | end | meeting words | start | end | outside |
|---|---|---|---|---|---|---|---|
| times of the model, no neighbor of no length | 94.6 % | 0.02 / 0.07 | 0.02 / 0.07 | 58.9 % | 0.04 / 0.25 | 0.05 / 0.90 | 2.0 % |
| a time the library made, no neighbor of no length | 0.7 % | 0.04 / 0.13 | 0.02 / 0.10 | 4.2 % | 0.15 / 1.08 | 0.12 / 1.24 | 15.2 % |
| beside a word of no length, both with the times of the model | 2.8 % | 0.04 / 0.07 | 0.03 / 0.06 | 3.1 % | 0.04 / 0.45 | 0.04 / 0.73 | 3.1 % |
| beside a word the library gave no length | 0.2 % | 0.02 / 0.07 | 0.06 / 0.25 | 8.5 % | 0.08 / 1.31 | 0.14 / 1.38 | 13.2 % |
| beside a word of no length, with a time the library made | 0 | | | 1.5 % | 0.25 / 2.06 | 0.32 / 2.42 | 29.1 % |
| no length, from the model | 1.6 % | 0.03 / 0.09 | 0.05 / 0.07 | 6.4 % | 0.08 / 1.24 | 0.08 / 1.23 | |
| no length, from the library | 0.2 % | 0.10 / 0.30 | 0.04 / 0.08 | 13.8 % | 0.28 / 2.23 | 0.23 / 1.96 | |
| across the edge of the segment | 0 | | | 3.6 % | 0.42 / 0.97 | 0.30 / 1.13 | |

So a neighbor keeps its time when the model gave the times of both words, which are as good as those of other words, and loses it when the library made one of them. The words without a time go from 4.8 % to 2.0 % of the read ones and from 36.9 % to 33.7 % of those of the meetings. The rest come from the model: words shorter than its step (46 % of those under 0.08 s in the meetings have no length, 17 % of those over 0.16 s) and times out of order, more often where people talk at once (34 % against 16 %).
A time the library made for a word that has a length is kept, and a note of the item, `changed_times`, counts such words and has their spans. With them 66.3 % of the words of the meetings have a time, and 2.9 % of those are wholly outside it by more than 0.3 s; without them it would be 62.0 % and 2.0 %. Dropping them would silence more whole segments, and `expand_to_neighbors` covers most of the error.

More words with a time make a narrow mask narrower. The mask of each of the 7,118 words alone, before and after the neighbors kept their time; "others" is the other words silenced for each word masked:

| `expand_to_neighbors` | `pad_s` | audible in part | wholly outside the mask | others |
|---|---|---|---|---|
| off | 0 | 28.0 to 29.0 % | 2.92 to 3.15 % | 7.2 to 6.6 |
| off | 0.3 | 10.0 to 10.5 % | 1.53 to 1.63 % | 9.1 to 8.5 |
| on | 0 | 6.6 to 7.0 % | 1.19 to 1.28 % | 9.4 to 8.5 |
| on | 0.3 | 2.3 to 2.4 % | 0.67 to 0.69 % | 11.6 to 10.8 |

### Input of `mms`

The pinned `preprocessor_config.json` says `do_normalize: true`: the model expects recordings shifted to mean 0 and scaled to variance 1. The worker loads the checkpoint's own `Wav2Vec2FeatureExtractor` and applies it to the window it decodes. 1.x, and version 4 of the backend, gave the model the samples as recorded.

Measured on 2026-12-27 on an H100, at the recorded level and with the samples times 0.1 (20 dB quieter) and 0.01 (40 dB): 480 utterances of LibriSpeech dev-clean and dev-other with the public forced-alignment times, 83 excerpts of AMI meetings with the corpus's word times, each from a headset and from a table microphone, and 600 FLEURS test sentences in 25 languages, alone and as 300 pairs joined with a second of silence. Share of words whose start or end moves by more than 20 ms (one frame), and by more than 100 ms:

| | words | unscaled to scaled, as recorded | unscaled, 20 dB quieter | unscaled, 40 dB quieter | scaled, 20 dB quieter | scaled, 40 dB quieter |
|---|---|---|---|---|---|---|
| LibriSpeech dev-clean | 10,370 | 0.4 %, 0.0 % | 0.8 %, 0.1 % | 17.2 %, 5.6 % | 0, 0 | 0.03 %, 0 |
| LibriSpeech dev-other | 8,564 | 0.8 %, 0.1 % | 1.7 %, 0.1 % | 16.9 %, 1.8 % | 0, 0 | 0.1 %, 0.04 % |
| AMI, headset | 2,874 | 8.4 %, 3.5 % | 22.8 %, 9.3 % | 71.0 %, 54.7 % | 0.2 %, 0.03 % | 2.2 %, 1.1 % |
| AMI, table microphone | 2,874 | 28.0 %, 15.9 % | 60.7 %, 43.5 % | 97.6 %, 94.0 % | 7.4 %, 5.3 % | 14.1 %, 8.8 % |
| FLEURS, 25 languages | 50,300 | 6.9 %, 4.0 % | 18.8 %, 13.1 % | 57.5 %, 45.4 % | 0.2 %, 0.1 % | 1.9 %, 0.9 % |

By language, unscaled to scaled as recorded, more than 20 ms: Vietnamese 34.0 %, Arabic 25.7 %, Hindi 24.5 %, Ukrainian 22.7 %, Spanish 11.0 %, Russian 10.3 %, English 8.1 %, Hebrew 7.2 %, the other 17 under 2 %.

Mean distance to the known times in ms, unscaled and scaled:

| | as recorded | 20 dB quieter | 40 dB quieter |
|---|---|---|---|
| LibriSpeech dev-clean | 62.7, 63.7 | 63.4, 63.7 | 116.7, 63.6 |
| LibriSpeech dev-other | 68.1, 69.3 | 67.8, 69.3 | 66.6, 69.3 |
| AMI, headset | 91.4, 82.9 | 89.8, 83.1 | 985.1, 82.8 |
| AMI, table microphone | 181.0, 135.9 | 358.0, 143.7 | 2715.0, 144.3 |

What still moves is the extractor's floor: it adds 1e-7 to the variance, which counts in very quiet recordings. Without the floor at most 0.1 % of the words move by more than 20 ms at 40 dB quieter. The model's own preprocessing is kept.

On the three utterances of `align_parity_test.py` the scaled and the unscaled input place every boundary within one frame of each other, so the bound against 1.x is unchanged. Of the first 200 of LibriSpeech test-clean, 26 have a boundary more than one frame away, the farthest 10 frames.

`LANGUAGES` names the adapters as the model's `vocab.json` does: `nob` for `no` (there is no `nor`) and `urd-script_arabic` for `ur`, which has an adapter for each script. With `nor` and `urd` every recording in the two languages failed; with these names all 36 recordings of each are aligned.

### Search of `mms`

The search is the standard one for CTC, as in torchaudio's `forced_align` and in `ctc-forced-aligner`: a character may hold several frames, and blanks lie between characters and belong to none. In addition the path may hold the word delimiter `|` before the first character and after the last. Version 5 and 1.x let a character last one frame, gave the blanks after it to it, and began the path at the frame where the last character scored best.

The reason is what the adapters emit in silence. In a second of silence between two FLEURS sentences, Arabic, Spanish, Vietnamese, Hindi, Russian and Ukrainian give `|` 0.83 to 1.0 and blank 0.17 or less; the other 21 languages measured give blank 0.99 or more. The old search paid for each such frame with a blank near 0, so ending before the pause won. The standard search holds `|` between words, but not after the last one, where the text has none; hence the optional `|` at both ends. It is optional because the other languages do not emit it there, and so that a short segment needs no more frames than before.

Measured on 2026-12-27 on the same stored emissions (version 5 of the input), for the old search, the standard one, and the standard one with `|` at the ends, which is the one used:

| FLEURS | old | standard | used |
|---|---|---|---|
| words in the wrong one of two joined sentences, six languages, of 3,293 | 1067 | 0 | 0 |
| the same, 21 languages, of 10,463 | 211 | 5 | 5 |
| last word ends over 200 ms from the last letter the model hears, six languages, of 216 recordings | 130 | 214 | 3 |
| the same, 21 languages, of 756 | 30 | 26 | 20 |

Against known times; "better" and "worse" count words that move by more than 20 ms towards or away from them, old to used:

| | words | starts over 200 ms off: old, standard, used | starts better, worse | ends over 200 ms off: old, standard, used | ends better, worse | length of pauses of 0.5 s or more, median share: old, standard, used |
|---|---|---|---|---|---|---|
| LibriSpeech dev-clean | 5,185 | 0.6, 0.6, 0.6 % | 0, 2 | 7.2, 1.5, 1.5 % | 795, 1360 | 0.07, 1.27, 1.27 (70) |
| LibriSpeech dev-other | 4,282 | 0.5, 0.5, 0.5 % | 4, 6 | 8.4, 1.3, 1.3 % | 876, 1019 | 0.08, 1.27, 1.27 (89) |
| two utterances, 1 s between | 2,445 | 0.5, 0.5, 0.5 % | 1, 5 | 9.9, 1.5, 1.5 % | 509, 622 | 0.03, 1.13, 1.13 (116) |
| two utterances, 5 s between | 2,445 | 0.5, 0.5, 0.5 % | 1, 5 | 9.9, 1.5, 1.5 % | 515, 625 | 0.01, 1.04, 1.04 (116) |
| six words in the text that are not in the sound | 2,445 | 1.0, 0.7, 0.7 % | 13, 6 | 6.9, 1.7, 1.7 % | 433, 626 | 0.07, 1.25, 1.25 (36) |
| an utterance in the middle that the text lacks | 2,445 | 28.7, 8.3, 8.3 % | 670, 78 | 34.8, 9.1, 9.1 % | 1037, 515 | not a pause |
| utterances before and after that the text lacks | 1,135 | 67.3, 36.4, 28.5 % | 735, 70 | 68.5, 36.9, 29.2 % | 796, 184 | 0.06, 1.26, 1.26 (18) |
| AMI, headset | 1,437 | 3.8, 2.9, 2.9 % | 30, 6 | 5.4, 17.7, 17.7 % | 228, 404 | none |
| AMI, table microphone | 1,437 | 8.7, 6.0, 5.8 % | 90, 30 | 11.3, 19.2, 19.2 % | 338, 354 | none |
| AMI, headset, overlapping speech | 2,252 | 6.6, 3.3, 3.3 % | 100, 20 | 9.1, 19.2, 19.2 % | 385, 636 | none |
| AMI, table microphone, overlapping speech | 2,252 | 19.8, 16.4, 16.6 % | 237, 127 | 23.4, 26.4, 26.5 % | 642, 560 | none |
| AMI, headset, with pauses | 555 | 3.8, 3.2, 3.2 % | 6, 3 | 8.5, 21.8, 21.8 % | 116, 156 | 0.02, 1.19, 1.19 (17) |
| AMI, table microphone, with pauses | 555 | 5.9, 5.4, 5.4 % | 9, 4 | 9.9, 21.6, 21.6 % | 135, 146 | 0.02, 1.07, 1.07 (17) |

The rise of ends over 200 ms off on AMI (5.4 to 17.7 % and 11.3 to 19.2 %) is partly explained by its reference. In the word files of its three meetings used here (ES2004a, IS1009a, TS3003a; all four speakers), 7,106 pairs of consecutive words of a speaker, punctuation left out, have no gap in 6,421 cases, 0.4 s or more in 685, and nothing in between: a word lasts through a short pause. On the headset, 255 of 1,437 words end over 200 ms before the reference, 238 of them with a start within 200 ms; in 72 % of the 238 the part left over is at least 10 dB quieter than the word, and in the other 28 %, about 5 % of all words, it is not, so these ends may be wrong. For the table microphone it is 10 % of 226, where the noise hides the difference.

How far a word lies inside its reference, in ms at the 50th, 95th and 99th percentile, from the same stored output:

| | words | end early | start late |
|---|---|---|---|
| LibriSpeech dev-clean and dev-other, all words | 9,467 | 40, 140, 210 | 60, 130, 180 |
| before a pause of 0.5 s or more | 159 | 90, 180, 220 | 70, 140, 1030 |
| before a pause of 0.2 to 0.5 s | 463 | 100, 210, 320 | 70, 120, 200 |
| last word of a recording | 480 | 110, 210, 310 | 70, 120, 150 |
| words of one letter | 350 | 10, 60, 250 | 60, 150, 210 |
| AMI, headset, all words | 1,437 | 30, 810, 1570 | 60, 140, 360 |
| AMI, table microphone, all words | 1,437 | 20, 780, 1500 | 70, 170, 640 |

Only one word of one letter stands before a pause of 0.5 s or more, so that case is not measured; the 21 words of one to three letters there have 100, 190 and 230. In AMI 17 words stand before such a pause: the median is 210 ms on the headset and 90 on the table microphone. A character is emitted for a frame or two and not for its whole sound; no correction is added.

Share of words of which more than 5 ms stays outside the mask, on either side, without the 20 ms that `audio.redact` adds for the time step:

| | words | `pad_s` 0.1 | 0.2 | 0.3 | 0.5 | with the words beside it, 0.1 | the same, 0.3 | the same, 0.3, first and last word to the recording's edge |
|---|---|---|---|---|---|---|---|---|
| LibriSpeech, all words | 9,467 | 20.5 % | 1.7 % | 0.4 % | 0.1 % | 4.2 % | 0.1 % | 0 |
| before a pause of 0.5 s or more | 159 | 45.9 % | 3.8 % | 1.3 % | 1.3 % | 1.9 % | 0 | 0 |
| AMI, headset | 1,437 | 34.0 % | 18.9 % | 14.4 % | 10.2 % | 5.0 % | 1.5 % | 0.3 % |
| AMI, table microphone | 1,437 | 36.8 % | 20.8 % | 16.0 % | 10.9 % | 5.9 % | 2.4 % | 1.2 % |
| AMI, headset, overlapping speech | 2,252 | 34.1 % | 20.6 % | 15.5 % | 10.7 % | 5.6 % | 2.3 % | 0.4 % |
| AMI, table microphone, overlapping speech | 2,252 | 43.8 % | 29.4 % | 22.1 % | 15.5 % | 13.0 % | 7.4 % | 5.7 % |

The last three columns mask from the start of the word before to the end of the word after, as a span over the three words does. The first and last word of a recording have no such neighbor on one side, and there only `pad_s` widens the mask: with 0.3 a part of the last word stays in 1.0 % of 480 recordings of LibriSpeech, and in 19.3, 16.9, 26.7 and 24.7 % of the 83, 83, 150 and 150 of AMI, in the order of the table. A span is over text and cannot reach the recording's edge; a second run on the output, with a `pad_s` as long as the way to the edge, can, and the last column has it. In AMI the reference makes these shares larger than they are, by an unknown part. Each transcript measured holds one speaker's words, so a neighbor in the text that another speaker says is not measured; it can start earlier than the word, and then the mask ends only `pad_s` after it. `expand_to_neighbors` therefore takes the neighbors in time.

`expand_to_neighbors` of `audio.redact` masks from the end of the word before to the start of the word after, or to the recording's edge, and needs no second run. Measured on 2026-12-28 with the tool itself, on the same words and stored word times, each word masked alone. The share of words of which more than 5 ms stays outside the mask, with the 20 ms that the tool adds for the time step:

| | words | `pad_s` 0.1 | 0.3 | with `expand_to_neighbors`, 0.1 | 0.3 | mask with 0.3, median and 95th percentile: without, with |
|---|---|---|---|---|---|---|
| LibriSpeech | 9,467 | 11.6 % | 0.3 % | 0.03 % | 0 | 0.78, 1.12 s; 1.04, 1.68 s |
| AMI, headset | 1,437 | 28.4 % | 13.8 % | 1.3 % | 0.6 % | 0.76, 1.04 s; 1.00, 2.28 s |
| AMI, table microphone | 1,437 | 29.8 % | 15.0 % | 3.9 % | 2.1 % | 0.76, 1.08 s; 1.00, 2.22 s |
| AMI, headset, overlapping speech | 2,252 | 28.7 % | 14.9 % | 1.9 % | 0.7 % | 0.76, 1.04 s; 1.00, 2.23 s |
| AMI, table microphone, overlapping speech | 2,252 | 37.6 % | 21.3 % | 14.2 % | 9.2 % | 0.76, 1.16 s; 1.00, 2.12 s |

Without the 20 ms the shares for `pad_s` alone are those of the table before, and with `expand_to_neighbors` at 0.1 they are 0.04, 1.4, 4.0, 2.2 and 14.6 %. What stays has a wrong time of the word or of one near it. A neighbor with no duration or no letter does not end a mask, nor does a segment without words: its span is not known to start where speech starts. Transcripts that hold the words of several people were not measured.

With `pad_s` 0.3 and the 20 ms, from the same words: how much stays audible with `expand_to_neighbors`, and the share of words of which more than 5 ms stays outside the mask when the span also covers the word on either side, in the order of the text:

| | words wholly outside the mask, longest | audible part of a word that is not covered, median and longest | wider span | wider span, first and last word to the recording's edge | wider span with `expand_to_neighbors` | its mask, median and 95th percentile |
|---|---|---|---|---|---|---|
| LibriSpeech | 0 | 0 | 0.1 % | 0 | 0 | 1.66, 2.52 s |
| AMI, headset | 0 | 0.47, 1.15 s | 1.5 % | 0.3 % | 0 | 1.64, 3.44 s |
| AMI, table microphone | 6, 0.26 s | 0.22, 2.27 s | 2.1 % | 1.0 % | 0.4 % | 1.64, 3.38 s |
| AMI, headset, overlapping speech | 2, 2.41 s | 0.36, 2.41 s | 2.2 % | 0.4 % | 0.1 % | 1.60, 3.44 s |
| AMI, table microphone, overlapping speech | 82, 3.53 s | 0.21, 3.53 s | 6.9 % | 5.2 % | 3.6 % | 1.60, 3.28 s |

Gaps between words are too long by the early end and the late start: 180 ms at the median in LibriSpeech where the reference has a gap, 100 where it has none. Of 8,987 pairs of words, 622 have a gap of 0.2 s or more in the reference and 1,204 here.

Not taken: `ctc-forced-aligner` gives half of the blanks after a word to it, which puts starts after a pause 0.3 to 2 s off. A star token (a symbol of probability 1) before every word takes up speech that the text lacks (8.3 to 1.6 % of starts in the middle case), but makes the table microphone worse (6.0 to 7.5 %).

The confidence of a word is the mean probability of its characters in their own frames; blanks no longer count. Words that are not in the sound have 0.00 at the median, words that are 1.00. It ranks misplaced words in AMI (area under the curve 0.79 to 0.93) and not in LibriSpeech (0.55), so no limit is set.

Time and memory, on random emissions of 60 symbols: 60 s with 900 characters 63 ms and 6 MB (old search 78 ms and 11 MB), with 1,500 characters 91 ms and 10 MB (122 ms and 18 MB). All 2,422 recordings, 8.1 hours, take 26 s of CPU time.

No other backend uses this search: `pasketti-phonetic` reads the likeliest symbol of each frame (`decode`) and has no text to place, `qwen-aligner` and the recognizers predict times with their own models. The `speech_pii` pipeline aligns with `qwen-aligner` unless `align_model` says otherwise.

## packages/senselab/tests/audio/tasks/forced_alignment/align_parity_test.py (Task 19)

`ROUND_NS` 500 000 is half of 1 ms: 1.x rounds every word time to the millisecond, so a 2.x time on the model's grid and the 1.x time differ by at most that beyond the frames bound. The frames bound is `transcript@3`'s in `comparison.yaml` (`{close: frames, frames: 1}`), read through `frames_of`, never restated. The words of `mms` are held to the starts of 1.x, and may end earlier but not later than a frame after its end: 1.x counts the silence after a word as part of it, which is a fault ("Search of `mms`"). `UTTERANCES` 3 and `MIN_WORDS` 5: the first three LibriSpeech test-clean utterances hold 8, 9 and 17 words, so a boundary between words is compared on each, and a worker that spreads or stacks its words fails (`test_a_worker_that_spreads_or_stacks_its_words_fails_against_a_reference_of_several_words`).
## packages/senselab/src/senselab/data/catalogue.yaml (Task 18)

### nvidia/diar_sortformer_4spk-v1, nvidia/canary-qwen-2.5b, Qwen/Qwen3-1.7B

The Sortformer diarizer and the Canary-Qwen recognizer, each pinned by the commit the hub reported on 2026-12-15 (2617bffbd8…, b1469e1bba…), and the tokenizer repository the Canary-Qwen checkpoint's `config.json` names as `pretrained_llm` (70d244cc86…). Sortformer is not the default of `audio.diarize` (the pyannote community model is) and Canary-Qwen is not the default of `audio.speech_to_text`; neither task's default moves. 1.x loaded Sortformer by the mutable `main` ref (its loader takes no revision) and Canary-Qwen by the commit; Sortformer here is the `.nemo` file fetched at the commit and restored from that local path. The Canary-Qwen checkpoint holds only `config.json` and `model.safetensors`, so NeMo reads its tokenizer and language-model config from `Qwen/Qwen3-1.7B` at `main`: the worker lays that repository's tokenizer files and config, fetched at the pinned commit, beside the checkpoint and closes the hub before the load, so nothing is read by a ref. The Qwen entry has no task or backend because no task serves it; it is in the catalogue to carry the commit and the license record.

Licenses. Sortformer's repository ships no license file; its README says `license: cc-by-nc-4.0` and states the CC-BY-NC-4.0 terms, so the record is CC-BY-NC-4.0 (commercial use not granted), read from the card on 2026-12-15. Canary-Qwen's repository ships `LICENSES` with two parts: the Canary-1B-Flash CC-BY-4.0 text and a Qwen3-1.7B Apache-2.0 notice (the checkpoint adapts that language model); its README says the model is released under CC-BY-4.0. The record is the expression `CC-BY-4.0 AND Apache-2.0` read from that file on 2026-12-15, so it carries the obligations of both. `Qwen/Qwen3-1.7B` ships a `LICENSE` (the Apache License 2.0), and the record is Apache-2.0 read from it on the same date.

`max_input` of Canary-Qwen is 40 s (640 000 samples at 16 kHz): the card says the longest audio in training was 40 s and that longer audio may run at degraded accuracy. The worker refuses an item longer than that with a content fault. 1.x cut longer audio at pauses into pieces of at most 38 s (`_CANARY_WINDOW_S`) and joined the texts; a cut at pauses is a task of its own, so 2.x refuses the item and a pipeline cuts it first. Sortformer has no `max_input`: the card says its longest recording depends on GPU memory (about 12 minutes on a 48 GB card), which is the host's, not the model's. On this host's CPU, the peak above the loaded model (1.69 GB) was 0.08 GB at 10 s, 0.23 GB at 30 s, 0.55 GB at 60 s, 1.27 GB at 120 s, 3.6 GB at 240 s and 10.1 GB at 480 s (CPU time 0.6 s to 17 s), growing with the square of the length (its attention runs over every frame of the item); an out-of-memory error is a typed resource fault of that item.

## packages/senselab/src/senselab/data/env_locks/inputs.yaml (Task 18)

### envs.nemo

One env for both NeMo backends. 1.x had two (`nemo-diarization`, and `nemo-canary-qwen` on a NeMo trunk commit); NeMo 3.0.0, released on PyPI on 2026-08-07, holds both `SortformerEncLabelModel` and the `SALM` class of Canary-Qwen, so both resolve to one lock of `nemo_toolkit[asr,tts]==3.0.0` (the `tts` extra is what importing `nemo.collections.speechlm2.models` needs). `peft<=0.18.0` is the bound NeMo 3.0.0's `speechlm2` extra declares; SALM imports it at load and the extra itself, which also pulls `nemo_automodel`, is not needed. `torch>=2.8,<2.9` and `torchaudio>=2.8,<2.9` are both 1.x locks' pins (torch 2.8.0), which the parity reference ran under. `pyarrow<18` and `numba>=0.60` are 1.x's: `datasets` and `librosa` resolve badly without them (a pyarrow that dropped `PyExtensionType`; `llvmlite` backtracking to a release with no Python 3.12). `huggingface-hub<2` is 1.x's too: `transformers` 5 requires it, and without it the resolver falls back to `transformers` 4.12. The upload cutoff 2026-10-02 is that of the other envs. The quarantine of `lightning` 2.6.2 and 2.6.3 (malware, pulled from PyPI) is the file's `quarantine` block, applied to every lock; the nemo lock resolves `lightning` 2.4.0 (NeMo 3.0.0 requires `<=2.4.0`) and `pytorch-lightning` 2.6.6, and no 2.6.2 or 2.6.3.

## packages/senselab-core/src/senselab_core/runtime/data/spdx_licenses.yaml (Task 18)

### LicenseRef-Artistic-1.0, LicenseRef-public-domain

`text-unidecode` 1.3 (a NeMo `tts` dependency) ships `LICENSE.txt` offering the GPL or the Artistic License, the original text with Package and Standard Version; the license is recorded as `GPL-2.0-or-later OR LicenseRef-Artistic-1.0`, the second as a group of its own because the text is not claimed to be one of the SPDX Artistic texts. `wget` 3.2 (a NeMo dependency) declares `License: Public Domain` and ships no text, so it is `LicenseRef-public-domain`, in the group of public-domain dedications.

## scripts/data/license_policy.yaml (Task 18)

### overrides, text-unidecode, wget

`overrides` 7.7.0 names its license `Apache License, Version 2.0`, which no alias spells; its wheel ships the Apache License 2.0 text in `dist-info/LICENSE`. `text-unidecode` 1.3 and `wget` 3.2 name their licenses with no expression (see `spdx_licenses.yaml`). The three records were read from the packages' own metadata and files on 2026-12-15. `LicenseRef-public-domain` and `LicenseRef-Artistic-1.0` form the set `nemo-undeclared`, which only `env-lock/nemo` allows: no published distribution and no other env lock accepts them.

## packages/senselab/src/senselab/audio/tasks/speaker_diarization/sortformer.py (Task 18)

`MEL_HOP_SAMPLES` 160, `SUBSAMPLING` 8 and `FRAME_STEP_NS` 80 ms: the checkpoint's `preprocessor.window_stride` is 0.01 s (160 samples at 16 kHz) and its `encoder.subsampling_factor` is 8, so a model frame is 1 280 samples; the load refuses a model whose frame is another. `MIN_MEL_FRAMES` 2 and `MIN_INPUT_NS` 20 ms (320 samples): the model counts `samples // 160` feature frames (`preprocessor.featurizer.get_seq_len`, checked on load at the minimum and one sample under it), and NeMo's per-feature normaliser refuses a single frame (`torch.std` of one value is nan) on any host where CUDA is visible, with a ValueError its library leaves unclassified, while a host without CUDA runs on one frame and normalises it by a masked-out nan. The first version took 160 samples as the minimum from a CPU-only sweep that failed below it in the first convolution; that was one frame, which the CUDA host refuses (ORCD job 33213011). Two frames is the least that is valid on both, so audio under it is a content fault of its item at plan time (the declared minimum) and in the worker, before the model runs. Turn times come from the model's lines at three decimals, so on its frame grid; the last frame can end after the audio, and a turn is clamped to the audio's end. 1.x skipped a line that did not hold three fields; a malformed line fails the item here, since a skipped line hides a turn. The model takes no speaker count (1.x documented `honors_speaker_hints=False`), so the three hints are declared unsupported and a plan that sets one is refused; its post-processing is NeMo's default, as in 1.x. `speaker_0` to `speaker_3` are the model's own labels, stable only within an item.

## packages/senselab/src/senselab/audio/tasks/speech_to_text/canary_qwen.py (Task 18)

`MAX_INPUT_SAMPLES` 640 000: 40 s, the card's training maximum (see `catalogue.yaml`). `ENCODER_FRAME_NS` 80 ms: the checkpoint's `perception.encoder.subsampling_factor` 8 times its `preprocessor.window_stride` 0.01 s, the card's 80 ms encoder frame; `MIN_INPUT_NS` is one frame. The model runs on any length (a 1-sample input ran) but answers a word the audio does not hold below one frame (`Transcript`, `Trans`, `F` at 1 to 2 000 samples of a speech clip), so shorter audio is refused. `MAX_NEW_TOKENS` 512 is 1.x's `max_new_tokens`; the card's total budget is 1 024 tokens including prompt and audio, and 40 s of audio is 500 audio tokens, so 512 leaves the reply room. An answer that reaches the limit with no end token is cut off, and the item fails: 1.x returned the cut text. The prompt is `Transcribe the following: <audio>`, the card's ASR prompt; 1.x also stripped that phrase from the answer if the model repeated it, a string match on output that is dropped here because the answer is the generated tokens alone (`generate` returns no prompt). Audio goes in as a tensor, where 1.x wrote a float WAV that NeMo read back, so the samples are the same. The transcript is one segment with no span, extent or grid at every `timestamps` level: the model emits text only, and the words' times are `audio.align`'s. The default decoding is NeMo's (greedy, as 1.x). `language` is English or unset: the model was trained on English only. The model loads in the library's default dtype, float32 on this host's CPU, as in 1.x, which calls the same `from_pretrained`. The parity reference: 1.x loads the Sortformer model and the Canary-Qwen tokenizer (`Qwen/Qwen3-1.7B`) by their `main` ref, offline, so the golden runs 1.x with a job-private Hugging Face home whose `main` of each repository is the commit 2.x pins and which holds that snapshot alone (a snapshot missing from the default cache is fetched by its commit); the record's `resolved` is what 1.x's own resolver returns for `main`, and the test refuses a record that differs from the pins. The Sortformer parity compares 1.x's turns ended at the audio's end, as 2.x clamps them: on the first LibriSpeech utterance 1.x's last turn ends at 3.51 s, 5 ms past its 3.505 s of audio, a difference of 0.0016 in the error rate if left. LibriSpeech clips have one speaker, and on them the model answers one turn from 0 to the end, which says nothing of speaker assignment, so the diarization inputs are also three speakers end to end with half a second of silence between them, the first two overlapped with the second starting a second and a half after the first, and the repository's two-speaker conversation clip resampled to 16 kHz; on cpu 1.x and 2.x both give 1, 3, 2 and 2 speakers, and the test refuses a run in which either side never separates two.

## packages/senselab/src/senselab/data/catalogue.yaml (Task 18, lock paths)

### batch_invariance

Removing the compile directory from the `-r` and `-c` annotations of the env locks rewrote only comment lines (every non-comment line of every lock is unchanged, checked against the lock on the integration branch), but a batch-invariance run is bound to the sha of its lock file, so the `env_lock` of the `yamnet`, `sepformer` and `brouhaha` runs is re-bound to the rewritten file. The runs themselves (jobs, commits, devices, params digests) are those of the ORCD run, whose environments installed the same pinned packages.

## packages/senselab/src/senselab/pipelines/voice_activity.py (Task 19b)

`op="union"` with no `gap_s` and no `duration_s`, and `label="voice"`: the pipeline reports the times at which any speaker is heard. 1.x `detect_human_voice_activity_in_audios` closed no gap and dropped no segment, so what it returned, each diarization segment relabelled `VOICE`, covers the times the union of the segments covers; a gap closed or a duration cut here would be a threshold nothing measured. The `exclusive` param of `audio.diarize` keeps its default, true, which is the view 1.x read (`diarize_audios_with_pyannote(exclusive=True)`). `label="voice"` names every row what 1.x named every segment, `VOICE`, in place of the speaker of the first turn it contains. `model` has no default of its own: 1.x's `model=None` is the diarization model of the catalogue, `pyannote/speaker-diarization-community-1`, which `audio.diarize` reads when its node names none, and 1.x passed no speaker count.

## packages/senselab/tests/pipelines/voice_activity_parity_test.py (Task 19b)

`RECORDINGS` 3: recording 0 is the first utterance of speaker 0 followed at once by that of speaker 1; recordings 1 and 2 are speaker `i` and speaker `i + 1` (`OVERLAP_S` 1) with the second starting 1 s before the first ends, the samples summed, so that a change of speaker is contiguous speech. The gaps in recording 0 come from the silence LibriSpeech leaves at the start and end of each utterance, not from the model: pyannote's partition touches where the speech does, and on the overlapped recordings the union merged (7 segments from 1.x, 6 intervals from the pipeline, twice). The union is asserted to merge on at least one recording and on none to split (`require_a_merge`). The boundary bound is the run config's `time_ns` threshold, never restated.

## packages/senselab/src/senselab/audio/tasks/redact/mask.py (Task 29a)

`pad_s` and `fill` have no default: 1.x `plan_redactions(padding_ms=)` and `apply_redactions(fill=)` were required keywords because which margin and which fill damage a downstream measurement least was never measured, and a default would be an unmeasured choice made for every caller. `bleep_hz` is `None` as in 1.x and is given with `fill="bleep"` and only then. The `noise` fill 1.x refused is not a value of `fill`. A bleep at or above half the sampling rate is refused: it aliases to a tone the caller did not name. The bleep's amplitude is the peak of the samples it replaces, as in 1.x: one number per mask, the loudest sample, remains of what was masked; a fixed amplitude would drop it, and nothing measured which fixed amplitude suits a downstream measure.

A mask never covers less than its span, so every rounding goes outward: its first sample is the one holding its start, its last the one holding its end, in exact integer and rational arithmetic (1.x's `int(start * sr)` on floats is one sample early where `start * sr` is a whole number the product misses, as 0.009 s at 48 kHz). `pad_s` is taken to the nearest ns, as every seconds value of `signal.*` is.

A word's times are known to the transcript's `time_step_ns`, the frame step of the model that produced them, so a mask grows by that step on each side when it exceeds the audio's sample step. At or under a sample step the outward rounding already covers it, and 1.x extents, which are exact, are not widened (parity). The step is the transcript's own declaration; nothing here sets it.

Redaction masks at the resolution of the transcript it is given (owner decision, 2026-12-20). Text and words are compared as letters and digits only, casefolded after NFKC, so case, punctuation, spaces and apostrophes never separate them and a script written without spaces aligns by character. In a segment whose words' letters, in order, are the same as its text's, each letter is spoken where its word is (a word owns the next stretch of the stream and no other), and a word with no time is spoken within its segment's span joined with the times of all its words. In a segment with no words, or whose words spell anything else (a possessive, a dropped word, `3` against `three`), every letter is spoken within its segment's span joined with the times of all its words, so a word timed outside the segment's span is still covered. The times of the words that own letters must not decrease in the order of the text, or the item fails. The segment's span is trusted to cover all of the segment's speech: a span that understates where its speech is leaks what lies outside it, so producers must give truthful segment spans (R-383 records the in-tree producers that span only their placed words). Alignment is a separate upstream step: a pipeline that needs word-precise masks runs speech-to-text, then alignment, then redaction; redaction does not compensate for missing alignment. This replaces the rule of Task 29a's last fix round, under which a letter in a segment with no word timings or with mismatched words was spoken anywhere in the recording, because the in-tree producers' segment spans were the hull of their placed words (R-379 (5)). A span that touches no letter, a touched place with no time (a word with no time in a segment with no span, or such a segment), no duration, another clock than the audio's or a place outside it, and spans over another text fail the item: a mask that cannot be placed is refused rather than left out, because an unmasked span is the outcome this task exists to prevent. Span offsets count code points of the canonical form (NFC) of the segments' texts joined by one space.

`contract_probe` of `pad_s` is 0.005 s and of `fill` `silence`: a margin under the contract audio's 100 ms and the fill that needs no frequency.

## packages/senselab/tests/audio/tasks/redact/redact_parity_test.py (Task 29a)

`UTTERANCES` 3 LibriSpeech test-clean utterances at 16 kHz mono, as the other 1.x parity runs. `PADDING_MS` 100: long enough that padded extents merge on every utterance and that the first and last reach past the recording, so the merge and the clamp are both exercised. `BLEEP_HZ` 1000: a tone well under half of 16 kHz. `EXTENTS` (in `benchmarks/redact_golden_1x.py`) are fractions of an utterance: one starting 3 thousandths in, two that overlap once padded, two that overlap before padding, one ending at 0.995 so that padding passes the end. `FRACTION` 0.37 puts every boundary a fraction of a sample past a whole one, so that 1.x's float arithmetic and the task's exact arithmetic round alike; a boundary on a sample is where they differ and `redact_test.py` covers it. The silenced audio is compared exactly and the bleeped audio to the run config's `samples` threshold, never restated.

## packages/senselab-core/src/senselab_core/testing/contracts.py (Task 29a)

`TRANSCRIPT_PORT` `transcript` names the port whose contract transcript has the text the contract `TextSpans` are over, so that a task reading both gets coherent items; a transcript on another port adds a last word set by the port, as before. Its words fill the contract audio (100 ms) and are timed on the nanosecond grid `CONTRACT_STEP_NS`. Every input of an item with one anchored recording is on that recording's clock, as the inputs of one recording are.

## packages/senselab/src/senselab/video/data/standardize.yaml

None of these values is fitted by this task: each is the value 1.x had at the head of #625, which ported the BBQS encoding
helper's standard encode (MIT licence) and set the rest itself. They are data so that a profile is a named, recorded
choice and a different one is another run, not a code change; a value fitted on a dataset would be that dataset's profile.

### profiles

`archival` is x264 `-preset slow` at CRF 23 and `transient` is `-preset veryfast` at CRF 23 with NVENC preset `p4`. The NVENC
`-cq` is a different scale from x264's CRF, so `archival`, whose meaning is the x264 `slow` reference, has no NVENC preset and
`nvenc` refuses it; 1.x's `archival` NVENC preset `p7` is dropped with that use.

### gop

A keyframe every `round(fps)` frames, one second of the rate, so a cut at a keyframe starts decodable (the 1.x rule); at most
300 frames, and 30 when the rate is unknown (no `avg_frame_rate` and fewer than two timestamps).

### audio

AAC at 192 kbit/s up to two channels and 96 kbit/s a channel above that (1.x).

### threads

4 x264 threads (1.x). x264's output depends on its thread count, so it is fixed and does not follow the host's CPU count;
the output is byte-reproducible for one ffmpeg build and this count.

### geometry

Every side is floored to a multiple of 2 when the call names no multiple: `yuv420p` subsamples chroma by two, so an odd side
is not representable. A call's `resolution_multiple` must be a multiple of it.

### check

Output timestamps within 1 ms of the source's, each relative to its first frame (the container may shift the start); audio
duration within 0.05 s (an AAC encode adds priming; a copy adds none); a resampled output's frame count within 2 of the span
times the rate; frame spacings differ for a variable rate when they are more than 1 % of the median spacing and more than 1 ms
from it. All are 1.x's.

### timeouts

An encode may take 12 hours (43200 s) and a probe one hour: 1.x's bounds, which only stop a hung `ffmpeg`.

## packages/senselab/src/senselab/multimodal/frames.py (#921)

The rotation a file states reaches a decoded frame as FFmpeg's display matrix. PyAV's `frame.rotation` is not enough: it is -180 for a frame mirrored left to
right and 0 for one mirrored top to bottom. So the signs of the matrix's four turning values decide, and only the four quarter turns are accepted.
A matrix of zeros turns nothing, as in FFmpeg.

The rotation is the stream's, not a frame's. A matrix in the track header is on every frame that states no other. H.264 can also state the rotation in a message at keyframes
(display orientation SEI): it replaces the track's matrix on the frames that carry it, and PyAV shows it on those alone. So the first frame's rotation holds until another is stated. A read that seeks decodes the stream's first frame before
it, as the keyframe it lands on may not state it. FFmpeg's program shows the whole of such a file by its first frame, also when a later message states another rotation; here
that is refused, since the frames' true rotation is then not one. A change before a seek's landing that is not stated again after it is not seen.

Reading the first frame does not make the decoder work ahead, whatever the number of cores: PyAV decodes with threads within a frame, and the first frame came after 1 packet (3 with B-frames) with 1, 8 and
32 threads. Threads over frames, which the reader does not ask for, would take about one packet a thread (8 and 32). A clip of 10 frames from a file with a keyframe every 10 frames decodes its own,
the one that ends it, the stream's first and those from the keyframe before it (#949).

The stored pixels are not turned; only the RGB read from them is. A turned 4:2:2 frame has no 4:2:2 form (FFmpeg gives 4:4:4), so turning the stored planes would
make the root depend on a conversion. The rotation is named with the pixel layout in the digested stream's header instead, so an upright and a rotated file with equal stored
pixels have two roots, and a file without a rotation keeps its root.
The root of a clip of a rotated file changed with this, and a clip made before it holds the root of an upright twin; so the identity's tag went up, to `video-frames@7`, and the stored
results of every clip are computed once more. The RGB frames equal FFmpeg's `transpose` of the same RGB frame exactly.

The reader ignores a pixel aspect ratio other than 1:1, before and after this change: sizes are counts of pixels, and the turn swaps them.

A refusal does not name `video.standardize` for a frame mirrored top to bottom: FFprobe reports its rotation as 0, so a file that already conforms is copied with its matrix.
The other refused forms (mirrored left to right, along either diagonal, and turned by 30 degrees) came out upright, or turned by their angle, with no matrix left (FFmpeg on 320x240 clips, conforming and not).

## packages/senselab/src/senselab/multimodal/frames.py (#949)

A container's seek may land after the time asked for. So the reader seeks until a keyframe before the clip's start has decoded, each time from further back: by as much as the last landing was
late, by at least a tick, and by at least twice the last step. The step has no fixed size, as the distance between keyframes is not known. When the way back passes the stream's first frame, the stream is read from its
start, and its first frame must be the one that was read when the file was opened.

Measured with PyAV 19.1.0 on 93 generated files of moving scenes, 40 to 90 frames each: MP4, MOV, 3GP, MKV, WebM, FLV, AVI, ASF, MPEG-TS, M2TS and MPEG-PS of H.264, HEVC, MPEG-4, MPEG-2,
MPEG-1, H.263, VP8, VP9, AV1, WMV and JPEG, with open and closed groups, keyframes every 4 to 100 frames, or none after the first. Clips were taken at, just before and just after each frame and compared with one read of the whole file.
In the 89 files whose frames have times that ascend, 5740 of 17500 clips were wrong before and none after. By format, before: MPEG-TS, M2TS and MPEG-PS 5182 of 5346; MP4, MOV and 3GP 341 of 5256; FLV 48 of 446;
AVI 49 of 1908; MKV 120 of 3028, all with intra refresh or two frames at one time; WebM and WMV none.

- **Before the start, not at it.** Two frames may share a time, and the second may be the keyframe. The cost is one more group of frames for a clip that starts at a keyframe.
- **From a keyframe on.** A decoder may also give frames that lack those they are built from. In H.264 without keyframes after the first (intra refresh) this means a read from the start.
- **From the start where the file does not state each frame's time.** MPEG-PS and MPEG-TS state a time per packet, and a packet may hold several frames; the demuxer counts the times it does not find. After a seek it can count
  from another place: 4 of 60 landings in an `.mpg` file gave a keyframe the time of a frame 3 later, with nothing to show it. The demuxer gives such a frame's packet no position, so the reader reads the packets from the
  landing to the clip's end, without decoding them, and goes to the start if one has none. PyAV's muxer states every time in a `.ts`; the files for this were made by storing MPEG-1 and MPEG-2 streams in packets of 8,000 to 60,000
  bytes. Of 6333 clips of 57 such files, 155 passed `signal.crop`'s check with a wrong picture before this rule and 925 were refused; after it, all 6333 are right.
- **Times that do not ascend.** A clip is a run of frames, so a read that meets a time before the last one is refused (H.264 AVI with B-frames, in #828's list). A frame of the span that is stored after one past its end is not
  met; `signal.crop` finds that by comparing with the timeline. `signal.windows` needs the times alone and still takes such a file.

**Version 4 of `signal.crop`/`pyav`.** In an intact file whose frames each have a stated time, every clip given before has the same root. Two kinds of file differ. A `.ts` with times for some frames gave clips with wrong pictures.
In a damaged file (H.264, open groups, 40 bytes overwritten), 9 of 93 clips have another root, because decoding starts one group earlier and the decoder hides the damage differently; the reader would refuse a clip stored before.

**A clip of a damaged file** holds what the decoder made of the damage, which depends on where decoding began. In such files 13 of 93 clips differ from a read of the whole file, before and after this change, and nothing marks them; a clip
can also be refused when it is read again, as its frames then have another root. FFmpeg's mark on a frame it knows to be corrupt was set in one of two such files, so it does not decide this.

**Cost.** A clip decodes the group it lies in and the one before. Read from the start for every clip: `.mpg`, and a `.ts` that does not state each time (14,777 frames for a clip at 590 s of a 10-minute file, 277 at 10 s), so many clips of a
long file cost the square of its length. H.264 without later keyframes costs up to twice the file (32,809 frames at 590 s), as the ways back decode it once more. A step back that finds nothing is doubled, and does not go straight to the
start: near the end of an ordinary `.ts` several steps find nothing before one lands, and a read of the whole file would cost more.

## packages/senselab/src/senselab/multimodal/frames.py (Task 29e)

A clip writes no file (owner decision 2026-12-21): its root is computed in the worker from the source's frames in its span,
decoded from a seek, in 64 MiB chunks of the digested stream, the chunk size of a file's
content identity. Cost, measured on an Intel Xeon Platinum 8462Y+ in a CPU job of 8 CPUs (job 33993751 at 5301ccd62, the
node not known to be idle, so an upper bound): one minute of 720p30 H.264 (1800 frames, x264 `veryfast` at crf 23) takes
5.70 s to decode and digest and 1.90 s to decode alone, so the digest is 3.8 s per minute of clip, about 6 % of real time
on one core. Each reader of a clip (windows, a crop of it) pays a decode of the span and, to check its root, the
digest again; the cost grows with the clip's length, never with the source's. A crop of 3 clips from a 1 s 320x240 video
took 0.036 s for one item and 0.011 s per item over 100 items, at 289 MB peak RSS in both (same job).

`TIME_GRID_NS` is 1 ms: Matroska's tick, the coarsest container time base in common use, so a stream that two containers
time to their own ticks (33.333 ms and 33 ms at 30 fps) has one clip. It is part of the definition of `video-frames@7`, so it
is not a setting: another grid is another tag. Frames that round to one cell (a video over 1000 fps) cannot be timed on it,
and a crop of them is refused with `UnsupportedInput` naming the grid and the rate (R-385).

## packages/senselab-core/src/senselab_core/runtime/data/spdx_licenses.yaml (Task 29d)

### conda-forge licenses of the `ffmpeg` env

Added from the licenses its packages declare: `X11`, `HPND`, `HPND-sell-variant`, `MIT-open-group`, `bzip2-1.0.6`, `zlib-acknowledgement`, `IJG`, `TCL`, `AFL-2.1` and the libglvnd license (`LicenseRef-libglvnd`) are permission notices of the BSD and MIT kind and join the permissive group; `blessing` (SQLite) is a public-domain dedication; `GPL-3.0-only WITH GCC-exception-3.1` is the GCC runtime exception of the `-or-later` entry; `MPL-1.1`, `LGPL-2.0-only`, `LGPL-2.0-or-later`, `OFL-1.1` and `Ubuntu-font-1.0` are weak copyleft (file or library level, and the font licenses, whose copyleft stops at the font).

## packages/senselab/src/senselab/data/env_locks/ffmpeg.pixi.toml (Task 29d)

The env is the conda-forge `ffmpeg` of the `gpl_*` build, which enables libx264 (the encoder the 1.x standard needs) and the other GPL libraries, with `ffprobe`, and the `h264_nvenc` encoder that loads the driver's NVENC library at run time (the build constrains `__cuda >=12.8`). `python 3.12.*` is the version of the other envs and `numpy` is what the worker runtime imports. Only `linux-64` is locked: the cluster is the only place the env is built (owner, 2026-12-14), and a lock of another platform would be an unverified one. The lock (`ffmpeg.pixi.lock`) is the resolution `pixi lock` made on 2026-12-20 (pixi 0.49.0), every package pinned by build and sha256; it is not re-resolved by a build.

## packages/senselab-core/src/senselab_core/runtime/data/comparison.yaml (Task 29d)

`video@3` holds its content at `stamp.content`, and a video with none is empty. It compares by `identity`, `frames_root` and
`anchor`: the identity is derived from the file's content root, or for a clip from its root, so it holds everything the video
is, and the `source`, the `span`, the stamp's chunk digests and root and its stat fields are `ignored`. A path, a span and a
host's reading of a file are where and when it was read, not what it is; a clip whose frames equal another's from another file
or at another span is the same video, as it is one identity. `video-blob@3` is the form a store entry holds a video of a kept
file in: it compares `exact` on its blob path, span, frames root, stamp and anchor and holds its content at `stamp.content`;
the blob's path is named by the content, so two stores' entries of one video are equal.

## packages/senselab-core/src/senselab_core/runtime/blobs.py (Task 29d)

A blob and a request directory are removed only when older than `ages.staging` (`staging_stale_s`, derived under the store
policy above): the blob of an entry is kept before the entry is committed, and a request that is still running holds its
directory, so a younger one may belong to a live writer. The same age bounds a crashed host's leftovers. `min_frame_px`
of the `nvenc` backend, 160, is above the 145x49 smallest frame of the oldest NVENC H.264 encoders, so the batch case
generates videos that encoder accepts.

## packages/senselab-core/src/senselab_core/runtime/data/blobs.yaml

### stale_reads_max

Eight. A writer that finds a blob already under its content's name reads it whole; the read is stale when the inode's
ctime changed during it, and each stale read needs at least one change. Only three changes to a kept blob's inode come
from senselab: the installing writer's link of `final` and unlink of its staged name, and a collector's put-back
moving it into a writer's new directory. A writer whose link failed unlinks its own staged file, another inode, and a
replacement installs a new inode, which an open read does not see. So a reader meets at most three stale reads from the
writers and collectors, and eight leaves more than twice that for changes no senselab process makes (a backup tool, an
administrator's `chmod`). More than eight means something keeps changing the file. That is a fault of the host or the
store, not of the item, whose own bytes were read unchanged and checked against the worker's stamp before the install
began, so `keep` raises `BlobUnsettled`, an `InfrastructureFault`: the item is retried, not charged as a content fault.

## packages/senselab/src/senselab/_api/declarations.py (Task 20c)

### SpeakerEnrollmentParams.aggregate, trim_fraction

`aggregate` `spherical_mean`: the default of 1.x `estimate_speaker_embedding_from_audios`. The embeddings are unit-normalised on entry and the result is the unit mean direction, the von Mises-Fisher maximum-likelihood direction; a plain mean of unnormalised vectors would count each recording by its norm, which follows loudness and how much speech fills a window. `trimmed_mean` and `medoid` are the other two aggregators 1.x offers; `medoid` is the embedding with the least summed angular distance `arccos(clip(cos))` to the others. `trim_fraction` 0.1: 1.x's `_TRIM_FRACTION`, the share of embeddings `trimmed_mean` drops from the low end of each one's cosine to the mean direction of the others; nothing is accepted or rejected on it, and it is below 0.5 so that most of the embeddings remain. It applies to `trimmed_mean` only, and another value with another aggregate is refused at validation so that it never enters a key it does not change.

The member `estimate_speaker_embedding` had seven defaults. `model` is the model of the upstream `audio.embeddings` call: the enrolment is in the `space` of its inputs, and a mix of spaces is a content fault. `window_s` 2.0 and `hop_s` 1.0 (`PROFILE_WINDOW_S`, `PROFILE_HOP_S`) are the window grid of the upstream embeddings, the `length_s` and `hop_s` of a `signal.windows` call that precedes the enrolment: 1.x measured that grid at cross-file centroid stability 0.890 and cross-subject separation 0.168, against 0.331 for a 0.5 s window on a 0.25 s hop carrying four times the windows. This task windows nothing, so it holds neither; the parity test builds the grid with `signal.windows` at those values and checks it equals 1.x's window starts. `created_at` and `file_ids` are provenance, which the run records for its jobs. `reject_contamination` (default False) selects the dominant cluster of the pooled embeddings and is ported as the param of that name, off by default: average-linkage clustering on angular distance, cut at the largest gap between merge heights when it is `margin` times the runner-up gap (`data/embedding_gap_significance.yaml`), else one group; the largest group is kept, the lowest label winning a tie. 1.x ranked the groups by the share of each recording they hold, and a list of embeddings carries no recording, so the pool is one recording and the groups are ranked by size; the two differ only when one long recording outvotes several short ones.

### audio.speaker_similarity: no params

The task has no param. 1.x `verify_speaker` is the cosine of two embeddings; its `threshold` 0.25 turned the score into a verdict and is the caller's, so no value is fitted here. 1.x `centred_cosine_similarity` subtracted a mean first, which 1.x measured as necessary for HeAR embeddings (within-class 0.977 against between-class 0.918 raw, +0.653 against -0.256 centred). Centring is two tasks upstream of the cosine, `audio.embedding_mean` of a pool and `audio.embedding_centre` of each embedding on it, since a mean fitted on data is a value another node produces and a reshaping step is its own task. A `centre` param and a `centred_cosine` measure would only restate that composition with a literal vector in the key, so neither is kept. 1.x defaulted the mean to the rows supplied, which for one pair is their own mean, so the two centre to opposite vectors and every score is -1; the mean is therefore always a pool the caller names.

## packages/senselab/src/senselab/audio/tasks/speaker_enrollment/centroid.py (Task 20c)

The aggregators break ties by input order (the stable sort, the first minimum of the medoid, whose own angle is set to 0); 1.x's default sort may order exact ties otherwise, and its medoid depends on the rounding of each row's angle to itself.

## packages/senselab/src/senselab/signal/tasks/embedding_checks.py (Task 20c)

`MIN_EMBEDDINGS` 2: 1.x refused fewer than two non-zero vectors in `describe_embedding_distribution`, and its trimmed mean fell back to the plain mean when trimming would leave fewer than two; the mean of one embedding centres it to zero. `ROUNDING` is the float32 machine epsilon, the relative error of an embedding's components: a sum of unit directions no longer than that times their count, or an embedding within it of its centre, is rounding noise and has no direction, where an exact zero test passes the noise on as one.

## packages/senselab/src/senselab/data/embedding_gap_significance.yaml

### margin

5.0: 1.x's fitted value, from a sweep of the null (one coherent cone of embeddings, no intruder) over n in {30, 50, 100, 200, 300}, d in {32, 64, 192, 256} and spread in {0.01, 0.02, 0.05, 0.1}, 20 draws per cell, 1600 in all. For each draw the statistic is the top gap over the runner-up gap of the merge heights of the angular average-linkage clustering. Its quantiles are p50 1.40, p90 2.59, p95 3.06, p99 4.84, max 9.33, and the false-split rate (the share of draws over the margin) is 20.3% at 2.0, 5.6% at 3.0, 2.1% at 4.0, 1.4% at 4.5, 0.88% at 5.0 and 0.31% at 6.0. The target was a false-split rate of at most 1%, and 5.0 is the smallest margin tested that meets it. Real splits measured on 1.x's fixtures (two speakers, 86 times; a long and several short files, 187 times) clear it by more than four times. The value is not refitted here: the parity test checks that the clustering agrees with 1.x on a real speaker and an intruder.

## packages/senselab/src/senselab/audio/tasks/speaker_similarity/similarity.py (Task 20c)

`UNTIMED` `untimed`: the clock of the result's `Span`, which is empty at 0. An `Annotation` has a `span` and a similarity of two embeddings is about no time, so the span names no interval and no clock the runtime moves.

## packages/senselab-core/src/senselab_core/runtime/data/comparison.yaml (Task 20c)

### annotation@1

`holds: producer`. An `Annotation` always has a label or a value, and no single field pattern names both, so the rule is its `producer`, which every annotation has and which is non-empty by its type: an annotation is never empty.

## packages/senselab/tests/audio/tasks/speaker_parity/speaker_parity_test.py (Task 20c)

`SPEAKERS` 3 and `PER_SPEAKER` 3: the first three speakers of LibriSpeech test-clean and their first three utterances, so that an enrolment pools nine or more windows from several recordings and the nearest-centroid check has others to be nearer than. The verification pairs are every pair of the nine utterances cropped to the shortest utterance's whole seconds, so that 1.x encodes each pair as one batch with no padding. 1.x's own pair embeddings, recorded by the golden, are scored within the run config's `score` threshold (1e-6 relative and absolute); 2.x's embeddings of each clip alone are scored within the `embedding` threshold, since cuDNN differs by batch shape (7.8e-6 on a pair, on an H100). The enrolment on 1.x's own window vectors is compared within the same threshold, since the vectors are the same and only the pooling differs. The end-to-end enrolment (2.x windows, embeddings and pooling) is compared within the `embedding` threshold, the standard one for embeddings, and each speaker's centroid must be nearer its 1.x centroid than any other speaker's: 1.x floors a window's start to a sample from a float of seconds (`3.8499999999999996 * 16000` is 61599), so its pinned tail window is one sample longer than 2.x's, which differs by 1e-5 in cosine, above the `score` threshold. The golden's `CENTRED_VECTORS` 6 vectors of `HEAR_DIM` 512 (the size 1.x's `centred_cosine_similarity` accepts) share a component `CENTRED_SHARED` 5.0 times a unit normal, so that centring changes the cosines as it does for HeAR.

## packages/senselab/src/senselab/video/data/localize_events.yaml

The settings of `video.localize_events` and of its composition (Task 29h). Every value is 1.x's at #636's head
(`7dbff3ae`), where #636 set it; none is fitted. #636's `specs/20261105-video-event-localization/design.md` measured them
on 24 synthetic 90 s clips (25 and 30 fps, five known events each) with Qwen3-Omni-30B-A3B-Instruct in vLLM 0.32, greedy,
windows of 30 s every 20 s; events matched at tIoU 0.5 of 20 per condition:

| Clip and event asked for | Matched | Median start error |
|---|---|---|
| red square on silent video, asked for the square | 20 | -0.2 s |
| square plus tone together, asked for the square | 16 | -0.1 s |
| tone on a static picture, asked for the tone | 0 (no prediction) | none |
| square plus tone together, asked for the tone | 2 | -1.2 s |
| the same four with a burned-in `t=` clock | 19, 18, 0, 6 | 0.0, 0.0, none, -0.2 s |

A window cut was checked separately there: every window held exactly its source frames and a tone sat at its expected
window-relative time to within 0.1 s. Visual events localize; audio-only tone events do not.

### prompt

1.x's `PROMPT_HEAD` and `PROMPT_RULES` (`parsing.py`), word for word, so the prompt of a window with sound is 1.x's
`build_prompt` text (`test_member_build_prompt_parity`). `head_without_audio` is new: an item whose audio is `Absent`
(a video with no sound) is sent without audio, and the head says so instead of naming a soundtrack the model is not
given. The model's clock restarts at 0 for every request (Qwen3-Omni's position ids are tied to the clip), so the head
states that the clip starts at 0.0 s.

`version` 2 adds one rule after the one on the labels, and changes no other word: any stream may be absent, silent,
frozen or distorted in part or all of the clip, and each label is judged only from the evidence present in the stream it
refers to. An input is never dropped or altered to spare the model a degraded stream (owner, 2026-12-25); the model is
told to expect it. The evidence it answers: on version 1, the same four 90 s clips of a red square, asked for the square,
matched 12 of 20 events at tIoU 0.5 with an all-zero soundtrack sent beside the video and 16 of 20 with no audio track at
all (ORCD jobs 34593760 and 34593764, identical); the silent track, read as audio interleaved with the video, cost the
visual timing. The rule's own effect is measured by the usecase run after it.

`version` 3 adds `points`, a paragraph after the rules, rendered only when a call has point labels, so a call without
them reads exactly as on version 2. It names those labels as instants, each reported as one item with `start_s` equal
to `end_s`, with an example. It comes last because the rules say `end_s` is after `start_s`: placed after the labels,
before that rule, it drew the instant in none of the 64 contract replies (ORCD job 34609340); placed after it, with
the example, in 11 of 64 with the point label listed second and 63 of 64 listed first (jobs 34609790, 34610199). Version 2 never told the model a label was an instant: asked on the contract items for a picture on screen and
for two instants (the clip's start, speech's onset), every one of the 64 replies logged in ORCD job 34605103 gave
intervals of `picture` only, and no instant, so the `points` port stayed empty.

### reply_resolution_s

The rules ask for times "with one decimal", so a reply's times are 0.1 s apart at best; the output's `time_step_ns` is
the coarser of this and the model's temporal grid.

### fps

2 fps, the rate the model card evaluated every video at ("all video data are set to `fps=2` during evaluation"). 1.x let the server sample at its own rate; at 2 fps a 30 s window is 60 frames, 30
temporal grid steps (temporal patch 2).

### min_window_s

1.x's `min_win_s` (4 s): a refused window is halved if it lasts at least twice this. Since version 4 the split is at an instant, so a half
may be up to half a period of `fps` shorter.

### max_new_tokens

2048: a reply of five events per label is about 25 tokens an event, so the bound is far above any reply of a 30 s
window; it only stops a runaway reply, which `parse` then salvages.

### window

1.x's `win_s` 30 s and `stride_s` 20 s. The engine's cap of 25 088 video embedding tokens per item is about 34 s of
720p30 at the server's own pixel budget (#636's design), so a 30 s window fits with room, and a 10 s overlap gives an
event cut by one window's edge a whole view in the next.

### audio_rate

The pipeline resamples the demuxed audio to 16 000 Hz, mono (`signal.channels` by mean, then `signal.resample`),
because the model reads audio at that rate alone: the pinned revision's `preprocessor_config.json` names a
`WhisperFeatureExtractor` with `sampling_rate` 16000, and the backend refuses audio at any other rate or with more
than one channel rather than converting it. The env test `localize_events_env_test.py` reads the rate from the pinned
processor and checks it equals this value. 1.x had the server decode the container's own audio track.

### audio_tolerance_s

0.05 s, the audio-duration tolerance of `video.standardize`'s check (`standardize.yaml`, `check`): an AAC
encode adds priming and a container may end its audio a few ms before its last frame, so a standardized recording's
audio may be up to that much shorter than its video. Audio that ends at most this long before a clip does is filled
with zeros to the clip's end, and the zero samples are counted in the item's validation note
(`audio_filled_samples`); audio that ends earlier is a fault of the recording, not a shorter window.

### gap_s

1.x's `gap_s` (1 s): same-label spans of overlapping windows at most 1 s apart are one event.

## packages/senselab/src/senselab/data/server_settings/localize_events_vllm.yaml

The engine of backend `vllm` of `video.localize_events` (Task 29h), vLLM's offline engine in the worker's process.

### settings

- `max_model_len` 32768: the model card's serving length for one GPU (`vllm serve ... --max-model-len 32768 -tp 1`). A
  window whose video, audio and prompt tokens do not fit beside the reply is refused at validation and halved.
- `max_num_seqs` 1: the worker sends one item at a time (batch-invariant by construction).
- `gpu_memory_utilization` 0.9: the share the H100 server test runs a model with; the weights are 66 GB in bf16, so an
  H200 (141 GB) holds them with room for the KV cache and the encoder cache, and an H100 (80 GB) holds them with about
  6 GB to spare.
- `kv_cache_dtype` `auto`: the model's own dtype; a quantised cache changes outputs.
- `generation_config` `vllm`: the repository's generation config does not override the greedy sampling the worker asks.
- `limit_mm_per_prompt` image 0, video 1, audio 1: one clip and its audio per request; nothing reserved for images.
- `enable_prefix_caching` false: a reply does not depend on what the engine answered before.
- `flashinfer_sampler` false: FlashInfer's sampler compiles a kernel with a CUDA toolkit the env does not carry (job
  27603492, `text.pii_spans`); vLLM's own sampler needs none.

### mm_processor_cache_gb

0: vLLM's multimodal processor cache hands the processor only the items it has not seen. A window whose audio repeats one already processed (silence, a stretch with no tone, the shared prefix of the contract items) reached it as a video with no audio, and with `use_audio_in_video` vLLM 0.32 refuses that ("Video doesn't have audio track with `audio_in_video=True`", `qwen2_5_omni_thinker.py:533`). ORCD job 34496609 logged it on 47 of 119 requests, silent or repeated audio among them. With the cache off every request is processed whole. The throughput cost of that is not measured: no run has compared the cache on and off.

## packages/senselab/src/senselab/data/env_locks/inputs.yaml (Task 29h)

### envs

`vllm-video` is `vllm==0.32.0` and `av` (19.x, the `av` env's range). vLLM 0.32 is the release #636 measured with, and
the newest whose torch pin (2.13.0) the `cu130` index serves under the `max_cuda` 13.0 ceiling ORCD's driver sets (0.33
and later pin torch 2.14.0, which that index does not serve). The env holds the engine and the frame reader together:
the worker decodes a clip's span itself, which a server backend's worker, in the host process, may not do (the host
imports no container library). `exclude_newer` is the day the lock was compiled.

## packages/senselab-core/src/senselab_core/runtime/data/absent_causes.yaml (Task 29h)

`no-audio`: a video with no audio stream, of `multimodal.demux`. The item cannot have an audio, so the absence is a result: a task that accepts an `Absent` audio (`video.localize_events`) reads the video alone, and one that does not propagates it. Before this a silent video was a content fault of the whole record; the public clip of the `localize_events` usecase (`Big_Buck_Bunny_360_10s_1MB.mp4`) has a video stream only (ORCD jobs 34499488, 34499532). No silence is made up for it.

### content

`not-requested`: an output the call's params chose not to compute, one of a task's outputs that a param
chooses between (`layer_embeddings` of `audio.embeddings` under the default pooling, `tracks` of
`audio.voice_features` under `output="summary"`, and the reverse). It is not `not-measured`, which says the task has no
method for the input: the batch-invariance case counts a port `not-requested` on every item as satisfied and
`not-measured` as empty.

`too-long`: a clip that `video.localize_events`' engine refuses as too long for its context even at the shortest window
halving allows. The item cannot have the value at that setting, so it is a content absence and is reused.

## packages/senselab/src/senselab/data/catalogue.yaml (Task 29h)

### entries

`Qwen/Qwen3-Omni-30B-A3B-Instruct` at `26291f79`, the head of its repository on 2026-12-22 and the snapshot in the group's
shared hub cache. The model card's metadata reads `license: other` with `license_name: apache-2.0`, and the repository
ships no license file; the record is Apache-2.0 from the card, verified 2026-12-22 (owner decision Q3). It is the default
of `video.localize_events` and the only model its backend serves.

## scripts/data/license_policy.yaml (Task 29h)

### distributions

`env-lock/vllm-video` allows the `env-lock` sets for packages and, like `env-lock/av`, the copyleft set for bundled
libraries only: the env pins the `av` 19.1.0 wheel, which bundles FFmpeg's libraries built with libx264 and libx265
(GPL). The 35 `av bundles <library>` records are the `av` env's records of the same wheel, copied into `vllm-video`'s
(2026-12-22), so a run's license policy sees the backend's strong copyleft and may refuse it at plan time.

## packages/senselab/src/senselab/data/env_licenses/ (Task 29h)

The env license records are one `env-licenses@1.0` file per env (`<env>.yaml`), each under the fixture budget's
per-file limit; the single file had reached 222 kB and the `vllm-video` records took it past 256 kB. The files are
generated by `scripts/check_licenses.py --write` and have no sections. `vllm-video`'s package records are read from
PyPI's metadata of each pinned version (2026-12-22); the lock header's torch pins and the CUDA wheels the `cu130`
index installs are not in the body, so they have no record yet (R-389).

## packages/senselab/src/senselab/pipelines/speech_pii.py (Task 29c)

The pipeline has a default for every setting, so it runs with none; the mask's are in `data/pipelines/speech_pii.yaml`. `audio.redact` has none for `pad_s` and `fill`: it acts on the spans it is given, whoever made the transcript.

A packaged pipeline reads its settings when it is built, from the run config given to `build` or from the session's, and the graph then holds them. A run config that comes later cannot change the graph, so a plan compares: settings of a pipeline in the target that no `build` read are refused, as the mask would be another than asked for, and settings for any other name give a warning, as the session may hold them for a later pipeline.

The soundtrack is mixed down by `mean` and resampled to the ASR model's `input.audio_rate` in the catalogue (read from its processor config), the rate its worker takes; the pipeline refuses an aligner whose `max_input.sampling_rate` differs. The redacted audio is the demuxed audio, not the mono copy: the copy is on the same clock (`signal.channels` and `signal.resample` keep the anchor, so a transcript timed on the copy places on the original) and redaction then keeps the soundtrack's channels and rate.

The ASR runs at `timestamps` `segment`, because redaction trusts a segment's span to cover its speech and the model's own segment bounds are that; its word timestamps are cross-attention estimates whose words may drop or respell, which redaction would place by the segment instead. `audio.align` then places the words of each segment on the model's grid, every word of the text, so the words spell the segment and redaction masks word by word. This is the alignment node the owner's rule of 2026-12-20 asks a pipeline to run (R-379 (5)). A segment the ASR gave a span keeps it through `audio.align`, joined with the words it placed and never shrunk to them (owner decision, 2026-12-23), so a word the aligner leaves without a span, because it crosses the segment's edge or collapsed with its neighbours, is masked over its segment; a segment the ASR gave no span spans all the audio it was placed in. The protection ends at the ASR's own bounds: speech the ASR left outside every segment is masked only where it is loud for more than 5 s (`mask_doubtful_times`), and a word the aligner places wrongly inside its segment is masked where it was placed.

A `Transcript` is a `Text`: `content` is its segments' canonical texts joined by one space, which is the text `audio.redact` places spans over, so spans found in a transcript's text are the spans redaction reads. A `Text` port is read as `PlainText` (`as_declared`), so the pipeline has no node that only converts a transcript to text.

## packages/senselab/tests/pipelines/speech_pii_test.py (Task 29c)

`RATE` 48 000 and `SECONDS` 12 with three one-second bursts at 4 s intervals: the stub ASR cuts the audio into three equal segments, so each holds one burst; a segment of 4 s keeps its neighbour's burst out of the stub aligner's window, which reaches 0.5 s past the segment on each side (`MARGIN_SAMPLES`). `NOISE` 0.005 is under the stub aligner's voicing level (0.01), so the background is never taken for speech and every sample outside a mask is a non-zero sample the test compares. The test asserts that every mask is under 2 s, which is one burst with its widening and not a segment of 4 s.

## packages/senselab/tests/pipelines/speech_pii_usecase_test.py (Task 29c)

`pad_s` 0.1 and `fill` silence: the margin of the 1.x parity run (`PADDING_MS` 100) and the fill that needs no frequency; a usecase choice, not a default of the pipeline. The clip is `benchmarks/manifests/wikitongues-simon-cumbrian.yaml`, "Simon speaking Cumbrian" (Wikitongues, CC BY 3.0, Wikimedia Commons): three minutes of a person speaking English with a stereo Vorbis soundtrack at 44.1 kHz, so the downmix and the resample both run. What it finds is evidence, not asserted.

## packages/senselab/tests/text/tasks/pii_spans/pii_spans_memory_test.py (Task 29c)

`TEXTS` are one sentence (the real-weights test's) and the longest text of the edge test, 400 repeats of a 22-character sentence and a name and a number, about 2 400 tokens, the largest prompt of the transformers backend's tests and so its largest activation. The card's used memory is sampled every second around the run, because a server backend reports no request peak.

## packages/senselab/src/senselab/data/pipelines/speech_pii.yaml

The settings were measured with right transcripts (tables below), and with the default recognizer's own transcripts of the six
recordings under `speech_to_text_pieces.yaml` (jobs 35144334, 35145844, and 35147413). There every word that recognizer and
reference share was masked alone with the default mask, its words placed by `qwen-aligner`. `audible`: words with more than
5 ms outside the mask, and wholly outside it. `others`: other words silenced for each word masked.

| times from | words | audible, in part or wholly | wholly | others | mean mask |
|---|---|---|---|---|---|
| segments with the fault of #1182 | 8,721 | 240 (2.8 %) | 177 (2.0 %) | 307 | 109 s |
| **segments now** | 8,880 | 117 (1.3 %) | 68 (0.8 %) | 7.2 | 3.2 s |
| the same, the aligner searching 1 s further on each side | 8,880 | 270 (3.0 %) | 194 (2.2 %) | 9.3 | 3.9 s |
| 3 s further | 8,880 | 1,279 (14.4 %) | 1,211 (13.6 %) | 17.9 | 7.1 s |
| 5 s further | 8,880 | 1,631 (18.4 %) | 1,571 (17.7 %) | 22.3 | 8.8 s |
| the recognizer's word times, no aligner | 8,874 | 568 (6.4 %) | 65 (0.7 %) | 3.0 | 1.2 s |

The first row is low only because its masks are that long. A wider search and the recognizer's word times leave more audible,
so neither is a default. Of the 68, 27 were put by the aligner at another place in their segment (median 0.6 s away), 7 were
spoken outside the segment, and 34 have the same word of the reference at the masked place, so the pairing may be wrong.

That table holds only words written as they were said, in runs of four or more. All words spoken, by the alignment with the
least word error (job 35152431):

| | words | share |
|---|---|---|
| spoken | 14,236 | |
| written as said | 10,412 | 73.1 % |
| another word written | 865 | 6.1 % |
| **nothing written, so never masked** | 2,959 | 20.8 % |
| of these, spoken while someone else spoke | 1,512 | 10.6 % |
| of these, neither that nor a sound such as `mm`, `yeah`, `okay` | 1,022 | 7.2 % |

Names, with the default identifier: words of the reference that name a person, a place, or a company, listed before the
results were seen: 19 mentions, each in two recordings. People in the room, 12 mentions: silent in both recordings for 10, and
in part in one of the two for 2. None of the other 7 is a person: countries (Australia, America) 2, a company (Telewest) 1,
and characters (Garfield, a T-Rex) 4. The instruction leaves countries out on purpose and does not ask for the others; they
stayed audible in 13 of their 14 places, 12 before. So no name of a person was missed, and none of a person outside the room
was there to be missed. The transcripts have 18 of the 38 places as the reference spells them. The other 20 are written
otherwise or missing; most of those in the room were silenced all the same, as the other spelling was marked or a name beside
them was.
Silent in all: 1,185 s of 6,788 before, 153 s after.

### mask_unwritten

`both`: a word that the recognizer did not write is never searched, so the speech it may be in is silenced instead
(#1256). Measured on the six recordings above (6,788 s, 4,741 s of them speech), with the turns of `audio.diarize`, overlaps kept
(jobs 35154003 and 35155295). A word counts as silenced when at least half of it is.

| silenced | unwritten words, of 2,959 | spoken alone, of 1,447 | overlapped, of 1,512 | sound lost | written words lost, of 11,277 |
|---|---|---|---|---|---|
| gaps, margin 0.1 s | 724 (24 %) | 430 | 294 | 923 s | 674 (6.0 %) |
| gaps, 0.3 s | 414 (14 %) | 251 | 163 | 477 s | 185 (1.6 %) |
| gaps, 0.5 s | 283 (10 %) | 189 | 94 | 267 s | 85 (0.8 %) |
| overlaps | 837 (28 %) | 24 | 813 | 314 s | 837 (7.4 %) |
| **gaps, 0.3 s, and overlap** | 1,181 (40 %) | 273 | 908 | 765 s | 1,014 (9.0 %) |

So 60 % of the unwritten words stay audible, and the result is not free of names. No margin reaches 1,825 of them (62 %): they lie under
the time of a written word, 1,036 of them overlapped. The diarizer found 244 s of the 502 s in which people spoke at once, and
78 % of the 314 s it gave were right; with all 502 s found, overlap alone would silence 46 %. The cost is about 15 % of the speech.

The pipeline itself, run on four of the six (jobs 35180122, 35180128, and 35181425), silenced at least half of 757 of 1,872 unwritten
words (40 %) with `both` and of 57 (3 %) with `none`, and 605 s and 147 s of 4,689 s; its rows of gaps and overlaps gave the numbers above.

The rows above are with pyannote, which is behind a sign-up. Version 1 of Sortformer (`nvidia/diar_sortformer_4spk-v1`), which is not,
found less on the same four recordings, with the same transcripts and words (job 35187378). Words are silenced when at least half of them is:

| diarizer | gaps, 0.3 s | overlaps | both, of 1,872 | sound lost | written words lost | overlap found, of 254 s |
|---|---|---|---|---|---|---|
| pyannote community-1 | 260 (13.9 %) | 498 (26.6 %) | 723 (38.6 %) | 477 s | 8.2 % | 131 s of 177 s given |
| Sortformer | 172 (9.2 %) | 428 (22.9 %) | 591 (31.6 %) | 287 s | 7.5 % | 113 s of 171 s given |

Sortformer's license excludes commercial use, it tells at most four people apart, and a recording of 25 minutes did not fit a GPU of
80 GB (job 35186747); that one was given in halves. So it is not the default (`diarize_model`). A run without access to the diarizer it
names is refused before any work.

With `none` no diarizer runs, and `gaps` and `overlaps` are absent (`not-requested`): empty lists would say that no such speech was found.

A mask narrower than the segment around a word with no time was measured too: from the n-th word with a time before it to the
n-th after it. 3 was chosen on the three meetings above, where it hid as much as the segment. These recordings were chosen before
their numbers were seen (job 35151709): AMI ES2002a, IS1000a, and TS3004a, and four Map Task dialogues. Words with no time,
audible in part / wholly:

| recording | segments | words | n = 1 | n = 3 | the segment |
|---|---|---|---|---|---|
| TS3004a, table microphone | 30 s, several speakers | 973 | 13.8 / 11.5 % | 7.0 / 5.9 % | 0 / 0 |
| TS3004a, headsets | 30 s, several speakers | 750 | 12.7 / 9.3 % | 5.2 / 3.9 % | 0 / 0 |
| ES2002a, headsets | 30 s, several speakers | 541 | 4.4 / 2.8 % | 1.8 / 1.3 % | 0 / 0 |
| IS1000a, table microphone | 30 s, several speakers | 906 | 5.0 / 2.9 % | 1.2 / 0.7 % | 0 / 0 |
| TS3004a, table microphone | one speaker each | 852 | 2.2 / 1.1 % | 0.2 / 0 % | 0 / 0 |
| Map Task, the four dialogues | one speaker each | 51 to 243 | at most 1.2 / 0.8 % | 0 / 0 | 0 / 0 |

It leaves words audible in long segments with several speakers, so there is no setting for it (#1261).

### unwritten_margin_s

0.3, of the three in the table above: at 0.1 s the gaps take in 6.0 % of the written words, and at 0.5 s they reach 10 % of the unwritten
ones. It was chosen on these meetings and not tried on others.

### diarize_model

`nvidia/diar_streaming_sortformer_4spk-v2`: the owner's choice (2026-12-30): the pipeline masks unwritten speech without a sign-up. The two diarizers
compared are under `sortformer.py: STREAMING`: of the unwritten words of four recordings of two meetings,
`nvidia/diar_streaming_sortformer_4spk-v2` silences 40.7 % and `pyannote/speaker-diarization-community-1` 40.4 %, and with the
names 11.6 and 10.2 % of the written words. Two meetings do not rank them. The tables here that name no diarizer are with
pyannote.

### align_model

`Qwen/Qwen3-ForcedAligner-0.6B`: no catalogue model is the default of `audio.align`, and of the three that serve it this is the one with a permissive license (Apache-2.0; `facebook/mms-1b-all` is CC-BY-NC-4.0, `drivendata/pasketti-phonetic` bigcode-openrail-m) and which takes the default ASR model's 16 kHz and 180 s per segment.

### mask_doubtful_times

`true`: speech that no segment holds was searched by nobody, so it may hold a name (#1182). Measured on the same six recordings
(job 35145844), with every word that recognizer and reference share masked alone:

| segments | wholly audible without | with | silent for speech in no segment |
|---|---|---|---|
| with the fault of #1182 | 177 of 8,721 | 160 | 1,077 s of 6,788 |
| now | 68 of 8,880 | 68 | 58 s of 6,788 |

So for words that were recognized it finds few of the wrong times: a segment that is long enough for its text is not found. Its
use is the speech that was not recognized. The names of people in the room were silenced equally with and without it.

### expand_to_neighbors

`true`, with a `pad_s` of 0.3 s: the owner chose the wide mask as the default on 2026-12-28, "as long as the setting is adjustable and noted". Neighbors are not taken into the span, which leaves less audible and silences more ("both" below).

Every word was masked alone by the code of `audio.redact`, with `pad_s` 0.3 and the transcript of the reference, its words placed by `qwen-aligner` version 5 or `mms` version 6. Each cell has the share of the words with more than 5 ms outside the mask / wholly outside it / the other words silenced for each word masked. LibriSpeech is 480 clips of dev-clean and dev-other, 9,467 words, one speaker each. The meetings are ES2004a, IS1009a and TS3003a of the AMI corpus: the clips of one speaker (1,437 words; 2,252 where people talk at once), and "all speakers", the 7,118 words of everybody in one transcript with segments of about 10 s or up to 30 s.

| | `mms`: pad only | option | both | `qwen-aligner`: pad only | option | both |
|---|---|---|---|---|---|---|
| LibriSpeech | 0.3 % / 0 / 1.9 | 0 / 0 / 2.6 | 0 / 0 / 4.4 | 0.1 % / 0 / 3.0 | 0 / 0 / 3.2 | 0 / 0 / 5.6 |
| headset | 13.8 % / 0.3 % / 2.0 | 0.6 % / 0 / 2.8 | 0 / 0 / 4.5 | 9.9 % / 0.1 % / 3.9 | 0.1 % / 0 / 4.4 | 0 / 0 / 7.5 |
| table microphone | 15.0 % / 1.0 % / 2.0 | 2.1 % / 0.4 % / 2.8 | 0.4 % / 0 / 4.5 | 10.0 % / 0.4 % / 6.6 | 0.6 % / 0 / 7.4 | 0 / 0 / 12.3 |
| table microphone, people talk at once | 21.3 % / 5.5 % / 1.9 | 9.2 % / 3.6 % / 2.7 | 3.6 % / 2.4 % / 4.3 | 12.7 % / 2.4 % / 6.7 | 2.8 % / 0.8 % / 7.5 | 0.4 % / 0.2 % / 11.6 |
| table microphone, all speakers, 10 s | 18.8 % / 4.1 % / 3.3 | 8.8 % / 3.0 % / 4.3 | 3.6 % / 1.6 % / 7.5 | 10.5 % / 1.6 % / 8.5 | 2.4 % / 0.7 % / 10.8 | 0.5 % / 0.2 % / 16.4 |
| table microphone, all speakers, 30 s | 18.5 % / 2.9 % / 3.1 | 7.8 % / 1.9 % / 4.1 | 3.0 % / 1.0 % / 7.2 | 11.8 % / 2.7 % / 18.3 | 3.8 % / 1.5 % / 20.7 | 1.1 % / 0.6 % / 33.2 |

With 2 % of the words masked, drawn 40 times, `qwen-aligner` silenced 15, 19 and 27 % of the others (pad only, option, both) at 10 s, and 29, 32 and 45 % at 30 s. `qwen-aligner` leaves 2.0 % of the words of LibriSpeech without a time, and 33.8 % of those of all speakers at 10 s; `audio.redact` masks their whole segment, so it silences more than with `mms` and leaves less audible.

Not measured: the words the recognizer or the identifier misses, and the segments of the default recognizer. `benchmarks/word_masks.py` measures the meetings again.

### pad_s

0.3 s, from the table above. Without `expand_to_neighbors` it is all that covers the error of a word's time.

### fill

`silence`: it needs no second setting, and nothing of the sound under it is left. A `bleep` has the peak of the samples it replaces.

## packages/senselab/src/senselab/data/server_settings/pii_spans_vllm.yaml

### memory

The device memory the server holds, in bytes, taken from the 1.x runs of the same w4a16 checkpoint on an H100 of 81 559 MiB: 56 753 KV tokens at `gpu_memory_utilization` 0.90 and 14 345 at 0.45, with 19.78 GiB of weights loaded. The budget difference of 0.45 of the card over the 42 408 tokens is `kv_bytes_per_token` 907 479 (0.865 MiB). What is left of the 0.90 budget after the KV, 24 286.8 MiB, is the weights and the rest: `weights_bytes` 21 238 613 279 (19.78 GiB) and `overhead_bytes` 4 227 966 630 (3.94 GiB of activations and graphs). The same three figures give 14 345 tokens at 0.45 and 0.18 GiB of KV at 0.30, which is the start the 1.x smoke test refused with 0.18 GiB. `kv_requests` 2: the KV cache holds two requests of `max_model_len` tokens, so one full-length prompt is admitted and a second does not wait behind it. The budget is `weights_bytes + overhead_bytes + kv_requests * max_model_len * kv_bytes_per_token`, 40 334 715 845 bytes (37.56 GiB), the bytes vLLM is given as a share of the card. `unbudgeted_bytes` 2 297 094 472 (2 190.68 MiB) is what the server process holds outside that budget (the CUDA context and the like): the memory step of ORCD job 34298976 on an H100 of 81 559 MiB peaked at 41 339 MiB of used memory with the share 0.48 (39 148.32 MiB), and the 2 190.68 MiB between them are not the engine's. The declared device memory of the backend, which placement checks against the first card (the card the worker runs on), is the budget and the unbudgeted bytes, 42 631 810 317 bytes (39.7 GiB). The server takes the share of its card that the budget is, rounded up to 0.01: 0.48 on a card of 81 559 MiB, 0.84 on one of 46 068 MiB; it asks the card for that share and the unbudgeted bytes free, and refuses a card whose total is under the declared bytes (a 24 GB card), a card it cannot read, and a first card that is too small for them. The peak of job 34298976 is above the budget and the unbudgeted bytes together because the share is rounded up (0.4716 to 0.48, 682 MiB); the usecase's own peak is read beside these figures.

### settings

`max_model_len` 8192: a prompt of 6144 tokens (the instruction, the categories and a text of about 4500 words) plus the 2048 tokens of `engine.MAX_NEW_TOKENS` the answer may take; a longer text is refused by the server and reaches the caller as that item's typed fault. Not measured: the e801bc6c ladder (job 28262080) records no token counts. `max_num_seqs` 8: the batch the card is asked to hold; that ladder sent one item per request, so it bounds nothing until batched callers exist. Not measured. `kv_cache_dtype` auto: the model's own dtype, no quantised cache, which would change outputs. `generation_config` vllm: the model repository's `generation_config.json` does not override the greedy sampling the backend requests. `limit_mm_per_prompt` image 0: the task is text only, so no image memory is reserved. `enable_prefix_caching` false: the instruction is the one shared prefix and caching it is a speed-up not yet measured, so outputs stay independent of what the server served before. `flashinfer_sampler` false: FlashInfer's top-k/top-p sampler compiles its kernel at start-up with the CUDA toolkit's nvcc, which the locked env does not put on the path; the H100 start of job 27603492 exited on "Could not find nvcc", and vLLM's own sampler needs no compiler for greedy decoding.

## packages/senselab/src/senselab/data/device_memory/pii_spans_transformers.yaml

### device_memory_bytes

73 079 MiB, 76 628 885 504 bytes: the card's used memory at its peak while the transformers backend served `text.pii_spans` on an H100 of 81 559 MiB (ORCD job 34209075, the memory step; the worker's request peaks were 67.2 GB for a text of about 2 400 tokens and 65.4 GB for one sentence). The checkpoint is dequantised on load, so the figure holds for any text; a card with less is refused at placement.

## packages/senselab/src/senselab/data/device_memory/pii_spans_clairic.yaml

### device_memory_bytes

67457 MiB, 70733791232 bytes: the card's used memory at its peak, sampled each second, while the `clairic` backend served `text.pii_spans` on an H100 of 81559 MiB over the documents of `benchmarks/name_finders.py`, up to about 300 words each, in batches and one by one (ORCD jobs 35167178 to 35265723). One sentence or one text of about 2400 tokens held less, so the figure is of a run over many texts; longer texts may need more. A card with less is refused at placement.

## packages/senselab/src/senselab/data/device_memory/pii_spans_clairic_flash.yaml

### device_memory_bytes

26271 MiB, 27547140096 bytes: the card's used memory at its peak, sampled each second, while the `clairic-flash` backend served `text.pii_spans` on an H100 of 81559 MiB over the documents of `benchmarks/name_finders.py`, up to about 300 words each, in batches and one by one (ORCD jobs 35167178 to 35265723). One sentence or one text of about 2400 tokens held less, so the figure is of a run over many texts; longer texts may need more. A card with less is refused at placement.

## packages/senselab/src/senselab/data/device_memory/decide_clef.yaml

### device_memory_bytes

59127 MiB, 61999153152 bytes: the card's used memory at its peak while the `clef` backend served `text.decide` on an H100 of 81559 MiB (ORCD job 35140251; the worker's request peak was 58.2 GB for an input of 15572 tokens, near the default limit of 16384). A card with less is refused at placement. A raised `max_input_tokens` needs more.

## packages/senselab/src/senselab/data/device_memory/decide_clef_flash.yaml

### device_memory_bytes

22361 MiB, 23447207936 bytes: the card's used memory at its peak while the `clef-flash` backend served `text.decide` on an H100 of 81559 MiB (ORCD job 35140251; the worker's request peak was 21.3 GB for an input of 15572 tokens, near the default limit of 16384). A card with less is refused at placement. A raised `max_input_tokens` needs more.

## packages/senselab/src/senselab/data/device_memory/describe_scene_transformers.yaml

### device_memory_bytes

11.5 GB, what a frame of the default `long_side_px` (896) needs. ORCD job 34669333 (one H100, the sizes under
`describe_scene.yaml`) measured 9.54 GB allocated and 9.71 GB reserved by PyTorch for a frame sent as 896x504. The margin is 1.8 GB:

- 1.1 GB for the frame's shape. The largest frame at the default is square, 896x896, with 3136 patches against 1792. The memory measured at 1792
  and 3520 patches, taken to grow with the square of the patches, gives 10.64 GB for it. The same line gives 20.1 GB at 8160 patches, where
  19.9 GB was measured.
- 0.7 GB for what the driver and CUDA hold on the card outside PyTorch. This is an allowance: the job did not record it.

It does not cover a repair of an invalid reply near the token limit, which by computation needs 3 GB in the text model beside the weights. A larger
`long_side_px` needs more, about 20 GB at 1920 for a 16:9 frame and by the same line about 44 GB for a square one, and placement does not check for it (#792). The figure is used only to place on a cuda card:
a cpu or mps class is not held to it. Where the profile also has a cpu class, a card that is too small is passed over and the task runs on the CPU without a warning (#872), as on
a host with no card; it is refused only where no other class takes it.

## packages/senselab/src/senselab/data/device_memory/describe_scene_transformers_not_deterministic.yaml

### device_memory_bytes

10.1 GB, the same need with the backend param `deterministic` false: 9.4 GB reserved by PyTorch in the same job for a frame of 3520 patches, more than the 3136 of the largest frame at the default, and
the same 0.7 GB for what is held outside PyTorch. The memory hardly grows with the frame there: 10.0 GB were reserved at 8160 patches.

## packages/senselab/tests/data/localize_events_usecase.yaml

The accuracy the `localize_events` usecase asserts on the synthetic clips, against the clips' reference times (owner,
2026-12-25: the references are the target; 1.x's counts are a hint only where model and clips are the same).

### tiou

0.5, the tIoU at which #636's table counted a reference matched, so a count here reads like one there.

### measured_on

H100: every run the minimums come from ran on an H100 (ORCD jobs 34600596, 34603353, 34613030, 34617770). Greedy
decoding repeated every count across those runs, but another GPU type's kernels may flip tokens on a few windows,
which no run has measured; on another type the test writes the counts and skips the minimums.

### point_tolerance_s

1 s: a predicted point within 1 s of a reference event's start matches it (`metrics.event_detection` at a 0.1 s step, 10 steps). The interval boundaries the model gives on these clips sit 0.3 to 1 s from the references (ORCD jobs 34512006 and 34513181), so a point closer than that is as good as the model places a boundary.

### unguarded

`cc-square` measures the model on a real cartoon with a planted square (0 of 5 in every run) and guards nothing.

### min_matched

The count each condition matched in the run of prompt version 2 (ORCD job 34600596, H100, at 8fdb970a), less 2:
square 13, square-noaudio 18, square + clock 16, square-tone 12, square-tone + clock 15 (asked the square); square-tone
20, square-tone + clock 18, tone 17, tone + clock 20 (asked the tone). Greedy decoding gave identical counts in three
runs of prompt version 1 on two partitions (52f16afb; e9f3f96d twice), so the margin is not for run-to-run noise; two
events (10% of a condition of 20) leave room for the numeric drift of another GPU type or a later vLLM, which no run has
measured. `cc-square` (a real cartoon with a planted square, 0 of 5 in every run) has no minimum: it measures the model
on real footage and guards nothing.

The point conditions, the square clips asked `red square appears` as a point label (prompt version 3), take the same
rule from their run (ORCD job 34613030, H100, at ff2c81ba): square 13, square + clock 19 within 1 s of the onsets
(15 and 18 with the `points` paragraph before the rules, job 34607075). The interval conditions of both runs matched
exactly as in the version 2 runs, the prompt of a call without point labels being unchanged.

## packages/senselab/src/senselab/video/tasks/localize_events/vllm_backend.py

### empty_outputs_allowed

1: the batch-invariance case passes this backend with at most one contract item leaving a port empty alone, where every
other backend must fill every port on every item. Every item must still give the same output alone as in a batch.
Qwen3-Omni filled both ports for 63 of the 64 contract clips and answered the 64th with the instant only, with the
same prompt in two runs and with a reworded picture definition in a third, each time a different single clip (ORCD jobs
34610828, 34611226). One is that count; a second empty item fails the case.

## packages/senselab/src/senselab/text/data/conversation.yaml

Every value is inherited from 1.x (`conversation_analysis/data/defaults.yaml`) and unfitted: none has been measured against labelled conversations. The reasons and references are those 1.x gave.

### pause_s

0.2 s: the conventional boundary between talk and pause in conversational speech (Brady 1968; Heldner & Edlund 2010 use the same order). It sits above stop-closure silences, under about 150 ms.

### backchannel_max_s

1.0 s: bounds the typical continuer of one to three words with margin (Ward & Tsukahara 2000 describe them as short responses that do not take the floor).

### backchannel_max_words

3: covers "oh I see" and "yeah yeah yeah" and excludes responses as long as a clause. The value came from the 1.x task brief.

### backchannel_window_s

1.0 s: a short unit is a backchannel only if another speaker is talking at its end or starts within this. 1.x puts it at roughly the 90th percentile of between-speaker gaps in conversational corpora (Heldner & Edlund 2010; Stivers et al. 2009).

### silent_pause_s

0.2 s: the same boundary as `pause_s`, so a pause beside a filled pause is one that ends an inter-pausal unit.

### prolongation_z

2.0: from the 1.x task brief, with no other reason given.

### prolongation_min_words

10: with fewer words a speaker's distribution is too small for a z-score to mean anything. The largest z that n words allow is the square root of n - 1, which is 3 for ten.

### repetition_max_words

3: repetitions are overwhelmingly of one or two words (Shriberg 1994).

### substantive_min_words

2: the smallest count that holds a predicate and an argument ("I work as a nurse": work, nurse). "Yes I do" has no content word under the packaged stopwords, "oh I see" has one, and one can be an echo of the partner. A convention.

## packages/senselab/src/senselab/text/data/dialogue_acts.yaml

### acts

The eleven acts of 1.x, a coarse collapse of SWBD-DAMSL (Jurafsky et al. 1997; Stolcke et al. 2000), in the 1.x order of priority: questions, directive, disagreement, agreement, apology, thanking, greeting or closing, backchannel, statement. The descriptions are new and were written for the language model; no run has compared wordings.

### backchannel_confidence

0.9: inherited from 1.x and unfitted; 1.x gives no derivation. Both backends give it to a contribution `text.turns` marked as a backchannel.

### evaluation

Not a key: the reference the limits of `text.dialogue_acts` are stated on. It is the Switchboard Dialog Act Corpus, human tags, from `cgpotts/swda` on GitHub at 3baa1fe49ebfa0fdb340eb6f69ee770836901cd9 (`swda.zip`, SHA-256 0a08b8dd3992b446c8a920cacf7d246abe1e8a092a1ef7b5a2ed0352de9ccad2). Its licence is stated twice and differently: CC BY-NC-SA 3.0 on the Hugging Face card `cgpotts/swda`, GPL-2.0 in the GitHub repository. It is used for evaluation only, for a non-commercial purpose; no file of it or made from it is committed or redistributed, only the figures.

The sample is 100 conversations drawn with seed 833 and 20 consecutive utterances of each, 2 000 in all: one request of the `vllm` backend. The seed, the size and the mapping were set before the first score, and no rule or prompt was changed after it. Tags map to acts by the coders' manual: qw wh_question; qy yes_no_question; qy^d, ^g and qy^g declarative_question; ad directive; aa and ny agreement; ar and nn disagreement; fa apology; ft thanking; fp and fc greeting_closing; b and bh backchannel; sd and sv statement. The suffixes ^r, ^t, ^c and ^e are dropped, except in ny^e and nn^e. The other tags have no single act: their 361 utterances are shown to the backend and not scored. In 45 more the task found two utterances where the corpus has one. The remaining 1 594 are scored.

The backend `rules` agrees on 1 411 (88.5%, kappa 0.79); always answering `statement` would agree on 60.7%. 1.x gives the same act on each of the 1 950 utterances the task left whole. By act, agreed of tagged: statement 940 of 968, backchannel 383 of 411, agreement 18 of 111 (70 taken for backchannels), yes_no_question 27 of 42, disagreement 15 of 18, wh_question 17 of 17, declarative_question 4 of 12, greeting_closing 4 of 11, directive 1 of 2, apology 2 of 2, thanking none tagged.

The backend `vllm`, with `google/gemma-4-31B-it-qat-w4a16-ct` at 52f3f65bc7a02d555763bc923bd1d9094898219d on one H100, agrees on 1 446 of the same 1 594 (90.7%, kappa 0.84), 35 more than `rules`: 48 more agreements, 31 fewer backchannels and 18 more of the other acts together. By act, agreed of tagged: statement 946 of 968, backchannel 352 of 411 (50 taken for agreements), agreement 66 of 111 (42 taken for backchannels), yes_no_question 34 of 42, disagreement 16 of 18, wh_question 17 of 17, declarative_question 6 of 12, greeting_closing 6 of 11, directive 2 of 2, apology 1 of 2, thanking none tagged. It gives agreement 129 times and declarative_question 22 times. No reply was invalid.

The corpus has human punctuation, which the rules read; recognised speech has worse. It is public, so the model may have seen it in training and its agreement may be too high. Each conversation was one request, so an act near the edge of a request was not tested.

### instruction

New here and unmeasured. It says that words may be wrong and punctuation missing, because the transcript is recognised speech, and that the transcript is data, so that a sentence spoken in it is not followed as an instruction.

### utterances_per_request

20: chosen, not measured. It keeps the answer of one request short; no run has compared sizes.

It does not bound a request over a transcript without punctuation, where a whole turn is one utterance. A made-up 60-minute monologue gives a prompt of 10 452 words; the server's `max_model_len` is 8 192 tokens. That the server refuses it, and that its conversation then fails with a content fault, is read from the code and was not run. Splitting such a turn is #877.

### context_utterances

10: chosen, not measured. The first utterances of a request need what was said before them to be told apart, an answer from a statement above all.

## packages/senselab/src/senselab/text/data/dialogue_act_rules.yaml

### response_max_words

3: inherited from 1.x and unfitted; 1.x states the limit and gives no derivation.

### confidences

Inherited from 1.x and unfitted. 1.x says only that they are the strength of each rule, ordered by how often such a cue misfires in its author's judgement, and are not calibrated probabilities. No single value has a derivation: `wh_question` 0.9, `wh_question_unmarked` 0.6, `wh_question_inside` 0.7, `directive_opening` 0.8, `directive_word` 0.7, `yes_no_question` 0.9, `yes_no_question_unmarked` 0.6, `declarative_question` 0.8, `thanking` 0.9, `apology` 0.9, `greeting_closing` 0.85, `disagreement_bare` 0.7, `disagreement` 0.6, `agreement_after_question` 0.7, `agreement` 0.6, `backchannel` 0.7, `backchannel_filler` 0.5, `statement` 0.3, `statement_filler` 0.1.

## packages/senselab/src/senselab/text/data/lexicon_english.yaml

### lists

The word lists of 1.x (`conversation_analysis/data/lexicons.yaml`), unchanged and not validated against labelled speech. The sources 1.x names: discourse markers from Schiffrin (1987), hedges from Lakoff (1973) and Prince et al. (1982), politeness cues from the lexical subset of Danescu-Niculescu-Mizil et al. (2013) with small positive and negative lists in place of the opinion lexicon that work used, and the `uh` and `um` families from Clark & Fox Tree (2002).

## packages/senselab/src/senselab/labels/data/floor_and_overlaps.yaml

Every value is inherited from 1.x and unfitted, as those of `conversation.yaml`.

### no_gap_no_overlap_s

0.05 s: about two frames of the 20 to 40 ms resolution of word aligners, so a smaller offset cannot be told from 0.

### terminal_window_s

0.5 s: roughly the last one or two syllables at 4 to 6 syllables per second (Jefferson 1984; Schegloff 2000). An overlap that starts there is not competitive.

### yield_window_s

2.0 s: from the 1.x task brief, with no other reason given.

## packages/senselab/src/senselab/labels/data/entrainment.yaml

### n_surrogates

1000: the 1.x default, with no derivation there. It makes 1/1001 the smallest p-value.

### seed

0: the 1.x default. Any whole number serves; it only fixes which re-pairings are drawn.

## packages/senselab/src/senselab/labels/tasks/entrainment.py

`TIE` 1e-12, also from 1.x, keeps a re-pairing equal to the observed one from being missed by rounding; it is absolute, in the unit of the measurement for the proximity. `BLOCK` 1024 re-pairings are drawn at once, a power of two that holds the default in one draw and bounds the memory; it is new here and not tuned. It fixes the random stream, so changing it changes the surrogates.

## packages/senselab/tests/labels/entrainment_test.py

The bound 0.05 on the p-values is the usual level, far above what the inputs give. Seven pairs of distinct values have 5 040 orders, of which one reaches the observed proximity. Six distances that fall steadily have 720, of which two reach the observed convergence. The absolute 1e-9 on a mean of distances between whole numbers up to 100 is for float rounding only. The random inputs of the seed test have 16 turns, enough for two seeds to give different surrogate means; their mean and spread are arbitrary. The property test draws 60 examples of up to 20 turns by three speakers, chosen to keep it quick and not from a measured detection rate.

## packages/senselab/tests/labels/floor_and_overlaps_test.py

The property test draws 100 examples of up to 12 spans of three speakers on a whole-second grid, small enough to compare every pair and coarse enough that spans often touch or coincide. The count is a choice for speed, not measured.

## packages/senselab/tests/text/tasks/conversation/turns_test.py

The property tests draw 300 and 60 examples, chosen for speed and not from a measured detection rate; the second runs the whole task, so it has fewer. The spans drawn for the search are up to 20 short and 2 long ones on a grid of about 60 steps, coarse enough that ties and stretches in no span are common. The comparison count uses 500 words; its bound of 4 a word is the 2 spans open at once and one on each side, and does not depend on the 500. Times in the examples sit well clear of the packaged thresholds. Comparisons of seconds use pytest's default relative tolerance of 1e-6, for float rounding only, as in the other conversation tests.

## packages/senselab/tests/text/tasks/conversation/disfluencies_test.py

The prolongation example has ten words, the fewest `prolongation_min_words` admits, so its z-score is over the packaged 2 and at most 3, the largest ten words allow.

## packages/senselab/tests/text/tasks/conversation/dialogue_acts_test.py

The GPU test repeats eight plain sentences four times: 32 utterances are more than the 20 of one request, so the model is asked twice and the second request carries context. It allows a quarter of the acts to be wrong. That bound was chosen before any run of the model on this task: it catches a model that does not do the task, and is no estimate of its accuracy. The turns are 2 s long, over the packaged 1 s limit of a backchannel, so the model is asked about every one.

## packages/senselab/src/senselab/text/tasks/classify/api.py

### long_text

`window`; 1.x defaulted to `truncate`. Every character is scored unless the caller asks otherwise. A text within the
model's limit is one window and scores the same under both. `scores` is the mean of the windows' probabilities weighted
by their tokens, special tokens included, as in 1.x, so a token two windows share counts twice. 2.x scores the canonical
form of the text (`PlainText`) where 1.x scored the string as given; they differ only for a string that is not canonical.

### overlap_tokens

64 (`OVERLAP_TOKENS`), the default of 1.x's `window_stride`, which stated no reason for it. It is not fitted. It gives a
sentence cut by a window's end up to 64 tokens of context in the next window, at a cost of 64 / 510 = 13% more tokens
read on a long text, and it changes nothing for a text within the limit. No labelled long texts were at hand to fit it on,
and keeping it keeps parity with 1.x; a change needs a comparison on such texts. Under `truncate` it is None: a value
given there is refused, and the resolved params stay valid when a worker reads them again.

## packages/senselab/src/senselab/text/data/classify.yaml

### windows_per_pass

32 windows of one text in a forward pass, 1.x's default `batch_size`. It bounds a pass at 32 x 512 = 16 384 tokens however
long the text is. It shapes speed and memory, not scores: short windows are padded on the right and masked, and one pass
against one window per pass differed by under 1e-6 on both models on CPU (11 windows of a LibriSpeech transcript), where
the run config's `probability` threshold is 0.01. A text of 36 windows, so one full pass, peaked at 1 054 MB of GPU memory
for the sentiment model and 884 MB for the emotion model on an H100 (ORCD job 34656397), against 501 and 331 MB for a text
of one 20-token window. Other values were not timed, so 32 is not fitted to a device.

Windows of different texts never share a pass, so that a text's scores do not depend on what it is batched with; 1.x
packed them. A single text costs what it did in 1.x, and many texts cost more. Warm ms per text, sentiment model, median
of 5 calls (job 34656397, one H100, Xeon Platinum 8462Y+ with 8 threads; all texts of a row are of one length):

| | 1 text, 1.x | 1 text, 2.x | 100 texts, 1.x | 100 texts, 2.x | slower at 100 |
|---|---|---|---|---|---|
| H100, 20 tokens | 6.8 | 5.4 | 0.33 | 5.2 | 15.5x |
| H100, 512 tokens | 9.5 | 8.8 | 2.98 | 8.3 | 2.8x |
| H100, 5000 tokens | 43 | 45 | 32 | 44 | 1.4x |
| CPU, 20 tokens | 31 | 31 | 8.0 | 30 | 3.8x |
| CPU, 512 tokens | 222 | 237 | 197 | 207 | 1.05x |

The emotion model is 17x, 3.3x and 1.5x slower on the H100 at 100 texts. Peak GPU memory at 100 texts of 512 tokens is
519 MB against 1 088 MB in 1.x. Packing windows of different texts is #863.

## packages/senselab/src/senselab/data/catalogue.yaml (text.classify)

### entries

The two models 1.x's `analyze_sentiment` and `classify_text_emotions` load by default, each pinned by the commit whose card
was read on 2026-12-26. `cardiffnlp/twitter-roberta-base-sentiment-latest` at `3216a57f` is CC-BY-4.0 on its card and is the
task's default. `j-hartmann/emotion-english-distilroberta-base` at `0e1cd914` states no license in its card's metadata or
text or in its files, and a request for one on the hub (discussion 10, opened 2023) has no answer from its author; the
record is `LicenseRef-none-stated`, commercial use unknown. Neither is gated. Neither has a `max_input`, which counts
audio samples: a text model's limit is read from its position table, 514 positions less the 2 up to the padding index,
512 tokens for both, 510 of them text.

## packages/senselab/tests/text/tasks/classify/classify_text_parity_test.py

`CHAPTERS` 3 LibriSpeech test-clean chapters, each read as its first utterance and as its whole transcript, so each model
is compared on six texts under both `long_text` rules. One chapter exceeds 512 tokens, which the test asserts, so the
windows, their mean and the cut are compared, not only single windows. More chapters repeat the same two cases.

## packages/senselab/src/senselab/video/data/sample_frames.yaml

The settings of `video.sample_frames` (#828). Every value is 1.x's, from `specs/20261017-104000-video-scene-description/design.md`
("Sampling") at `156acfc2`; none is fitted.

### interval_s

60 s, 1.x's default. It sets how many frames the description pays for, not a property of the video. That design recommends a
longer interval (180 to 240 s) for 27 h of interviews on one laptop.

### scene_threshold

0.3 is the value the feature was asked for. On 1.x's synthetic video with cuts, each cut scored above 0.8 and frames within a
segment below 0.01. It has not been checked on recorded calls.

### analysis_fps

2 frames per second are compared, 1.x's value, so a cut is found within half a second.

### min_scene_gap_s

2 s, 1.x's value: a cross-fade gives one frame and not a burst.

### comparison

A 64x36 thumbnail and 16 bins per channel, 1.x's values. The distance is half the L1 distance of the two histograms, averaged
over the channels. A change of layout (gallery to speaker view, a shared screen) moves most of the colour mass, which is what it
measures.

## packages/senselab/src/senselab/video/data/frame_metrics.yaml

The settings of `video.frame_metrics` (#828). Every value is 1.x's `cv_metrics.yaml` at `156acfc2`, its first choice and not fitted
(same design, "Cheap metrics" and "Camera-off area and letterbox bars").

### long_side_px

896, the size 1.x measured frames at, which was also the size it described them at. `laplacian_variance` and the block size
depend on it.

### near_black

Blocks of 16 px with mean luma of at most 40 and standard deviation of at most 8. A camera-off tile of a call is a flat dark grey
(RGB 26 to 36) with a name on it, so dark and flat together tell it from a dim room, which has texture.

### bars

The levels of `near_black`, applied to whole rows and columns. A bar is removed only as one of a centred pair whose lengths
differ by at most 2 % of the axis, because the letterboxing of a call is symmetric; without that rule a camera-off tile at one
edge was read as a bar. Bars over 75 % of an axis are kept, so a camera-off speaker view, dark everywhere but its name, is not
read as bars. The pilot recording behind the rule had bars over 51 % of its height.

### camera_off

A tile is camera-off with at least 0.6 of its area near-black. 1.x's synthetic camera-off card had 0.96.

## packages/senselab/src/senselab/video/data/describe_scene.yaml

The settings of `video.describe_scene` (#828), from 1.x at `156acfc2` (same design, "Schema" and "Measurements").

### long_side_px

896, 1.x's default, not fitted. 1.x compared 896 and 672 px on five composed call frames twice each: all ten replies parsed at
both sizes. Accuracy at the two sizes was not compared.

### max_new_tokens

3072, for a reply at the two limits below. With the model's own tokenizer, 25 tiles with every distraction named and a space after
each separator are 2198 tokens (1267 without spaces and with `none`), and the remark is at most one token per character for the
scripts tried (Latin, accented, Japanese, emoji): 2698 together. The rest is room for line breaks, which the grammar allows and the prompt asks not to
make. 1.x had 1024: its full reply to a 3x3 gallery took 554, and 512 cut it off.

A reply that ends at the limit is `Absent` (`invalid-reply`), even if its text parses, and is never sent back: the correction sees no
frame, so it would invent what was cut. 1.x sent it back. `vllm` reports it as the finish reason `length`. `transformers` reports
none, so a reply is cut off there when it has as many tokens as the limit and the last is not one of the model's end tokens. The
result's provenance counts it (`cut_off`).

### max_tiles

25, one page of a gallery view of 5x5; not fitted. Without a limit nothing in the schema ends the list, so a constrained model that
repeats a tile runs into the token limit. A longer list is refused on both backends. A recording of larger pages needs this and the
token limit raised together.

The limit alone would make a runaway list a valid reply of 25 tiles. So a reply that lists more tiles than its own `n_tiles` is
refused, and not sent back for correction, as only the frame could tell which is right: a correction could return one tile and pass
as valid. That holds whatever else is wrong with the reply, and for one that is no JSON, whose tiles are counted by their keys. In
the 209 valid replies of ORCD job 34653771 the two were equal, and every runaway list was longer than its count.

### max_notes_chars

500, about four times the length of the one short sentence the prompt asks for (a sentence of 123 characters is 24 tokens); not
fitted. It bounds the text for the same reason.

### prompt

1.x's describe and repair texts, word for word, as version 1 (`describe_scene_test.py` compares them with 1.x's output). The rule on
camera-off tiles answers a 2x2 gallery in 1.x where the model had no valid lighting for the tile without a picture.
`repair_max_chars` is 8192, where 1.x had 4000: the longest reply within the limits above is 8065 characters, and a repair of a
text cut at 4000 loses the tiles after it.

## packages/senselab/src/senselab/data/server_settings/describe_scene_vllm.yaml

The engine of backend `vllm` of `video.describe_scene` (#828), the offline engine `video.localize_events` also runs.

### settings

- `max_model_len` 8192: the pinned processor makes 864 tokens of a 896x504 frame with the prompt, and the text alone is 414 (ORCD
  job 34651303). A square frame has 784 image tokens, so 1198 with the text, and 3072 for the reply make 4270. A repair is 278
  tokens of prompt, a reply of up to 2698, its error and 3072 for the new reply: 6048 and the error.
- `max_num_seqs` 1: the worker sends one item at a time.
- `gpu_memory_utilization` 0.9: the value of `localize_events_vllm.yaml`. A 4B model needs less; the least it needs is not measured.
- `kv_cache_dtype`, `generation_config`, `enable_prefix_caching` and `flashinfer_sampler`: as derived for `localize_events_vllm.yaml`.
- `limit_mm_per_prompt` image 1, video 0, audio 0: one frame per request.
- `mm_processor_cache_gb` 0: as derived for `localize_events_vllm.yaml`, so every frame is processed whole.

## packages/senselab-core/src/senselab_core/runtime/data/absent_causes.yaml (#828)

`invalid-reply`, of `content`: a pinned model, asked greedily and then asked once to correct itself, gave no reply that is valid for
the item. Any task whose value is read out of a model's text may use it. It is `content` because the item was read and answered:
the first answer is kept and reused, as a valid one is. That is a rule of reuse, not a claim that the model would answer the same
again: a greedy reply can differ between runs. It is not `too-long`, where the model refuses the
request unread, nor a fault, where no answer came back. A value is never filled in from a part of an invalid reply.

`not-stated`, of `content`: the model's valid reply leaves out the field that this output holds. The reply's other outputs keep
their values. It is not an empty text, which would read as a remark that was made.

## packages/senselab-core/src/senselab_core/runtime/data/comparison.yaml (#828)

`text@1` holds its content at `content`, so an empty text is an empty output, as an empty array is for the other types. The rule is
the core's, so it also applies to every other task with a text output, such as `text.pii_spans`.

## packages/senselab/src/senselab/video/tasks/describe_scene/ (#828)

**Order of a tile's keys.** The schema holds them in the prompt's order. In ORCD job 34653771 (one H100, 64 synthetic frames of 16x16 px, of
which 58 are distinct) the schema asked for `head_framing` before `other_people_present` and `distractions`, and the prompt showed it
last. Of the 64 first replies of `vllm` 32 were invalid, and so were their repairs. Each counted 1 tile, listed 13 or 14 and ran into the
1024 tokens; one of them asked with 4096 tokens listed 52. The other replies ended within 273 tokens. Three of these frames failed as well with the
arrays bounded at 25 tiles, and with no free whitespace, and were valid without the schema, in the prompt's order. `transformers`, which has no schema, gave 64 valid
first replies of 64. The likely cause is that the model takes a tile to end after `head_framing`.
With the prompt's order, in job 34666118 on the same frames, 0 of the 64 first replies were invalid and none was cut off; the longest
had 249 tokens. Asked without the schema, the model gave the same description for all 64.

**Batches.** Both backends declare `batch_invariant=False`, with the formation of a batch in the key, though each item is sent to the model
alone. In that job 17 of the 64 first replies of `transformers` differed when the same items were sent in batches of 2. For those
compared in detail, the frame, the tokens, the pixel values and the first logits were equal, and the replies part at a token whose two best
scores differ by at most 0.25. Clearing the position offsets the model keeps (`rope_deltas`) changed nothing. With PyTorch's
deterministic algorithms as warnings only, and the model's own scaled dot-product attention, 2 of 8 items still differed; that is not the setting below, which has eager attention. So it is bfloat16 arithmetic at a near tie, not padding or state. For `vllm`
0 of 16 differed, and 0 of 64 in job 34666118. That is one model on frames of 16x16 px, so it is not declared invariant on it.

**Repeats.** Without a deterministic setting `transformers` is not reproducible between runs on a GPU. Job 34666118 asked 16 of these frames, chosen to include known
near ties, 4 times each, each alone: 3 times in one process and once in another. As shipped, 10 of 16 gave more than one reply. In 6
only the remark differed; in 4 so did a value of the scene or its tiles, for one even `layout` and `n_tiles`. The share for ordinary frames is
not measured, and `vllm` was not asked the same way. With PyTorch's deterministic algorithms and either eager or math attention 0 of 16 differed, at a median of 2.99 and 4.09 s
an item against 1.96 s.

**Deterministic arithmetic (#861).** On cuda the `transformers` worker calls `torch.use_deterministic_algorithms(True)` and sets the
model's attention to eager, the faster of the two settings above, around each reply. The call raises on an op without a deterministic version; none did.
It is the default of the backend param `deterministic`, as a caller cannot see that a reply would change. False is for the memory: at 1920 it allocates 9.7 GB against 19.9, so a 16 GB card holds the
frame. The mode is a request's, not the worker's: both are put back after each reply. The launch variable stays in both modes, as CUDA reads it once.
Both are in `senselab.deterministic`, for any generative transformers backend. CUDA's matrix products need `CUBLAS_WORKSPACE_CONFIG`, which it reads when it starts, so the backend's launch sets it. Its value
`:4096:8` is the larger of the two PyTorch documents. The launch digest holds it, and the backend is version 3 (2 reads a rotated video upright).

**At call-frame sizes.** ORCD job 34669333, one H100 at `bd640ae3c`: 3 synthetic 2x2 galleries per size, each asked 4 times, 3 times in
one process and once in another. "As shipped" is the same model without the deterministic setting, with PyTorch's scaled dot-product
attention. No reply was invalid or cut off; they had 248 to 326 tokens. Memory is the device memory PyTorch allocated at its peak in one
reply, and the most it had reserved once that size had run, the sizes run in the table's order.

| Frame, `long_side_px` | Prompt tokens | Frames that differ, shipped / deterministic | Median s, shipped / deterministic | Allocated GB, shipped / deterministic | Reserved GB, shipped / deterministic |
|---|---|---|---|---|---|
| 1280x720, 896 | 864 | 1 of 3 / 0 of 3 | 5.0 / 8.5 | 9.2 / 9.5 | 9.3 / 9.7 |
| 1920x1080, 896 | 864 | 1 of 3 / 0 of 3 | 5.0 / 8.5 | 9.2 / 9.5 | 9.3 / 9.7 |
| 1280x720, 1280 | 1296 | 1 of 3 / 0 of 3 | 5.2 / 8.5 | 9.3 / 11.1 | 9.4 / 12.1 |
| 1920x1080, 1920 | 2456 | 3 of 3 / 0 of 3 | 5.2 / 9.0 | 9.7 / 19.9 | 10.0 / 24.9 |

As shipped, some repeats differed in the tiles, and for one frame in `n_tiles`; the others only in the remark.

*Time.* A deterministic reply takes 1.7 times as long, 27 ms a token against 16. The shipped arm's slowest replies, 26 s at 896 and 98 s at 1280 and
1920, are the first at a prompt length, in both processes. They are not longer replies. The cost is one of about 0.07 s (896) or 0.3 s (1280 and
1920) for each sequence length the process has not met: a later reply that is 1 to 4 tokens longer than any before pays it for those
tokens alone, and a repeat pays nothing. An attention kernel built per shape would do this; the kernel was not identified. Eager attention has no such cost.
So the first 12 replies of a process took 100 s deterministic and 268 s as shipped, and with these sizes the shipped setting is ahead only after some
50 more.

*Memory.* Eager attention holds the scores of every pair of tokens, one layer at a time, so it grows with the square of the image's tokens,
that is with the fourth power of `long_side_px`. The reserved 24.9 GB is PyTorch's cache: it was 9.7 GB until the first frame at 1920 and
then stayed, though later replies at 896 allocated 9.5 GB again. PyTorch frees that cache before it reports a lack of memory. At 1920 a
card needs the 19.9 GB allocated and more for what the cache cannot reuse. No smaller card was tried, so
whether 1920 fits 24 GB is not known. What the backend declares is under `data/device_memory/describe_scene_transformers.yaml`.

Computed, not measured, from the model's config and the attention code of transformers 5.27.1 (8 bytes a pair and head, 16 heads): 1.3 GB beside the
weights (8.9 GB) for the largest frame at the default, 896x896, and 8.5 GB for 1920x1080, where 11 GB was measured. At the
processor's own limit, 4096x4096, it is 550 GB, so a `long_side_px` near 3000 does not fit an 80 GB card. Math attention also
holds every pair, so it was not tried at these sizes.

## packages/senselab/src/senselab/data/catalogue.yaml (#828)

`Qwen/Qwen3-VL-4B-Instruct` at `ebb281ec`, the commit 1.x's transformers backend resolved. The model card at that commit states
`apache-2.0`, the repository ships no licence file and is not gated (read 2026-12-26). It is the default of `video.describe_scene`
and the only model its backends serve.

## packages/senselab/src/senselab/signal/tasks/place.py (#828)

Version 3 leaves `Absent` elements out. A frame with no valid description is `Absent`, so before this one such frame made the whole
recording's joined result impossible. The joined rows alone do not show what is missing: an absent clipping and a measured one that
found none both add no row. The second output, `absent`, holds the spans of the absent elements, each labelled with its cause. With
every element absent the joined result is the first absence, and `absent` holds every span.

## packages/senselab/src/senselab/signal/tasks/summarize.py (#828)

Version 2 adds `min` and `max`, which 1.x's scene summary gave for the counts of tiles and of people. As values on the column's
scale they read the floor in a level column with nothing measured, as `mean` and `median` did.

Version 3 (#1148) gives NaN there, for every statistic and unit: the floor, about -138.47, was read by tables and rules as a very
quiet recording, and a spread of 0 as a steady one. The counts are an output of their own, `counts`, and not columns of `summary`:
`labels.membership` and `signal.changes` read every column, a score shares the unit `1` with a count, so the counts were ranked
as scores, and columns in another unit were refused as mixed.

## packages/senselab/src/senselab/labels/tasks/check_rules.py (#1148)

Version 2 leaves out the float32 nearest to the floor too, as `signal.summarize` does. A track held in float32 has that value and
not the float64 one, so a rule such as `mean < -60` fired on digital silence.

## packages/senselab/src/senselab/multimodal/frames.py (#828)

A clip's digest is over the frame's pixels in its own layout. They are read from the frame's planes, without row padding, for
every layout. PyAV's array was read before. In the locked PyAV 19.1 it raises `ValueError` for some layouts (`bgr0`, `yuv411p`) and
`AssertionError` for others at an odd width or height (`yuv420p`, `yuv420p10le`, `yuyv422`), and for `pal8` it is a pair of the
indices and the palette. So no exception tells the layouts apart, and the palette is added to the planes of a layout that has one.

For the layouts PyAV has an array for, the planes give the same bytes at even sizes, so existing roots keep their value. The
exceptions, over every software layout: planar RGB (`gbrp` and its kin, another plane order), 16-bit 4:4:4 and big-endian layouts, and
`yuv422p10le`, whose array repeats part of the chroma. `signal.crop`'s `pyav` backend is version 2 for them.

`visit` checks a clip's root in the decode that shows its frames, so a task over a clip reads it once.

## packages/senselab/src/senselab/signal/tasks/changes.py (#828)

Two differences from 1.x's `change_points`. A row whose value is missing is passed over: a change between the values on its two
sides is reported from the last row before it to the first after it, where 1.x compared neighbours only and reported nothing. And a
change of layout is two rows, one for each flag column that changes (`layout.gallery` 1 to 0 and `layout.single` 0 to 1), where 1.x had
one row from a name to a name.

## Boxes of the video tools

Every box and point that a video task gives or takes is in pixels of the upright video, at the size of its first frame.
The tiles already were, so a face's box can be compared with a tile's, or with a person's, as it is; to be given as
tiles, its columns are named `x`, `y`, `width`, and `height`. Rows with other columns only are refused, not read as the
whole frame.
Lengths across and down are then alike, and a box keeps its meaning when its tile moves or changes size; shares do not.

## packages/senselab/src/senselab/video/data/tiles.yaml

None of these values is fitted to labeled calls. "1.x prior" is a value 1.x's `data/defaults.yaml` or its spec gave with
a reason, which is repeated here; "1.x literal" is a number 1.x had in code with no derivation. Both are inherited and
unfitted. The two measurements quoted were made in 1.x, on synthetic clips.

### sample_frames

48, a 1.x prior with no reason given.

### sample_margin

0.01, a 1.x literal: the first and last hundredth of the video is not sampled.

### analysis_width

960, a 1.x prior from one measurement: a 4-pixel gutter between two 1280 x 720 tiles merged at 640, where scaling leaves
it 2 pixels, and separated at 960.

### dark_level

0.16, a 1.x prior: a call's canvas is about RGB 26, 0.10 of full scale, and a lit scene is brighter than 0.16.

### gutter_fraction

0.97, a 1.x prior: a gutter is dark over nearly its whole extent, and 3 % tolerates compression noise.

### min_tile_fraction

0.12, a 1.x prior: it rejects slivers and keeps the strip of thumbnails of a speaker view, about 0.15 of the height, whose
tiles are what tell that view from the gallery.

### match_iou

0.90, a 1.x prior with no reason given.

### signature_fraction

0.02, a 1.x literal.

### refine_iou

0.5, a 1.x literal.

### equalize_tolerance

0.1, a 1.x literal.

The confidence of a tile, and whether a frame shows the reference arrangement, are read against the tile as the layout step
found it, before this step changes its size. 1.x reads them against the size after it, so a tile grown by up to a tenth both
ways, an overlap of about 0.83 and less than `match_iou`, has confidence 0 there though every frame shows it.

### label_width_fraction

0.30, a 1.x prior: a name label was about 0.21 of a 960 x 540 tile's width, and the rest is margin.

### label_height_fraction

0.08, a 1.x prior: the same label was about 0.06 of the tile's height.

### border_inset_fraction

0.012, a 1.x prior: the border round the active speaker is 3 to 4 pixels of a 540-pixel tile, and this is 6 of them.

### split

- `sample_frames` 12: 1.x prior with no reason given.
- `width` 1920: 1.x prior; a 1-pixel gutter in a 1080p recording still exists at that width.
- `aspects` 16:9 and 4:3: 1.x prior; a call crops a participant's video to fill its tile, so these are the shapes seen.
- `aspect_tolerance` 0.05 and `max_grid` 4: 1.x priors. The merged pair that prompted the split was 1.9 % off 16:9.
- `seam_search_fraction` 0.04 and `seam_max_gutter_px` 8: 1.x priors with no reason given.
- `seam_min_z` 8 and `seam_dominance` 3: 1.x priors checked on one encoded synthetic pair, where macroblock edges scored
  13 to 16 (99th percentile 13.6) and the true boundary 193. The multiple is what binds; 8 is a floor. Without it a grid
  on block edges was accepted.
- `seam_percentile` 99, `seam_lags` 1 and 3, `seam_band_inset` 0.05: 1.x literals.
- `face_width` 960, `face_min_fraction` 0.5 and `face_max_straddle` 0.2: 1.x priors with no reason given.
- `face_scale_step` 1.1 and `face_neighbors` 5: 1.x literals.
- `face_gap_widths` 1.0: 1.x prior; groups of faces are apart by more than one median face.
- `face_cell_aspects` 1.25 to 2.0: 1.x prior; 4:3 less 6 % to 16:9 and 12 %. It admits the 1.63 cells of one observed call
  and refuses to part two people who share one 16:9 camera, whose halves would be 0.89.

## packages/senselab/src/senselab/video/data/body_pose.yaml

Fitted on half of the labeled people of COCO val2017 (3,232), each in its labeled box, by `benchmarks/body_pose_coco.py`.
OKS is COCO's likeness of a pose to the labels, 0 to 1. "Another's" is the share of people whose pose was more like
another labeled person's. "Overlap" is people whose box shares over a fifth with another's; "low" is boxes under 100
pixels high.

### movenet

The default since 2026-12-29, by the owner's decision: of the models whose terms senselab does not refuse it was the
closest to the labels on every set, and the fastest. Google's model card states no terms for the pictures from YouTube
that it was trained on; the owner accepted that. HRNet and ViTPose came closer, but their weights, or those they were
trained from, state no terms or non-commercial ones.

| `box_scale` | OKS | Another's | Low | Overlap | Overlap, another's |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 0.690 | 4.3 % | 0.586 | 0.571 | 14.1 % |
| 1.1 | 0.689 | 5.3 % | 0.600 | 0.563 | 15.8 % |
| 1.25 | 0.677 | 6.7 % | 0.604 | 0.535 | 20.3 % |
| 1.4 | 0.661 | 8.5 % | 0.599 | 0.499 | 25.4 % |
| 1.5 | 0.647 | 9.4 % | 0.590 | 0.478 | 26.1 % |

1.0: a wider part goes over to another person more often. On all 6,352 people it gave an OKS of 0.690, 4.6 % another's,
and 0.568 where people overlap (16.4 % another's).

The median time per person on one CPU thread, 60 people, was 37 ms with `movenet`, 124 ms with `mediapipe`, and 437 ms
with `rtmw`; on eight CPUs 9, 125, and 76 ms.

The file is Google's own TFLite file of 16-bit weights (version 4), one file of the Kaggle model `google/movenet`,
pinned by its sha256 and run by LiteRT, which the env has for `mediapipe`. Four files were scored on the 658 pictures of
"turned pictures" with `box_scale` 1.0; OKS of the 500 upright people, turned by 0, 90, and 180 degrees:

| File | 0 | 90 | 180 |
| --- | --- | --- | --- |
| Google's, 16-bit weights | 0.811 | 0.459 | 0.278 |
| `Xenova/movenet-singlepose-thunder`, `onnx/model.onnx` | 0.810 | 0.457 | 0.279 |
| Google's, 32-bit weights | 0.810 | 0.439 | 0.279 |
| Google's, 8-bit weights | 0.799 | 0.441 | 0.269 |

The ONNX copy is a conversion of version 4: it puts a point 0.014 % of the box from the 16-bit file in the middle case,
and 1 in 100 more than 2.1 %. Google's 32-bit archive holds version 3 (`3.tflite`), another model: 1.3 % apart in the
middle case and 1 in 100 more than 52 %. 90 % of the points over 10 % apart had a score under 0.3, and among points
that both scored 0.5 or more 1 in 100 was more than 4.8 % apart.

### mediapipe

The network alone runs, by LiteRT, without the `mediapipe` package: its Pose Landmarker always looks for the people
itself and takes no box. On the same pictures it had no pose for about a third of the people. The package also sends
usage reports, which the network alone does not.

| `box_scale` | `looks` | OKS | Another's | Low | Overlap | Overlap, another's |
| --- | --- | --- | --- | --- | --- | --- |
| 1.25 | 1 | 0.507 | 2.7 % | 0.371 | 0.385 | 10.7 % |
| 1.25 | 2 | 0.523 | 4.0 % | 0.388 | 0.387 | 15.0 % |
| 1.25 | 3 | 0.532 | 4.7 % | | 0.387 | 17.3 % |
| 1.5 | 1 | 0.525 | 3.7 % | 0.407 | 0.375 | 14.7 % |
| 1.5 | 2 | 0.537 | 5.9 % | 0.419 | 0.376 | 20.9 % |
| 1.5 | 3 | 0.547 | 6.4 % | 0.430 | 0.381 | 21.4 % |

1.25 and 2. A wider part and more looks raise the mean by up to 0.02 and go over to another person more often, which is
the worse fault: a series over time then holds two people. The second look turns the picture so that the body is upright;
for people who lie it raised the OKS from 0.423 to 0.452. In a video MediaPipe takes the second square from the
points of the frame before; here it is from the same frame, since rows may be of any people and times. Given the same first square, the points equal those of the package up
to 0.05 % of the box in the middle case, less than what a shift of the square by a tenth of a pixel changes (0.25 %).

### rtmw

1.25, the padding of the authors' configurations. On all 6,352 people it gave an OKS of 0.874, 0.9 % another's, and 0.834
where people overlap (4.5 % another's); 1.0 gave 0.866, 0.8 %, 0.826, and 3.4 % on the half. The score is the lower of the
heights of the two curves the network gives a point, which is no probability.

Threads: ONNX Runtime starts one for each processor of the computer. In a job that may use fewer, those threads
wait for each other and a person took several seconds; the worker starts as many as it may use.

### turned pictures

What the page says of them. OKS with the picture and its box turned counterclockwise, 95 % intervals over pictures or,
for the drawn infants, over clips. "Upright" is 500 people of COCO val2017 by chance, one of a picture, whose trunk is
within 45 degrees of upright; "lying" is the 158 others, one of a picture; "drawn infants" is 600 frames of the 12 clips
of MINI-RGBD, on their backs with the head up.

| Backend | People | 0 | 90 | 180 | 270 |
| --- | --- | --- | --- | --- | --- |
| `movenet` | upright | 0.811 (0.792-0.829) | 0.459 (0.434-0.484) | 0.278 (0.255-0.301) | 0.453 (0.427-0.479) |
| `movenet` | lying | 0.737 (0.700-0.773) | 0.509 (0.468-0.549) | 0.422 (0.383-0.461) | 0.562 (0.521-0.604) |
| `movenet` | drawn infants | 0.941 (0.918-0.957) | 0.802 (0.755-0.843) | 0.576 (0.449-0.701) | 0.782 (0.694-0.854) |
| `mediapipe` | upright | 0.704 (0.681-0.728) | 0.158 (0.146-0.171) | 0.114 (0.103-0.126) | 0.192 (0.175-0.207) |
| `rtmw` | upright | 0.919 (0.909-0.928) | 0.899 (0.887-0.909) | 0.774 (0.752-0.795) | 0.900 (0.889-0.911) |
| `mediapipe` | lying | 0.520 (0.479-0.562) | 0.338 (0.296-0.384) | 0.254 (0.224-0.289) | 0.450 (0.404-0.495) |
| `rtmw` | lying | 0.882 (0.860-0.902) | 0.862 (0.834-0.886) | 0.791 (0.753-0.827) | 0.863 (0.836-0.888) |
| `mediapipe` | drawn infants | 0.936 (0.909-0.954) | 0.220 (0.184-0.256) | 0.112 (0.065-0.172) | 0.217 (0.190-0.246) |
| `rtmw` | drawn infants | 0.963 (0.954-0.970) | 0.964 (0.955-0.970) | 0.962 (0.950-0.970) | 0.959 (0.946-0.969) |

That of `movenet` on the upright people fell from 0.53 to 0.26, 0.13, and 0.25. The median score of `mediapipe` on the upright people stayed at 0.96 or more; on the drawn infants it fell from 0.99 to
0.16 to 0.50.

## packages/senselab/src/senselab/video/data/face_landmarks.yaml

Inherited from 1.x and unfitted, but for the meaning of the rate.

### max_fps

8, 1.x's `fps`: it keeps nods and shakes, 0.5 to 4 Hz, within the sampling limit and catches most blinks once. 16 suits
blink counts. The frames are the first at or after each eighth of a second, by their own
times, as in 1.x.

### tile_width

640, a 1.x prior: above the model's own inputs of 128 to 256 pixels.

### motion_width

160, a 1.x prior with no reason given. 1.x thinned every tile by one stride, set by the widest; here each tile has its own.

### long_side_fov_deg

The field of view along the longer side of a tile, so that one value holds for a picture held upright or across. 67,
from published figures of phones' main cameras and of webcams, none of them chosen on face pictures:

| Camera | Published figure | Along the longer side |
| --- | --- | --- |
| iPhone 13 Pro Max, main camera, video format | [67.1, what iOS reports to an app](https://developer.apple.com/forums/thread/714978) (`videoFieldOfView`, a developer's report) | 67.1 |
| iPhone 16, main camera | [26 mm, 35 mm equivalent](https://support.apple.com/en-us/121029) | 67.3 |
| Pixel 9, main camera | [82 degrees](https://store.google.com/us/product/pixel_9_specs), taken as diagonal; the page does not say | 69.6 |
| Logitech C920 webcam | [78 diagonal, 70.42 horizontal](https://support.logi.com/hc/en-hk/articles/360023307294-C920-Technical-Specifications) | 70.4 |
| Logitech Brio webcam | [90 diagonal, 82.1 horizontal; adjustable to 78 and 65](https://hub.sync.logitech.com/brio/post/brio-brio-4k-specifications-BJKhhCqWmecRhPD) | 82.1 |
| Logitech C270 webcam | [55 diagonal](https://www.logitech.com/en-sg/products/webcams/c270-hd-webcam.html) | 48.8 |

A phone's equivalent focal length f is by the diagonal of 36 x 24 mm (43.27 mm), so the long side of its 4:3 sensor is
2 atan(17.3 / f), and a 4:3 diagonal d gives 2 atan(0.8 tan(d / 2)). A 16:9 webcam's diagonal d gives
2 atan(0.872 tan(d / 2)). Video with stabilization crops a phone's frame further. The median of the six is 68.5; 67 is
the one figure stated for video.

A cropped picture spans less than its camera: a square crop of a 16:9 picture from a camera of 70 degrees spans
2 atan(tan(35) 9 / 16) = 43. A wrong value, computed with the fit on the canonical face turned to the camera 20 degrees
to the side, fitted with 67:

| The camera's true value | Head yaw off by | Head pitch off by | Gaze yaw off by | Distance |
| --- | --- | --- | --- | --- |
| 43 | 3.3 | 1.8 | 2.2 | 65 % |
| 49 | 2.1 | 1.2 | 1.4 | 73 % |
| 55 | 1.2 | 0.7 | 0.8 | 81 % |
| 75 | 0.5 | 0.4 | 0.4 | 114 % |
| 82 | 0.9 | 0.7 | 0.6 | 128 % |
| 95 | 1.4 | 1.1 | 0.9 | 159 % |
| 121 | 1.9 | 1.7 | 1.2 | 252 % |

On 432 faces of FairFace turned to places up to 35 degrees off the middle, the head angles changed, median and 90th
percentile, by 2.2 and 7.3 degrees with each view's own value (79 to 121 degrees), and by 3.4 and 8.1 with 67 (before
this setting, with 63 from top to bottom: 2.7 and 7.9). MPIIFaceGaze's cameras are of 62 to 66 degrees.

MediaPipe's face geometry assumes 63 from top to bottom, and its release 0.10.33 spreads the mesh by its depth without
turning it, so its own head angles held about half of the direction from the camera to the face. The angles are
therefore fitted here to the points' x and y by a perspective camera, with the canonical face and weights of the pinned
model, and given against the line to the camera.

### num_faces

Unset: every face the model finds. The worker then asks for 896, the boxes that the model's detector proposes in a
picture, which it cannot exceed. The number costs nothing by itself (0.10.33 on four cores of a CPU node, one photograph
drawn several times in a tile, 12 frames, each moved by a pixel):

| Tile | Faces drawn | Asked for | Found in each frame | Time a frame |
| --- | --- | --- | --- | --- |
| 640 x 360 | 2, of 170 and 110 px | 1, 2, 3, 896 | 1, 2, 2, 2 | 7, 13, 13, 13 ms |
| 640 x 640 | 4 | 2, 4, 896 | 2, 4, 4 | 13, 24, 25 ms |
| 640 x 640 | 9 | 2, 9, 896 | 2, 9, 9 | 13, 50, 56 ms |

With a limit, the model follows the faces it has and runs its detector only when it has fewer than the limit; without one
it always runs. So with a full limit it looks for no other face, and when it loses those it follows a frame can have none:
with three moving faces and a limit of 2, no face was measured in 5 of 10 frames, and without a limit 2 or 3 in each. With one
face looked for, the model also smooths its values over time; with more, they are those of a new model at each frame (within
4e-5). On one video of one face the change from 1 to 2 moved the yaw by up to 1.3 degrees
and one blendshape by 0.39. 1.x looks for one: `num_faces: 1` equals it.

`n_faces` comes from the face detector inside the pinned model file, run on its own at `min_face_detection_confidence`: with
one face looked for, the landmarker itself never reports a second. It took 1.9 ms a frame beside 7.8 for the landmarks (M1). A
photograph at five places in a tile, by the width of the face:

| Tile | Found and measured at every place | At some | At none |
| --- | --- | --- | --- |
| 640 x 360 | 62 px (9.8 %) | 53 to 60 px | 49 px (7.7 %) |
| 480 x 640 | 62 px (9.7 %) | 49 to 60 px | 43 px (6.7 %) |
| 320 x 180 | 37 px (11.5 %) | 28 to 31 px | 25 px (7.7 %) |

Between the two a face was sometimes counted and not measured. A plain tile and one of noise count none.

### min_face_detection_confidence

0.5, MediaPipe's default, as in 1.x.

### min_face_presence_confidence

0.5, MediaPipe's default, as in 1.x.

### min_tracking_confidence

0.5, MediaPipe's default, as in 1.x.

## packages/senselab/src/senselab/video/data/gaze.yaml

The three values are made of published measures of the eye and eyelids, in mm. None is fitted to a picture, and the
estimate is not calibrated to a person or a camera.

| Symbol | Value | Meaning | Source |
| --- | --- | --- | --- |
| R | 13.9 | center of the eye's rotation behind the front of the cornea: mean of 15.3 (horizontal) and 12.5 (vertical) | Ohlendorf, Schaeffel, and Wahl, Ophthalmic Physiol Opt 42:376 (2022), doi 10.1111/opo.12940 |
| I | 3.6 | iris behind the front of the cornea | the lens's front in Gullstrand's schematic eye |
| W | 25.45 | eye width from corner to corner: 25.8 men, 25.1 women | van den Bosch, Leenders, and Mulder, Br J Ophthalmol 83:347 (1999), doi 10.1136/bjo.83.3.347 |
| | 3.7 | pupil's middle above the inner corner | the same |
| | 1.9, 2.0 | outer corner above the inner one, men and women | the same |
| | 10 | outer corner behind the front of the cornea | the same |
| | 5.84 | inner corner before the outer one | MediaPipe's canonical face |

So the iris turns on a radius r = R - I = 10.3, the pupil is P = 3.7 - 1.95 / 2 = 2.725 above the middle of the two
corners, and that middle is c = 10 - 5.84 / 2 = 7.08 behind the front of the cornea.

Of the eyelid study only the abstract and the captions of its figures were read: the paper's PDF could not be fetched
without a browser. The abstract gives the method, the 0.7 mm between men and women, and the eye's growth of 3 mm from
about 12 to 25 years. The values of its rows in the table (25.8, 25.1, 3.7, 1.9, 2.0, and 10) are not verified against
the paper.

How far each constant moves the angle, over a plausible spread of its measure:

| Measure | Spread | Constant | Angle |
| --- | --- | --- | --- |
| Pupil above the corners' middle | 2.725 +- 1 mm | `eye_vertical_neutral` -0.068 to -0.146 | 5.6 degrees of pitch in every row |
| Center of rotation | 12.5 to 15.3 mm | `eye_gain_deg` 164 to 125, `head_gain` 0.61 to 0.70 | the eye's part by +16 to -12 %; 1 degree at a head turned 20 degrees |
| Eye width | 23 to 28 mm | `eye_gain_deg` 128 to 156, `eye_vertical_neutral` -0.118 to -0.097 | the eye's part by -10 to +10 % |
| Corners' depth | 7.08 +- 1 mm | `head_gain` 0.76 to 0.57 | 2 degrees at a head turned 20 degrees |

The gaze is a unit vector with x to the picture's right, y up, and z toward the camera. With `k` the gain in radians
(`W / r`), `n` the neutral height, `h` the head gain, `a` and `c` the iris's offset along and across the line of the eye
corners (`eye_horizontal`, `eye_vertical`), and `e`, `u`, `f` the picture's parts of the head's line of the corners, its
up, and its forward direction:

    g_xy = k (a e + c p) + k n u + h f,   p = (e_y, -e_x)
    pitch = asin(g_y),   yaw = atan2(-g_x, sqrt(1 - |g_xy|^2))

A look with `|g_xy| >= 1` gives no value. It follows from the made eye: the iris sits at `r g` from the eye's center of
rotation, which is `P` up and `R - c` behind the middle of the corners, so its offset in the picture is
`P u - (R - c) f + r g`; the corners are `W e` apart. `e`, `u`, and `f` are those of the head angles of
`video.face_landmarks`, so the eye's narrowing with the turn is taken from the pose.

A tilted head is read as an upright one. On a made eye with these measures, at the middle of the picture, the largest
error of pitch or yaw over gazes on the camera and 10 degrees off it each way, rolls of 0, 45 degrees either way, and 85,
and 48 directions of the head's turn is:

| Head turn, degrees | 0.5 | 20 | 28 | 35 | 45 | 55 |
| --- | --- | --- | --- | --- | --- | --- |
| Error, degrees | 0.2 | 0.6 | 1.0 | 1.4 | 2.6 | 4.5 |

Adding the head's angle to the eye's gives 0.1, 2.5, 5.2, 8.7, 16.2, and 29.2. Away from the middle of the picture the
eye is seen at an angle and its offsets shear: up to 0.6 degrees 10 degrees off the middle, 1.9 at 20, and 6 at 35.

On 1,792 pictures of 15 adults with known gazes (MPIIFaceGaze, fields of view as 63 degrees), a research script of the
same anatomy gave 6.8 degrees in the median and 12.6 at the 90th percentile; with one radius each way (15.3 and 12.5),
6.7 and 12.6; with 1.x's constants on the same head angles 11.3 and 20.8. Constants fitted to those pictures are not
used: their license is non-commercial.

The built tools (degrees, median and 90th percentile; MediaPipe on CPU), 67 unless said:

| Pictures | Faces with a gaze | Error | At the camera, same faces |
| --- | --- | --- | --- |
| MPIIFaceGaze, as they are | 1,797 of 1,797 found | 6.8 / 13.2 | 14.9 / 23.1 |
| the same, tilted 20 degrees | 1,796 | 6.8 / 13.4 | 14.8 / 23.1 |
| the same, tilted 45 degrees | 1,792 | 6.9 / 13.4 | 14.8 / 23.1 |
| the same, each camera's own field of view | 1,797 | 6.8 / 13.2 | 14.9 / 23.1 |
| Rendered heads, each view's own field of view | 4,009 of 4,124 found | 12.6 / 24.5 | 28.0 / 49.4 |
| Rendered heads | 4,015 | 13.1 / 25.0 | 28.0 / 49.4 |

31,104 views were rendered; faces were found in 13.3 %, 159 px wide in the median of 1280. The faces of MPIIFaceGaze are
285 px wide in the median. The pitch is off by +0.8 degrees in the median on the adults' pictures and -9.2 (own field of
view) and -9.7 (67) on the rendered heads, whose head pitch reads 6.1 and 7.0 degrees low. The gaze changes by 0.28 of
the true change up and down, and 0.62 to the sides, on the adults' pictures.

By the head's turn as estimated, rendered heads with their own field of view, limit 90:

| Head turn | Faces | Error | At the camera | Without gaze |
| --- | --- | --- | --- | --- |
| 0 to 28 | 2,466 | 12.1 / 23.3 | 20.7 / 40.7 | 0.5 % |
| 28 to 45 | 1,593 | 13.7 / 26.6 | 37.5 / 57.4 | 2.4 % |
| over 45 | 65 | 21.4 / 42.4 | 45.9 / 65.3 | 21.5 % |

The 30 pictures of `fit_gaze_constants.py` give 7.1 / 12.8 with the packaged constants.

### eye_gain_deg

W / r in degrees: 141.571.

### eye_vertical_neutral

-P / W: -0.107.

### head_gain

(R - c) / r: 0.662. As the head turns, the iris, behind the corners, moves against them, so the eye's offset holds a
share of the head's forward direction.

### max_head_turn_deg

45 degrees of the head's turn from the line to the camera, yaw and pitch together. The widest limit at which, on the
rendered heads with either field of view, every 5-degree band of estimated turn up to it has a 90th percentile below that
of "at the camera", and no wider than the 45 degrees to which those heads are turned. In the bands the 90th percentile is
0.44 to 0.81 of that of "at the camera" (31.0 against 68.1 at 40 to 45). Over 45 the estimates are misfits of the head's
pose, 40 of them in 45 to 50 with a ratio of 0.61 to 0.68. A made eye is within 5 degrees up to 55. Few real pictures
turn past 28: 8 to 21 of each set of MPIIFaceGaze, 90th percentile 17.4 to 23.0 against 24.9 to 29.3. At this limit 2.6 %
(67) and 2.8 % (own) of the faces found on the rendered heads have no gaze, and none of MPIIFaceGaze.

## The detector of video.face_boxes

YuNet, with the settings of `video.face_embeddings`, so that both give the same faces. Faces counted on four files of
the repository, by eye 1, 3, 0, and 7 (a call filmed from a laptop, so tilted), the frames taken every 15; the first
number is that of the frame read 960 pixels wide, or as it is when narrower, the second that at 1920:

| File | By eye | Haar cascade, as `count_faces` in 1.x | MediaPipe's detector | YuNet |
| --- | --- | --- | --- | --- |
| single_person.jpg, 408 x 544 | 1 | 3, 3 | 0, 0 | 1, 1 |
| three_people.jpg, 720 x 479 | 3 | 3, 3 | 0, 0 | 3, 3 |
| no_people.jpeg, 4608 x 3456 | 0 | 0, 0 (1 at 640) | 0, 0 | 0, 0 |
| video_48khz_stereo_16bits.mp4, 9 frames | 7 in the first | 0 to 4, 1 to 6 | 0, 0 to 1 | 5 to 7, 6 to 7 |

Two of the three Haar boxes on the first file are parts of a coat; those of the video were not looked at one by one.
The seven of YuNet in the video's first frame at 1920 are the seven faces. MediaPipe's is the model for near faces inside
the Face Landmarker: `n_faces` of `video.face_landmarks` has its count. YuNet's own license is MIT, but its training data
has non-commercial terms, for which it was refused until #1371: a refusal is seen, a count of 0 for three people is not.

The default since #866 is Metrika's detector, see `face_boxes_metrika.yaml`. MediaPipe's full-range model, the default
before it (`face_boxes_mediapipe.yaml`), counts at its packaged settings 1, 3, 0, and in the video, read twice a second, 2 to 5; the Haar cascade counts 1 to 6 there in every 15th frame.

## packages/senselab/src/senselab/video/data/match_boxes.yaml

Chosen on made clips of moving people, seeds 500 to 529 of `home` and `crowd` in `packages/senselab/tests/video/track_cases_fixture.py`: two finders look at the same people, each misses a tenth of the boxes, and each has its own size, place, and jitter. A row with a wrong track mixes the data of two people and nothing shows it, while one without a track is counted, so wrong tracks weigh more. To count again: `benchmarks/match_boxes_made.py`. No recorded video was used.

### tolerance_s

0.1 s, the time between two frames at the 10 a second that `video.track` asks for. Rows of the best share of the union, 0.3 or more, in `home`, when all boxes are that much later: 1,049 of 1,159 right and 1 wrong at 0.1 s, 789 of 1,026 and 9 at 0.2 s.

### min_overlap

0.5 of the smaller box, and 0.3 of the union. Faces of `crowd`, 8 against 10 frames a second, at a margin of 0.25: of about 12,070 rows whose person has a box, 11,959 got it and 4 a wrong one at 0.5 of the smaller, 11,977 and 7 at 0.3. By the union 12,015 and 0 at 0.3, but 10,630 and 0 at 0.5, as two finders box a face differently.

### margin

0.25. The same clips, right and wrong: without a margin 12,002 and 24, with 0.1 11,988 and 17, with 0.25 11,959 and 4, and with 0.5 11,818 and 3 by the smaller box; by the union 12,028 and 1, 12,026 and 0, 12,015 and 0, and 10,478 and 0. In boxes of whole bodies, which overlap more, it costs more: of 12,188 rows 9,466 right and 154 wrong without it, and 8,361 and 30 with 0.25.

## packages/senselab/src/senselab/video/data/track.yaml

The tracker is our own, on one more rule than the known ones have: where the next best match is nearly as good as the
best, both tracks end. The settings but `margin` were fitted on made boxes with known people, of five sets of rules in
`packages/senselab/tests/video/track_cases_fixture.py`; `margin` was chosen on recorded videos. They were fitted by hand on the
first two sets, all but the two of the turn. The third, `home`, was written before that fit, read once after it, and
used for `usual_rate_hz` alone; its camera only shakes. The other two, `turning` and `seated`, are of a row of people: see `turn_cost`. (The second was meant
for that: there the first version had 137 swaps at 25 frames a second, against 10 of SORT, as it took wrong boxes far off for
someone it had just lost. So `reach` came to grow with time, lost people came to be remembered, and a third set was made.)

Swaps, breaks, and boxes without a track in the third set, 100 clips of 30 s for each rate. A swap is a track that goes over to
another person, or to a wrong box and back; a break is a person who gets a new track. The known trackers are those of
`trackers` 2.7.1 (Apache-2.0), and Norfair 2.3.0 (BSD-3-Clause), told to give a track from the first box they can, and to
wait 1 s for a person. They had the boxes alone, each with a score of 1, and so no pictures, which BoT-SORT needs to take out
the camera. SORT starts a track from a score of 0.1, and Norfair takes boxes that overlap by 0.3 or more; all else is their
default. Nobody tuned them on these clips, and ours was tuned by hand, which favors ours. To count again:
`benchmarks/compare_trackers.py`, with `cases`, `crowd`, `home`, `turning`, or `seated`.

| Tracker | 30 fps | 12 | 6 | 4 | 2 | 1 |
|---|---|---|---|---|---|---|
| Boxes | 126738 | 49091 | 26630 | 16925 | 7675 | 3884 |
| SORT | 64/1123/1642 | 107/1956/4897 | 45/1997/6699 | 57/1605/5958 | 9/618/3658 | 3/354/2383 |
| ByteTrack | 95/938/1367 | 120/1183/2261 | 97/1494/4091 | 124/1407/4504 | 32/778/3214 | 15/383/2231 |
| OC-SORT | 88/1010/1533 | 127/1517/4427 | 58/1628/6117 | 71/1468/5715 | 11/606/3609 | 7/342/2358 |
| BoT-SORT, boxes only | 86/1052/1294 | 138/1791/3681 | 90/1926/5365 | 88/1638/5064 | 21/788/3229 | 8/448/2073 |
| C-BIoU | 93/905/1098 | 126/1140/1659 | 107/1469/3017 | 123/1447/3516 | 37/894/2776 | 17/506/1952 |
| Norfair | 88/1883/0 | 145/7023/0 | 83/7099/0 | 107/5748/0 | 37/3143/0 | 24/1772/0 |
| both margins 0 | 60/930/0 | 91/1560/0 | 82/2030/0 | 151/2194/0 | 77/2188/0 | 40/1690/0 |
| both margins 0.25 | 51/1087/0 | 63/1727/0 | 54/2210/0 | 101/2355/0 | 69/2227/0 | 35/1702/0 |
| `margin` 0.1, `turn_margin` 0.5 (packaged) | 53/1081/0 | 66/1728/0 | 59/2183/0 | 108/2322/0 | 73/2219/0 | 37/1699/0 |
| both margins 0.5 | 67/1207/0 | 61/1895/0 | 50/2331/0 | 90/2450/0 | 60/2267/0 | 32/1712/0 |
| `margin` 0.5, no turn looked for | 63/1173/0 | 65/1864/0 | 56/2297/0 | 103/2432/0 | 63/2261/0 | 35/1709/0 |

So as packaged it swaps least at 30 and 12 a second, and at 6 about as little as SORT and OC-SORT, which leave a quarter of
the boxes out there. At 4 and less the known ones swap less. In the first set, of people who cross,
meet, turn back, hide each other, and leave, at 10 a second: 27 swaps and 295 breaks; with both margins 0.5 14 and 543, with
both 0 83 and 168; the known ones 96 to 119 and 169 to 304.

### lost_s

1 s. In the first set, with the first version, 2 s had 18 swaps and 459 breaks at 10 a second where 1 s had 2 and 577: someone
who sits down in the place of another is taken for them. 0.5 s bridges no missed box at 2 a second.

### margin

0.1 of the size of a box, chosen on 2026-12-29 on recorded videos: it was 0.5 before, fitted on made clips, and where people
overlap that ended tracks at almost every step. A swap is worse than a break, as nothing shows it, but tracks of a few boxes
are of no use either. Swaps, breaks, boxes without a track, and IDF1 (the share of boxes that are right when each person has
one track, in %), counted by `benchmarks/compare_trackers_recorded.py`:

| Videos and rate | SORT | OC-SORT | ByteTrack | C-BIoU | `margin` 0 | 0.1 | 0.5 |
|---|---|---|---|---|---|---|---|
| ChildPlay, 30 | 0/40/910/98.8 | 0/29/900/99.0 | 0/35/904/98.9 | 0/33/50/99.1 | 0/31/0/99.2 | 0/31/0/99.2 | 0/46/0/99.0 |
| ChildPlay, 10 | 1/70/953/97.7 | 1/37/916/98.4 | 0/37/904/98.5 | 0/32/48/99.1 | 0/35/0/99.2 | 0/35/0/99.2 | 0/45/0/98.9 |
| ChildPlay, 5 | 4/276/1323/90.7 | 4/162/1182/93.5 | 8/87/988/96.0 | 5/46/69/98.5 | 2/35/0/98.8 | 2/36/0/98.8 | 2/43/0/98.5 |
| MOT17, 30 | 545/617/771/75.9 | 615/500/629/77.4 | 638/453/571/76.3 | 716/412/403/77.1 | 512/1089/0/69.4 | 475/1166/0/69.0 | 323/2672/0/59.5 |
| MOT17, 10 | 463/618/989/75.8 | 594/530/885/74.2 | 558/446/687/75.2 | 682/404/502/74.3 | 354/867/0/69.7 | 323/927/0/69.5 | 225/1797/0/59.9 |
| MOT17, 5 | 398/565/1281/69.3 | 474/482/1161/69.3 | 570/423/868/71.5 | 643/391/653/70.2 | 269/778/0/69.8 | 261/784/0/69.5 | 171/1314/0/58.6 |
| DanceTrack, 20 | 344/369/643/72.7 | 528/235/506/72.9 | 380/254/529/75.4 | 463/202/252/75.3 | 235/1371/0/57.4 | 147/1975/0/54.6 | 59/19357/0/33.4 |
| DanceTrack, 10 | 706/496/788/65.1 | 1137/327/616/63.1 | 759/265/542/69.7 | 872/205/257/66.2 | 376/1705/0/53.9 | 223/2330/0/50.4 | 64/14178/0/31.7 |
| DanceTrack, 5 | 1586/1029/1458/45.1 | 2112/692/1092/47.9 | 1749/416/726/51.9 | 1709/285/345/53.3 | 652/2110/0/48.2 | 461/2766/0/45.2 | 76/10768/0/28.3 |

ChildPlay: 401 clips with the heads of children and adults as labeled. MOT17: seven videos of pedestrians, boxes of the
detector FRCNN. DanceTrack: 25 videos of dancers with their bodies as labeled, 20 frames a second.

Checked once after that, on videos not used before, the 98 test videos of PersonPath22 at the labels' 5 frames a second:

| Tracker | swaps | breaks | boxes without a track | IDF1 |
|---|---|---|---|---|
| SORT | 3525 | 7492 | 16911 | 71.0 |
| OC-SORT | 4993 | 6158 | 15187 | 71.9 |
| `margin` 0.1 | 4395 | 16307 | 0 | 63.8 |
| `margin` 0.5 | 1720 | 41900 | 0 | 51.4 |

There 0.1 is better than 0.5, and SORT better than both: in a crowd the boxes alone say too little for our rule. This result
was not used to choose again.

### remembered_s

5 s. Someone missed beside a person who was lost before got that person's new boxes: 7 swaps in the first set at 10 a second and 14 at 5,
against 2 and 6 with 3 s or 5 s.

### reach_at_once

0.5 of the size of a box. The three `reach` settings were fitted together. A fixed 2 took wrong boxes and neighbors for
someone missed for one frame: 42 swaps in 40 clips of the second set at 25 a second, against 8.

### reach_per_s

3 sizes of a box for each second without one; 2 lost more people who walk at 3 a second, 4 swapped a little more.

### reach

1.5, the most, whatever the time; 2 swapped more in the second set (16 against 8 at 25 a second).

### turn_cost

0.7 for each size of a box. A camera that turns moves all boxes by one shift, and at 38 degrees a second and 10 frames that
is about the distance between neighbors: each track went over to the next person. So each shift that brings a track to a box is
tried. It was fitted on clips of a row of people made for that, not kept, with other seeds of the sets, and with the number of
tracks below. With 0.35 a still row in which boxes were missed had 213 breaks in 25 clips at 10 frames a second, with 0.5 it had
27, and with 0.7 none; a row before a camera that turns at 4 degrees a second had 1388, 796, and 381. More costs swaps in a fast
turn: at 60 degrees 135, 316, and 875, and 2181 with 1.

In a row where a box is missed at one end as someone enters at the other, a shift by one place gives every track a box, and
no shift all but one. So where the boxes fit without a shift as well, but for a track that has none, the tracks end. Without
that rule the still row had 6 swaps with 0.35, and the slow turn 103. To end them whatever the boxes fit without a shift had as
few swaps, and in a turn of 38 degrees 6497 breaks instead of 4762.

Swaps, breaks, and boxes without a track, seeds 200 to 239, read once after the fit, at 10 frames a second. In `turning` three to
five people stand in a loose row and the camera turns back and forth; in `seated` a box in twelve is missed, and where the camera
turns, it turns one way along a long row, so that people leave and enter:

`turning`:

| Degrees a second | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|
| Boxes | 18882 | 20946 | 19246 | 19280 | 19135 | 18594 |
| SORT | 8/398/694 | 186/1544/5746 | 371/1848/6232 | 357/1782/5727 | 247/1538/5489 | 211/1433/4718 |
| ByteTrack | 9/188/373 | 88/813/1570 | 329/964/4894 | 687/1106/5475 | 561/1076/5290 | 550/1054/4424 |
| OC-SORT | 6/351/647 | 293/1324/5397 | 573/1729/6004 | 503/1705/5553 | 345/1491/5370 | 288/1390/4610 |
| BoT-SORT, boxes only | 15/355/442 | 313/1501/3734 | 668/1965/5106 | 697/1944/4749 | 481/1715/4652 | 437/1529/3994 |
| C-BIoU | 7/179/228 | 111/677/812 | 505/1334/2348 | 1065/1770/3325 | 1033/1809/3243 | 952/1602/2829 |
| `margin` 0.5, no turn looked for | 6/157/0 | 45/856/0 | 822/4299/0 | 1976/4216/0 | 2074/3847/0 | 1714/3392/0 |
| both margins 0 | 4/150/0 | 31/564/0 | 374/3637/0 | 1116/4773/0 | 1238/4534/0 | 1257/3725/0 |
| `margin` 0.1, `turn_margin` 0.5 (packaged) | 7/155/0 | 14/614/0 | 69/3834/0 | 93/5729/0 | 153/5688/0 | 196/4883/0 |
| both margins 0.5 | 6/157/0 | 14/662/0 | 69/3926/0 | 94/5766/0 | 154/5718/0 | 188/4927/0 |

`seated`:

| Degrees a second | 0 | 4 | 40 |
|---|---|---|---|
| Boxes | 31445 | 72381 | 71442 |
| SORT | 0/0/171 | 0/0/899 | 65815/1918/2878 |
| ByteTrack | 0/0/172 | 0/0/905 | 65418/1956/2582 |
| OC-SORT | 0/0/171 | 0/0/899 | 67101/1406/2212 |
| BoT-SORT, boxes only | 0/0/12 | 0/0/546 | 67645/1424/1715 |
| C-BIoU | 0/0/12 | 0/0/546 | 58064/1816/2242 |
| `margin` 0.5, no turn looked for | 0/0/0 | 0/1/0 | 56066/8329/0 |
| both margins 0 | 0/0/0 | 1/105/0 | 16577/27852/0 |
| `margin` 0.1, `turn_margin` 0.5 (packaged) | 0/24/0 | 0/725/0 | 13045/34485/0 |
| both margins 0.5 | 0/24/0 | 0/723/0 | 12397/34077/0 |

At 6 frames a second the swaps in `turning` are 0, 28, 85, 162, 259, and 431 as packaged, against 0, 233, 1339, 1409, 1171, and
1085 where no turn is looked for and `margin` is 0.5; at 60 degrees that is 431 in 11,057 boxes. A separate check on clips of its own counted 657 in 10,507 in a fast
turn at 6. So a turn costs fewer swaps, and from 30 or 40 degrees on more breaks. Of the known ones none breaks a track in
`seated` up to 4 degrees. At 40 degrees there no tracker is of use: each person stands where a neighbor was, and boxes alone do
not show it ([#1206](https://github.com/sensein/senselab/issues/1206)).

A still camera loses little: see the third set, and 100 new clips had 21/1722 in `home` at 12 a second against 23/1670 where no
turn is looked for, and 14/658 in `crowd` at 10 against 13/630.

Every shift is tried in each frame, so the time grows fast with the people in one tile: for an hour at 10 frames a second on a
laptop about 20 s with 5 people, 1 min with 10, and 19 min with 30.

### turn_margin

0.5 of the size of a box, the value `margin` had when the turn was fitted. With 0.1 for both, a track went over 221 times
instead of 93 in `turning` at 40 degrees a second and 10 frames, and 500 times instead of 196 at 60. It costs breaks where many
people move together: 2,330 instead of 1,911 in DanceTrack at 10 a second, with 223 swaps instead of 277.

### turn_tracks

3, fitted with a `turn_cost` of 0.35. With two people, one shift explains one of the boxes always, so it says little. Following it for two had more swaps with a
camera that only shakes, 39 against 29 in 80 clips at 12 a second and 79 against 53 at 2, and no fewer with one that turns.

### motion_s

0.5 s; 0.3 s changed the counts little.

### motion_boxes

3; with 2, the first set had 8 swaps instead of 11 at 3 a second and 3 instead of 2 at 2, and more breaks.

### usual_rate_hz

6. Swaps in 1,000 boxes of the third set: 0.4 at 30 a second, 1.3 at 12, 2.2 at 6, 6.4 at 4, 9.5 at 2, and 9.5 at 1. The step
is between 6 and 4.

## packages/senselab/src/senselab/video/data/track_people.yaml

SAM 3 (`facebook/sam3`), read by transformers 5.27.1, finds and follows by what people look like, which `video.track`
and the known trackers cannot: they have the places of boxes alone. Measured on 2026-12-29 on 12 validation videos of
DanceTrack (105 people, 46,522 labeled boxes, 10 a second) and 14 of PersonPath22 (462 people, 19,814 labeled boxes, 5 a
second, the video read at about 10). A box is right when it shares at least half of the area that both cover together.
Swaps, breaks, IDF1 (the share of boxes that are right when each person has one track), labeled boxes found, boxes
without a label, and people who have the same number again after a second or longer away:

| | DanceTrack | PersonPath22 |
|---|---|---|
| SAM 3, with the packaged settings, by a script on the frames | 257/71/75.1, 94.2 %, 5,526, 48 of 102 | 269/188/65.6, 80.2 %, 6,587, 245 of 465 |
| SAM 3, the whole video at once, every part of a mask | 264/55/72.7, 89.4 %, 9,526, 49 of 102 | 280/134/64.2, 79.0 %, 7,970, 255 of 465 |
| boxes of RT-DETR, `video.track` | 300/1,669/24.7, 86.8 %, 1,480, 2 of 102 | 216/860/46.7, 63.8 %, 1,253, 6 of 465 |
| boxes of RT-DETR, SORT | 497/621/34.6 | 151/608/49.1 |
| boxes of RT-DETR, OC-SORT | 688/451/36.6 | 213/503/50.2 |
| boxes of RT-DETR, ByteTrack | 569/398/38.6 | 215/509/50.3 |
| boxes of RT-DETR, C-BIoU | 601/329/41.3 | 254/450/51.5 |
| labeled boxes, `video.track` | 106/1,189/41.5 | 289/1,467/59.2 |
| labeled boxes, SORT | 314/211/56.7 | 163/843/64.2 |
| labeled boxes, OC-SORT | 497/140/51.7 | 251/695/65.7 |
| labeled boxes, ByteTrack | 345/116/59.7 | 248/609/67.3 |
| labeled boxes, C-BIoU | 361/93/58.0 | 296/570/68.1 |

RT-DETR is `PekingU/rtdetr_r50vd_coco_o365` at a score of 0.5. The trackers are those of `trackers` 2.7.1, wait 1 s for a
person, and were not tuned. Labels are never given to SAM 3, so the last five rows favor the others. The counting was done
by scripts outside of the repository.

SAM 3.1 (`facebook/sam3.1`) has no code in transformers. By Meta's own code it was about twice as fast on six of the
DanceTrack videos (9 to 18 frames a second), but held 28 to 52 GB there and ran out of the 80 GB of an H100 on the
seventh. IDF1 on the six was 62.6.

transformers takes two operations on masks from a compiled kernel that it loads from the hub as it runs, by a version and
not a commit, and leaves both out with a log line when that fails. The worker has its own: on 40 made sets of masks and
overlaps they gave the same as the kernel. They take 12 ms a call where the kernel takes 0.2, on an H100.

The default license policy refuses `facebook/sam3` in the class `unknown`: the SAM License (last updated 2025-11-19;
the LICENSE at the pinned commit is that of facebookresearch/sam3, read on 2026-12-30) allows commercial use and sets
conditions on use (applicable laws, privacy and data protection among them; Trade Controls; no military, weapons,
nuclear, or espionage use; no reverse engineering), as the OpenRAIL licenses do, so the license table marks all of them
`use_conditions`. The Hub gates the model with manual approval.

The counts above were made while a join ranked pairs by the mean overlap; the run below compares that with the summed one.

A run of the public function on `src/tests/data_for_testing/video_48khz_stereo_16bits.mp4` (129 frames at 25 a second,
1920 x 1080, a filmed video call of seven adults), on an A100 on 2026-12-30: 7 tracks of 52 boxes each, as a hand count
of 12 frames has 7 people; 71 s with the load of the model and 4,003 MiB of the card at most. `video.face_boxes`
(MediaPipe) at 10 frames a second and `video.track` gave 7 tracks, six of 52 boxes and one of 34, from 1.7 s on.

`video.track_people` as packaged, on 2026-12-30 on an A100, on the 12 DanceTrack videos written as MP4 files (libx264,
crf 12, the labels of every second frame), a change of a labeled person's number counted as at a join when the first
frame of a new piece (11 s, 21 s, ...) lies between the two boxes compared:

| | at a join, before | within a piece, before | at a join | within a piece |
|---|---|---|---|---|
| times a person was compared | 416 | 43,292 | 414 | 43,172 |
| to another person's number | 13 | 214 | 9 | 189 |
| to a new number | 40 | 43 | 29 | 41 |

"Before" is with 1 s shared and the mean overlap over all frames of the earlier piece's person (see `shared_s`): 227
swaps, 83 new numbers, IDF1 72.3, 94.2 % of the labeled bodies found, 102 of 105 people found at all, and 51 of the 257
changes within a piece in the 0.5 s after a join. As packaged: 198 swaps, 70 new numbers, IDF1 73.9, 93.9 %, 102 people.
Ranking the pairs of a join by the mean overlap (commit
1654738c3b) or by the summed one gave the same totals. The research script above, on the frames themselves, counted 257,
71, and 75.1; the difference was not looked into.

On the PersonPath22 video with the most labeled people (`uid_vid_00098`, 510 analyzed frames), the card's memory in use
was at most 18,023 MiB in pieces of 10 s (122 numbers) and 13,395 MiB in pieces of 5 s (142 numbers).

### max_fps

10. Trackers do worse at fewer (see `track.yaml`), and the time grows with each frame.

### tile_width

1792. The model reads a square of 1008 pixels, and a 16:9 frame of that width is 1008 high, so it loses nothing.

### piece_s

10 s. The model never drops a person who has left, so in one go the time and memory of a frame grow: in a video with many
who pass, the first minute took 75 s, the first five 732 s, and all ten 2,206 s, and the memory rose from 4 to 16 GB. In pieces of
10 s the same 10 minutes took 1,164 s, never more than 6 GB. Pieces also gave better boxes on DanceTrack, as an error of the
model ends with the piece. In pieces of 60 s it took 1,106 s and 7 GB. Lengths between were not tried.

### shared_s

2 s. What SAM 3 finds in each piece was recorded once for 1 s and once for 2 s, and rules for joining were replayed on
the recordings (2026-12-30; 12 DanceTrack and 14 PersonPath22 videos; pieces of 10 s; the labels of PersonPath22 come 5
times a second). Of the labeled people compared over a join, those who got a new number and those who got another
person's:

| Shared | A pair's mean overlap is over | DanceTrack | PersonPath22 |
|---|---|---|---|
| 1 s | the frames of the earlier piece's person, missed ones as 0 | 33 and 20 of 416 | 76 and 46 of 290 |
| 1 s | the frames that both are in | 28 and 22 of 416 | 74 and 46 of 290 |
| 2 s | the frames of the earlier piece's person, missed ones as 0 | 32 and 10 of 413 | 60 and 42 of 275 |
| 2 s | the frames that both are in | 21 and 10 of 413 | 56 and 43 of 275 |

IDF1 on DanceTrack was 75.1, 75.7, 76.4, and 78.7. The model often finds a person of the earlier piece some frames into
the next one, so the mean is over the frames that both are in, of which there must be two. Only the last frame or the
last three gave more new numbers. 2 s in place of 1 has the model read 12 s for each 10. By the public function with the
first rule, 2 s of 10 gave 40 new numbers of 414, 3 s of 10 gave 31 new numbers of 411, and 2 s of 20 gave 17 of 171 on DanceTrack; both hold more frames and
people at a time.

Where the rate or a gap
in the video leaves fewer than two frames in it, the last two frames of the piece are shared: with none, everyone would
be new.

### join_overlap

0.5, the overlap from which a box counts as right in the tables above. In the replay above with 2 s shared, 0.3 gave 18
new numbers and 13 swaps on DanceTrack, and 53 and 43 on PersonPath22: too little to choose by.

### least_part

0.05. The box is the extent of the mask, and a mask can have specks far from the person, which made boxes too large: in
one video of six dancers only 55 % of the boxes were right, and the joins failed too. `bfloat16` was not the cause: with
`float32` it was 55 % as well. The largest part alone is no better, as someone behind another person has two. Boxes found,
swaps, breaks, and IDF1 by the share:

| Share | DanceTrack | PersonPath22 |
|---|---|---|
| 0 | 93.1 %, 255/86/70.8 | 79.9 %, 267/188/65.4 |
| 0.02 | 93.9 %, 253/77/73.0 | 80.1 %, 267/188/65.5 |
| 0.05 | 94.2 %, 257/71/75.1 | 80.2 %, 269/188/65.6 |
| 0.1 | 93.8 %, 255/70/75.0 | 80.2 %, 269/189/65.6 |
| 0.2 | 92.3 %, 248/71/73.9 | 79.8 %, 266/188/65.3 |
| 0.3 | 91.0 %, 249/70/73.7 | 79.4 %, 273/187/64.9 |
| 0.5 | 89.4 %, 239/68/72.4 | 78.6 %, 278/190/64.2 |
| 1 | 87.1 %, 188/66/71.1 | 76.5 %, 279/184/62.5 |

It was chosen on the videos that the results above are from. It hardly matters on PersonPath22, and any from 0.02 to 0.2 is
better than none on DanceTrack.

## packages/senselab/src/senselab/video/data/face_boxes_mediapipe.yaml

The default from 2026-12-29 until `metrika` took its place; an option since. It needs no permission.

Compared with YuNet on 2026-12-29 by `benchmarks/compare_face_detectors.py`, on the CPU, on pictures of Open Images V7
(validation and test; the annotations are CC BY 4.0, the pictures listed as CC BY 2.0): 1,490 with faces of children,
1,486 with faces of adults alone, and 1,493 that people checked to have no face, drawn at random (4,469 of 4,500 could
be read). They have 4,812 labeled faces, 1,347 of them of children; pictures with a box for a group, and faces that are
drawings, are left out. A face is found when a box shares at least 0.3 of the area that both cover together. A wrong
box touches no labeled face; some are faces that nobody labeled. Pictures wider than 960 pixels are scaled down to
that. Milliseconds are medians on 8 shared cores.

Found, in %, by the height of the face in pixels:

| Detector | <32 | 32-64 | 64-128 | 128-256 | >256 | wrong boxes | ms |
|---|---|---|---|---|---|---|---|
| full-range, whole, 0.5 | 0 | 17 | 63 | 81 | 80 | 141 | 10 |
| full-range, 2 x 2 parts, 0.5 | 6 | 48 | 76 | 84 | 81 | 447 | 38 |
| full-range, 3 x 3 parts, 0.5 | 11 | 58 | 80 | 84 | 80 | 703 | 68 |
| YuNet, 0.8 | 29 | 65 | 77 | 82 | 85 | 352 | 34 |
| YuNet, 0.6 | 51 | 76 | 86 | 88 | 90 | 1,072 | 35 |

Children's faces: full-range in 2 x 2 parts 14, 57, 79, 90, and 88; YuNet at 0.6 57, 79, 87, 91, and 92. Faces from 64
pixels high that the border cuts (282): full-range in parts 36, YuNet 63 at 0.6 and 52 at 0.8. The pictures have no
labels of pose. The short-range model, which is inside the Face Landmarker, was tried apart from the script on pictures
of full size: 0, 0, 11, 72, and 88, with 541 wrong boxes. On the repository's own pictures with 1, 3, and 7 faces the
short-range model found none, the full-range one in parts 1, 3, and 5, and YuNet 1, 3, and 5.

Followed by `video.track` (as packaged, `margin` 0.1) at every frame of the 25 validation videos of DanceTrack (20 a second, CC BY
4.0 labels of bodies, no labels of faces), a face counts for the one body it lies in:

| Detector | boxes on people | swaps | breaks | IDF1 |
|---|---|---|---|---|
| full-range, 2 x 2 parts, 0.5 | 40,488 | 461 | 8,471 | 12.5 |
| YuNet, 0.8 | 50,127 | 193 | 3,874 | 23.8 |
| YuNet, 0.6 | 91,633 | 428 | 8,059 | 20.6 |

The faces are small and often turned away. With `margin` 0.5 the order was the same: IDF1 12.0, 23.5, and 19.6. No set with labeled faces of children in videos was tried.

### max_fps

2, as `face_embeddings.yaml`.

### tile_width

960, as `face_embeddings.yaml`. The model reads each part at 192 x 192 pixels, so a part of 576 pixels loses nothing by it.

### score_threshold

0.5, MediaPipe's own default. On pictures of full size, in 2 x 2 parts 0.4 finds 84 % of the faces from 64 pixels high with 1,050 wrong boxes, 0.5
80 % with 434, and 0.6 75 % with 182.

### parts

2. See the table: whole, faces below 64 pixels are mostly missed; 3 takes nearly twice the time of 2 for the smallest
faces, and has more wrong boxes.

### part_share

0.6, so that two parts overlap by a fifth of the tile: a face up to that size is whole in one of them, and a larger one is
found in the whole tile.

### face_overlap

0.3, MediaPipe's own default for boxes of one picture, used for those of its parts.

### face_share

0.6. A part can show a piece of a face, whose box lies in that of the whole face and overlaps it by little. It was not
varied.

## packages/senselab/src/senselab/video/data/face_boxes_metrika.yaml

The owner chose this model as the default on 2026-12-29: of the detectors compared (discussion #1278), it is the one that
needs no permission and no sign-up, runs on an ordinary computer, and finds more faces than MediaPipe.

### max_fps

2, as `face_embeddings.yaml`.

### tile_width

960, as `face_embeddings.yaml`.

### score_threshold

0.5, the publisher's and the threshold the comparison of #1278 used.

### parts

1: the tile whole. The model finds small faces without parts; see the discussion #1278.

### part_share

0.6, as `face_boxes_mediapipe.yaml`; used when `parts` is more than 1.

### face_overlap

0.3, as `face_boxes_mediapipe.yaml`.

### face_share

0.6, as `face_boxes_mediapipe.yaml`.

## packages/senselab/src/senselab/video/data/face_boxes_retinaface.yaml

The option for small and turned faces (discussion #1278), refused until allowed.

### max_fps

2, as `face_embeddings.yaml`.

### tile_width

960, as `face_embeddings.yaml`.

### score_threshold

0.8, the threshold the comparison of #1278 used: 2.2 wrong boxes per 100 pictures of COCO val2017.

### parts

1: the tile whole. The model finds small faces without parts; see the discussion #1278.

### part_share

0.6, as `face_boxes_mediapipe.yaml`; used when `parts` is more than 1.

### face_overlap

0.3, as `face_boxes_mediapipe.yaml`.

### face_share

0.6, as `face_boxes_mediapipe.yaml`.

## packages/senselab/src/senselab/video/data/face_embeddings.yaml

Inherited from 1.x's face identity pass and unfitted.

### max_fps

2, 1.x's rate for face identity: who is in view changes slowly.

### tile_width

960. 1.x read the whole frame at 960 pixels, not each tile; here the widest tile has that width, so that one tile over the
whole frame is read as in 1.x. Measured on a CPU node on NASA's portrait `astronaut.png`:
one person, from the front, whose face is about 115 pixels high and was enlarged or reduced to the height drawn. Each
cell has the detector's score, the height of the box as a share of the drawn one, and the cosine with the same face at
160 (square) or 200 (upright) pixels and `tile_width` 960; one search, without `close_height`.

A picture of 960 x 960, by `tile_width`:

| Drawn | 960 | 640 | 540 | 480 | 320 | 240 |
|---|---|---|---|---|---|---|
| 10 | none | none | none | none | none | none |
| 20 | none | none | none | none | none | none |
| 30 | 0.89, 0.87, 0.62 | none | none | none | none | none |
| 40 | 0.91, 0.97, 0.78 | 0.85, 0.83, 0.47 | 0.61, 0.83, 0.31 | none | none | none |
| 80 | 0.93, 1.00, 0.94 | 0.93, 0.94, 0.88 | 0.92, 1.00, 0.81 | 0.91, 0.93, 0.75 | 0.86, 0.83, 0.47 | none |
| 160 | 0.94, 0.97, 1.00 | 0.94, 0.94, 0.95 | 0.94, 0.96, 0.95 | 0.94, 0.98, 0.93 | 0.94, 0.95, 0.90 | 0.91, 0.94, 0.83 |
| 240 | 0.95, 0.96, 0.95 | 0.94, 0.97, 0.99 | 0.94, 1.00, 0.94 | 0.94, 0.96, 0.95 | 0.94, 1.00, 0.93 | 0.93, 0.93, 0.88 |
| 320 | 0.96, 1.00, 0.94 | 0.95, 1.00, 0.93 | 0.94, 1.00, 0.96 | 0.94, 1.02, 0.96 | 0.94, 0.96, 0.96 | 0.94, 0.99, 0.93 |
| 400 | 0.94, 0.99, 0.95 | 0.95, 0.98, 0.95 | 0.95, 0.99, 0.93 | 0.94, 0.97, 0.94 | 0.94, 0.97, 0.94 | 0.93, 0.93, 0.96 |
| 480 | 0.92, 0.96, 0.97 | 0.96, 1.00, 0.94 | 0.95, 1.02, 0.93 | 0.95, 1.03, 0.94 | 0.94, 0.96, 0.98 | 0.93, 0.92, 0.98 |
| 640 | 0.79, 1.00, 0.91 | 0.93, 1.02, 0.95 | 0.95, 1.02, 0.94 | 0.95, 1.00, 0.95 | 0.95, 1.00, 0.94 | 0.94, 0.97, 0.98 |
| 800 | 0.68, 0.71, 0.96 | 0.90, 0.99, 0.94 | 0.93, 0.99, 0.94 | 0.94, 1.01, 0.95 | 0.96, 0.97, 0.96 | 0.95, 0.98, 0.96 |

An upright picture of 1080 x 1920, with heights in its own pixels; at 540 its longer side is 960:

| Drawn | 960 | 640 | 540 | 480 | 320 | 240 |
|---|---|---|---|---|---|---|
| 30 | 0.81, 0.82, 0.49 | none | none | 0.63, 0.98, 0.32 | none | none |
| 45 | 0.92, 0.90, 0.74 | 0.86, 0.83, 0.47 | 0.71, 0.77, 0.29 | 0.68, 0.90, 0.41 | none | none |
| 60 | 0.94, 0.91, 0.88 | 0.90, 0.97, 0.69 | 0.90, 0.89, 0.57 | 0.83, 0.84, 0.19 | none | none |
| 80 | 0.94, 0.95, 0.94 | 0.91, 0.94, 0.85 | 0.91, 0.95, 0.77 | 0.90, 0.96, 0.78 | 0.80, 0.88, 0.29 | none |
| 120 | 0.94, 0.98, 0.93 | 0.94, 0.95, 0.95 | 0.93, 0.93, 0.91 | 0.94, 0.90, 0.89 | 0.91, 0.98, 0.76 | 0.84, 0.96, 0.64 |
| 200 | 0.94, 1.03, 1.00 | 0.93, 0.93, 0.94 | 0.94, 0.96, 0.97 | 0.94, 0.97, 0.95 | 0.93, 0.93, 0.93 | 0.93, 0.93, 0.86 |
| 400 | 0.95, 0.98, 0.97 | 0.95, 0.98, 0.97 | 0.94, 1.00, 0.97 | 0.94, 0.99, 0.97 | 0.93, 1.00, 0.96 | 0.93, 0.96, 0.94 |
| 600 | 0.90, 1.02, 0.94 | 0.95, 1.01, 0.96 | 0.96, 0.98, 0.96 | 0.95, 1.00, 0.95 | 0.94, 1.01, 0.97 | 0.94, 0.95, 0.97 |
| 800 | 0.74, 0.86, 0.98 | 0.92, 0.98, 0.96 | 0.94, 1.00, 0.96 | 0.95, 1.00, 0.98 | 0.95, 0.95, 0.97 | 0.93, 1.04, 0.96 |
| 1000 | 0.66, 0.66, 0.94 | 0.86, 0.99, 0.94 | 0.91, 0.95, 0.96 | 0.93, 1.02, 0.95 | 0.96, 0.99, 0.95 | 0.95, 0.96, 0.97 |
| 1200 | none | 0.73, 0.91, 0.94 | 0.84, 1.00, 0.91 | 0.90, 1.00, 0.94 | 0.95, 1.01, 0.95 | 0.96, 0.99, 0.94 |
| 1500 | none | 0.66, 0.65, 0.89 | 0.71, 0.81, 0.93 | 0.79, 0.97, 0.90 | 0.93, 1.04, 0.91 | 0.95, 1.00, 0.93 |

At 960 small faces are found best, and close ones are missed or have a box that is too low. No one width has both, so
close faces are searched for in a copy (`close_height`).

### score_threshold

0.6, 1.x's value, with no reason given. The demo beside the detector's weights has 0.9.

A measure that carries its score can be cut later, and a face never found cannot be brought back, so the low value stays.
What it costs is counted under `face_boxes_mediapipe.yaml`, `score_threshold`.

### face_overlap

0.3, 1.x's value and that of the demo.

It also says whether a box of the tile and one of its smaller copy are one face, close or not: the same question, so the
same number.

### close_height

480 pixels of the tile as it is read. In the tables above the score at `tile_width` 960 falls from about 500 pixels on, and
the box is right up to 640 in the square picture and 540 in the upright one. It rests on one portrait. A tile that is not
higher cannot hold such a face, and is read once.

When the face comes closer (heights of 400 to 560 in steps of 8 in the square picture), the step from the
tile to the copy is the largest: from one height to the next the cosine is 0.923 across it and at least 0.955 elsewhere,
and the height of the box moves by 3.7 % of the drawn one against at most 3.1 %.

### unseen_height

400. The copy finds faces lower than `close_height` that the tile no longer shows: boxes of 448 and 468 pixels for faces
drawn 536 and 552 high. At 400 the tile still finds a face with a score of 0.94 (tables above), so a lower one that only the
copy shows is an error: with no lower limit, 3 of 294 pictures of two faces got a third one 74 pixels high, in the hair.

### close_reduction

3: a face at `close_height` is then 160 pixels high, where the score was 0.94, and one that fills an upright tile of
960 x 1707 is below 570; faces seen 527 and 542 pixels high had a score of 0.90 and a right box.

### close_share

0.5, more than half of the box, as "lies mostly inside" says; not fitted. The detector can give a close face a second box
that is too low, and `face_overlap` alone does not see that the two are one face. In the upright picture:

| Drawn | Box in the tile | Box from the copy | Intersection over union |
|---|---|---|---|
| 800 | 615 | 675 | 0.81 |
| 1000 | 638 | 880 | 0.59 |
| 1200 | none | 1078 | |
| 1500 | 650 | 1385 | 0.30 |

At 1500 that is `face_overlap` itself: a little less, and the wrong box would be a second face, whose vector has a cosine
of 0.40 with the right one. All such boxes were higher than `close_height`, so only those are judged by this share, and a
small face in front of a close one stays.

A box of the tile that matches a face of the copy that is not close, by `face_overlap`, stays before either rule is asked:
a face in front, 490 high in the tile and 470 in the copy, would else be lost behind a closer one. A wrong box can match a
face in front too, when that is higher than about 0.55 of it; the detector then leaves only one of the two in the tile, by
the same `face_overlap`, so the number of faces is right and the box can be the wrong one.

A face of the copy that is not close, but higher than `unseen_height`, is added when no face that stays is the same. Before, it was left out, on the
ground that the tile shows it too, and a lone face of 500 or 510 pixels could be lost: the tile no longer showed it, and
its box in the copy was not over `close_height`. In the review's 279 drawings of one face the lost ones went from 12 to 0.
In 384 other pictures (one photograph and two drawn faces, 440 to 560 pixels high in 960 x 1280, plain, dark, pale,
blurred, narrow, and turned by 15, 25, and 35 degrees) they went from 2 to 0. No face was there twice in either. Here the
smaller of the two boxes is asked for its share, as either search can cut a box short.

## packages/senselab/src/senselab/video/data/facial_affect.yaml

Inherited from 1.x and unfitted.

### max_fps

2, 1.x's `fps`, set by throughput: expression changes over seconds, and 1.x read two tiles at about 7.5 times real time at
this rate on one laptop.

### tile_width

480, a 1.x prior: it keeps a typical face above the model's 256-pixel crop.

### batch_size

16, set in 1.x to bound memory on one shared laptop, where 32 was no faster. On an H100 a worker used the same memory at
64 as at 16 for upright tiles, where `batch_pixels` sets the batch (job 34720617); other sizes were not measured there. Only crops of one size share a
batch: py-feat fills what a face's crop has past the edge of its image with the mirror image, and beside a larger tile that
part was black instead, up to 16 % of the crop at a tile's edge, so 1.x's scores of a small tile depend on its neighbors.

### batch_pixels

2,073,600: 16 crops of 480 x 270, the shape the memory was measured with. A crop's height is not bounded by `tile_width`: an
upright phone video read whole is 480 x 853, 3.2 times the pixels, so 16 of them would need more than the backend declares.
They go 5 at a time instead. The bound also holds the memory at a larger `batch_size`, or at a `tile_width` of up to 1920
for 16:9. The face detector sees every pixel, so it sets the peak; the second model sees 256 x 256 pixels per face, and
more than one face in each crop was not measured.

### face_detection_threshold

0.5, a 1.x prior with no reason given; it is also py-feat's default. py-feat applies its own threshold of 0.5 first, so in 1.x a
lower value changes nothing; here both are set. At 0.5 a photograph at five places in a 480 x 270 tile was found at every
place with a face 17 pixels wide (3.5 %) and at none with 13 (2.8 %).

### face_overlap

0.4, py-feat's own default, which 1.x runs with. Two faces that overlap more are taken for one.

### face_margin

1.2, py-feat's constant, which 1.x runs with: the model was trained on crops with this margin, so another one is off its
training. It is set in the library's module at each call, because the library has no parameter for it.

### Jumps of single action units

The model (`knn_k` 4) averages each action unit with the four whose features are most like its own. Where the fourth and the
fifth are almost equally alike, a tiny change of the features takes the other one, and that unit jumps. On the
photograph's call (90 faces of 20 units, 1800 choices) an H100 against a CPU, or against itself with deterministic settings
and no TF32, moved the features by about 7e-4 and changed one or two choices: AU14 by 0.030 and AU28 by 0.018 in one
clip's crops, AU14 by 0.033 in another's. The gaps between the fourth and the fifth were near 1e-5 or less. 1.x does the
same. Were the other neighbor taken everywhere, the largest move would be 0.068 (AU05). The emotions, valence, arousal,
gaze and head angles do not read the action units. Two runs of one env on one H100 were equal.

### How well the model's gaze does

py-feat's table has a `gaze_pitch` and a `gaze_yaw`. They are given as the model has them, and the page states how far off they
are, so that people can decide (owner, 2026-12-29). They were compared with the direction from the face to the point looked at in MPIIFaceGaze (15 adults at their laptops,
1,792 pictures drawn from it), as angles to the line from the face to the camera:

| | Error, median | 90th percentile |
| --- | --- | --- |
| The model's gaze | 22.9 | 42.3 |
| Everyone looks straight at the camera | 14.8 | 23.1 |
| `video.gaze` at that date | 13.2 | 23.1 |

Its rank correlation with the truth was -0.46 in yaw and -0.47 in pitch. In yaw it was negative for 12 of the 15 people, in
pitch for 14. In a regression on the turn of the eyes in the head, the slope was -0.55 in yaw and -0.79 in pitch. On faces
drawn by a computer, whose gaze is exact, the sign was right (slope 0.96 in yaw), so no change of sign repairs it.

## packages/senselab/src/senselab/data/env_locks/inputs.yaml (facial tasks)

- `opencv-face`: `opencv` with `huggingface-hub`, which fetches the weights. It is an env of its own so that the lock of
  `opencv`, which enters the keys of `video.tiles`, does not change.
- `opencv`: `opencv-python-headless` below 5, because OpenCV 5 moves the Haar cascades out of the main package; from 4.10,
  a floor that is not tested.
- `pyfeat`: `py-feat` 2.1.5, 1.x's pin. `mediapipe-face`: `mediapipe` 0.10.33, not 1.x's 1.1.1 (next item). The other bounds are those of the
  `av` and `video-transformers` envs, with `huggingface-hub` from 1.0; none is tested below the lock.
- `mediapipe` is held at 0.10.33 because later releases report their use to Google. **Do not raise it without repeating
  this check.** Read and measured on 2026-12-26:
  - The Linux x86_64 and macOS arm64 wheels on PyPI from 0.10.35 to 1.5.0 hold a client that posts to
    `play.googleapis.com/log`. Those from 0.10.30 to 0.10.33 hold none of it, only upstream's `TasksDummyLogger`, whose
    methods are empty. The Linux library of 0.10.33 names no socket function.
  - On macOS, 1.1.1 with the network denied tried to connect when a landmarker closed. In one captured request the body
    was 231 bytes: the version of Python, times, frame counts and codes, with nothing of the video. 0.10.33 tried no
    connection in the same test, open for 45 s and then closed.
  - On macOS, over 300 frames of a photograph (270 with a face), both releases gave identical landmarks, blendshapes and
    faces, and head matrices within 9e-5.
  - No opt-out was found in the package.
  - 0.10.33 has no wheel for Linux on aarch64. The requirement leaves it out there, and the worker refuses to load, as it
    does with any other release.
- `pyfeat` leaves out `torchcodec`. `py-feat` 2.1.5 imports `VideoDecoder` from it at the top of `feat/data.py` and
  `feat/utils/io.py`, which `feat.detector_v2` loads, and uses it only to open a video file. The worker reads videos with
  `av`, so it puts an empty module in its place (`senselab.stand_ins`, as `maai` does). The module has a `__spec__`: without one,
  `importlib.util.find_spec("torchcodec")` raises `ValueError`.
  - No wheel read on 2026-12-26 and 2026-12-27 fits every computer. PyPI's x86_64 wheels from 0.14.0 link CUDA 13, and the lock's
    `torch` 2.11.0 comes from the `cu128` index. Those of 0.11.1 to 0.13.0 link no CUDA, but 0.11.1 loads FFmpeg's libraries
    when it is imported and raises without them.
  - The CPU build of 0.17.0, used before, links no CUDA and imports without FFmpeg. Its `libtorchcodec_image.so` needs
    `std::stringbuf::str() &&`, which libstdc++ has since GCC 11. Rocky Linux 8.10 has the one of GCC 8, so `import feat` failed on its
    CPU nodes. On a GPU it loaded, since `libtorch.so` of the `cu128` build exports the symbol; that of the CPU build does not.
  - The other envs with a `torchcodec`, tried on Rocky Linux 8.10: `pyannote`'s (0.17.0 from PyPI) does not load there either, for CPU or
    `cu128`. `pyannote.audio` catches that, warns, and only cannot open files; the worker gives it the samples. Those of `vllm-server` and
    `vllm-video` load beside the CUDA build of `torch` that they run on.
  - The values were compared on ORCD (jobs 34804472 and 34804473) over 70 rows of the drawn call and a repository video. With and without
    `torchcodec` they were equal, on a CPU and on an H100. Between the CPU and the H100, with the same faces found, the largest
    differences were 0.657 degrees in gaze (`gaze_yaw`; median 0.01), 0.024 degrees in head pose, 0.021 in an action unit (`AU10`; the next was
    0.0022), 0.0019 in `valence`, 0.0010 in an emotion, 0.0017 in the face's score and 3e-5 of the tile in a box.

## packages/senselab/tests/video/facial_rotated_env_test.py

The bound is 0: a rotated file and its upright twin give equal outputs. The files hold lossless RGB (H.264 High 4:4:4 at `qp` 0), so no
chroma is shared between pixels, and `MAKE` checks that the stated turn gives back the pixels drawn. A frame is 960 pixels wide and a
tile 474, within every `analysis_width` and `tile_width`, so no model's input is scaled: scaling a stored frame and then turning it need not round
as scaling the upright one does. An ordinary phone video has both, shared chroma and scaling, and no such twin to compare with.

- `LATE`: 1.55 to 2.85 s, off the keyframes at 0, 1 and 2 s, so a read of it lands on a keyframe that does not state the rotation.
- Boxes within 12 pixels of the drawn ones: `inside_border` insets each edge by 1.2 % of the shorter side, 4 pixels here, so a width is 8
  less, and 4 more are left for where the edges are found.

## packages/senselab/tests/contacts_fixture.py

A command runs in a user, network and mount namespace of its own (`unshare`), which needs no root, under `strace -f`, which sees
the system calls of every thread and process it starts, from any language. Nothing can leave: the only device is the
loopback. Every IPv4 address is routed to it with the source 127.0.0.1, so that vLLM, which reads its own address from a
datagram socket connected to 8.8.8.8, finds one that works. Name lookups go to 127.0.0.1, where nothing answers, so that the
name can be read from the query; a lookup answered by a daemon (`nscd`) would not show, and the control test would then fail.

- `-s 512`: longer than a DNS query of the longest name (255 bytes).
- A backend runs three times: once on the network, which builds its environment and fetches its model, then isolated, offline and
  online. The online run may name the Hub alone: hub clients before 1.33 check a cached commit again, and `transformers` looks for
  a safetensors file beside a `.bin` one. The two cannot be told from the request for the list of agents, which has a test of its own
  (`launch_test.py`). What a library sends only after an answer does not show in the online run. A backend that cannot go on without
  the Hub may stop there, once it has tried: a vLLM server does, before it would report. The offline run, in which the server
  answers a request, is the one that covers it: `VLLM_NO_USAGE_STATS` is read whether or not the Hub is offline.
- Only an output is an answer. A worker files a ValueError of any library as a fault of the item, also one from an engine that never
  started, so a refusal may not count. With speech, the contract's transcript lasts as long as its audio; over 0.1 s, `mms` has
  fewer frames than the text has characters.
- A socket connected to port 53 must be seen to send a query, or the run has a contact of its own kind (`UNREAD_LOOKUP`); a
  second such connect on the descriptor settles the first. A process and its descriptor name the socket, so a resolver that connects on
  one thread and sends on another gives a false alarm. `write` is not traced: it would record every file and log a process writes.
- A backend with a server gets `OPT_OUTS` in the test's own process, which holds its client as a pool worker does. `launch` gives them to all others.
- The computer's own name is in the hosts file of the namespace: a vLLM server looks it up, and it is no contact.
- Run on ORCD at `8976c6d5` (jobs 34784865 to 34784869): 111 offline runs answered and were held, with no contact; online, 95 with none
  and 16 with `huggingface.co` alone, of which the four vLLM servers stopped. The kept traces were read again with the parser that
  settles a second connect, with the same result. `pyfeat` on the CPU did not load: the `torchcodec` wheel of its environment needs a
  newer libstdc++ than Rocky Linux 8 has. Without `torchcodec` it was run alone on a CPU (job 34806318): no contact, offline or online.
- MediaPipe 1.1.1, whose compiled client reports when a landmarker closes, was run this way once on ORCD (job 34766309): it looked up
  `play.googleapis.com`. 0.10.33 reached for nothing. It is not a kept test, since it needs an environment of its own.
- `HOLD_S`, 130 s: two periods of OpenTelemetry's 60 s, and some more. Offline only, since no known timer depends on the Hub being
  offline. vLLM's repeated report has a period of 600 s, and is not outlived; it is started by the same function as its
  first, sent when the engine starts, which would show.
- `OWN_ADDRESS`: `vllm/utils/network_utils.py`, `get_ip`. Connecting a datagram socket sends nothing.
- It replaced a kernel filter for the landmark worker alone (x86_64), which could not be used where a backend needs a
  loopback socket.

## packages/senselab/tests/video/facial_analysis_env_test.py

### The call

`FPS` 10, `FRAMES` 45 and `OFF` 30 are choices for a short run: 90 tiles, with a third of the call after the second camera
goes off. `TILES` and `SIZE` draw two 632 x 356 tiles, near 16:9, on a 1280 x 720 canvas with an 8-pixel gutter, which is
wide enough for the gutter rule, so the split and its face detector do not run here. The photograph is enlarged three
times, so its face is about 200 pixels wide. The mean of 120 of the camera that is off is above `dark_level`.

The photograph was replaced on 2026-12-28 by one of the same width, whose face is about as large and turned to the same side.
What this file says of "one photograph" or "the photograph" from before then was measured on the earlier one.

### Bounds

- `CLOSE`, an absolute difference from 1.x by table and unit, both sides on one device. The models are given the same bytes and
  give the same values, so what the affect model gives without a unit, and the head position, must be equal (0). The rest is
  the rounding of 1.x, which computes in float32 what 2.x computes in float64:
  - Affect, 2e-5 degrees: 1.x turns radians to degrees in float32, whose step near 180 is 1.5e-5. Seen: 2.4e-6.
  - `eye_vertical` of 1.x is multiplied by the tile's height over its width, which makes it the ratio of pixels that 2.x
    gives, and the gaze is made from that by 2.x's formula. `mouth_aspect` mixes both sides under a root, so 1.x's value
    cannot be converted, and it is not compared; the mesh it is made from is, by the face's box and the eyes.
  - Geometry without unit, 5e-6: the eye offset divides coordinates below 1, each rounded by at most 6e-8, by the width of
    an eye, taken as at least 0.04 of the tile. Seen: 9.0e-7 (`eye_vertical`).
  - Geometry, 3e-4 degrees: that times `eye_gain_deg`, 60, for `gaze_pitch`. Seen: 5.4e-5. With 1.x's own float32 formulas
    applied to the faces 2.x found, the angles, eye offsets and mouth were equal to 1.x's.
  - Times, 1e-9 s: 2.x keeps whole nanoseconds.

  The values seen are from an M1 CPU, all columns, one env for both sides. On an H100 (job 34680862) crops, action units and
  gaze were equal, and so were two runs of each side.
- The first bounds were 5e-3 degrees and 5e-4 on a CPU, about twice the largest difference then seen, and they hid a fault: see
  `FILL_STRIDE` under `tile_rows.py`. An H100 run showed it, because there two action units moved by 0.030 and 0.018. So a
  bound here is a reason and not a multiple of what was seen.
- No allowance is made for the jumps of single action units described under `facial_affect.yaml`: on one device both sides
  make the same choice.
- `n_faces` of the landmarks is the one stated difference from 1.x under the defaults, which counts at most the one face it
  follows. It is compared up to 1.
- `PAIR`: two heads in a 640 x 360 tile with faces about 170 and 110 pixels high, both above the smallest the landmark model
  finds. The smaller is alone for 5 frames, then both, then the larger alone: a tracker that starts on the smaller shows.
  The overlap 1.0 and the bar 0.1 in the test of the settings are chosen to give many boxes.
- 0.9 of the frames that show a face give one, and one frame of delay when a camera goes off: chosen, not measured. The
  delay allows for a tracker that holds a face for a frame.
- A tile found is at least 0.95 of the drawn side. The border inset takes 0.012 of the short side at each end, so about
  0.976 is left of the height; the rest is for codec blur.
- The emotions sum to 1 within 1e-3: they are a softmax in float32, so the bound is loose; chosen.
- The call with a shared screen allows 10 pixels a side at half size, chosen: it holds the border inset, codec blur and the
  rounding of the analysis scale.

### The memory of affect by length and shape

`MEMORY_RUNS`. The first four are two tiles of the call for 3, 15, 30 and 60 minutes: a constant shows as four equal peaks, and growth that levels off, as the file reader's
chunks do, differs from growth by row. Each length runs in a process of its own, because a peak never falls. The packets of
one 4.5 s call are repeated, so the content is the same at each length; both cameras stay on, as rows and crops need faces.
The video has 10 frames a second and affect reads its packaged 2, so an hour of the call is 7200 frames and 14400 tiles, each with a
face. Rows grow with the frames analyzed and the tiles, and the reader's chunks with the size of the file, so both are
written down. The other four run for 3 minutes, as length did not change the GPU's figure: an upright phone video of 720 x
1280 as one whole frame, which `tile_width` makes 480 x 854, 3.2 times the pixels of a tile of the call; the same with
`batch_size` 64, which `batch_pixels` still holds to 5 tiles in a pass; a whole frame at `tile_width` 1280, where a pass is
2 tiles; and tiles of two sizes, which do not share a pass. They show whether the GPU's figure follows `batch_pixels` alone.
Not yet measured on a GPU. `MEMORY_EVERY` 10 gives a figure for each 160 tiles, 90 in an hour. No figure has a bound. The 7200 s a process
may take is a hang cap: 1.x's worker, start included, took 11.2 s for 45 frames on an H100 (job 34672586), which puts an hour
below 30 minutes.

On an H100 (job 34697643, commit 5d541b13c, 2 frames a second, peaks in MB of 10^6 bytes):

| Minutes | Seconds | File | Main memory | GPU allocated | GPU reserved | Whole GPU in use |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 5 | 9 | 2363 | 659 | 1086 | 1822 |
| 15 | 16 | 44 | 2426 | 659 | 1086 | 1822 |
| 30 | 31 | 89 | 2476 | 659 | 1086 | 1822 |
| 60 | 59 | 177 | 2563 | 659 | 1086 | 1822 |

GPU memory does not grow. Main memory grows by 200 MB from 3 to 60 minutes, and the samples taken during the run show where:
file-backed memory stays at 0.80 to 0.81 GB, so the growth is anonymous. In the hour it is flat within 8 MB but for two steps, both where
the reader passes a multiple of 64 MiB (crops 5456 and 10913): up by 67 MB, the next chunk, then a peak 45 MB higher as the
last, 43 MB piece is read, after which the sample is 24 MB lower, a chunk let go. At the peak the reader so holds the whole
file, 168 MB more than at 3 minutes. The rows add 5 MB. Without the file and the rows the peak is 27, 31 and 27 MB higher at
15, 30 and 60 minutes than at 3: it does not grow, and its cause was not traced. So nothing accumulates but the rows.
The reader holds three chunks at most, 201 MB, so a longer file should add little; none was measured.

On an M1 CPU (peak of the main memory, in MB) tiles of one size took 1919 for 3 minutes, and tiles of two sizes 2909 for 3 minutes
and 2504 for 6. In the 6 minutes the peak was reached within the first 171 tiles of 1440 and never again, and the memory in use
ended at 1218, as with one size (1214). So the extra does not grow with time. The model alone, on 8 rounds of batches of 16, peaked
at 1917 with one size, 2016 with two and 2292 with three, by the second round: it is working memory for each size, and how much is
in use at once varies between runs.

## packages/senselab/src/senselab/data/device_memory/track_people_transformers.yaml

### device_memory_bytes

8,008 MiB: the memory in use on an H100, as its driver tells it, after each of the 12 DanceTrack videos of the section of `track_people.yaml`,
the most of them, for 19 people in view. The one with four people used 3,870 MiB.

## packages/senselab/src/senselab/data/device_memory/facial_affect_pyfeat.yaml

### device_memory_bytes

2 118 189 056 bytes: the most of an H100 in use, the CUDA context included, over the eight runs of `pyfeat` in job 34720617
(commit 78c6fd454), at the end of the one on tiles of two sizes. In MB of 10^6 bytes, peaks:

| Run | GPU allocated | GPU reserved | Whole GPU in use | Main memory |
| --- | --- | --- | --- | --- |
| two tiles, 3 minutes | 659 | 1086 | 1822 | 2388 |
| 15 minutes | 659 | 1086 | 1822 | 2425 |
| 30 minutes | 659 | 1086 | 1822 | 2457 |
| 60 minutes | 659 | 1086 | 1822 | 2554 |
| upright, 3 minutes | 656 | 810 | 1546 | 2358 |
| upright, `batch_size` 64 | 656 | 810 | 1546 | 2349 |
| whole frame, 1280 wide | 622 | 755 | 1491 | 2353 |
| tiles of two sizes, 3 minutes | 659 | 1380 | 2118 | 2443 |

The second size raises only what torch keeps reserved: what is allocated peaks at 659 MB and is 294 between batches with one
size and with two. So the largest pass sets the need, and the rest is torch's cache of freed blocks, which torch gives back
before it raises an out-of-memory error. The cache was at 1376 MB in the four samples from 171 to 636 of 720 crops, and 4 MB
higher after the last, smaller batches. On a card with room it may grow with a third size; neither that nor a nearly full card
was measured. Main memory peaks 167 MB higher at 60 minutes than at 3; in that hour its anonymous part was 1610 MB at the
start, 1699 at most and 1567 at the end. The second size added 56 MB of main memory here, and about 1000 on a Mac's CPU. The
context's size differs between cards, and a higher `batch_pixels` needs more, so the figure is a floor and not a guarantee.

## packages/senselab/src/senselab/video/tile_rows.py

`FILL_STRIDE` 8: 1.x's. It fills a tile's name label with the mean of every eighth pixel each way, cut to a whole level. The
mean of all pixels, which this module took at first, gives another level on some frames. On the photograph's call (90
crops, CPU, 1.x and 2.x in one env) 362,880 of 34,473,600 crop bytes then differed from 1.x's, by one level; the model's
features moved by up to 2.1e-4, AU25 by 2.0e-4 and the gaze by 0.0033 degrees. On an H100 (job 34680862) it was 359,856
bytes, and AU14 moved by 0.030 and AU28 by 0.018, each in one frame. With the stride, crops and measures are equal on both.

## packages/senselab/src/senselab/video/tile_frames.py

Peak memory of the landmark worker on a call of two tiles analyzed at 10 frames a second, on an M1 with the network denied
(macOS physical footprint; two runs of each at 3 and 15 min, one at an hour):

| Length (file) | Rows as lists of floats | Rows in one `array` |
| --- | --- | --- |
| 3 min (7 MB) | 214, 215 MB | 180, 183 MB |
| 15 min (37 MB) | 345, 351 MB | 309, 309 MB |
| 1 h (147 MB) | not run | 372 MB |

- Counting the faces with a detector of its own, added later, makes it 208, 327 and 386 MB (one run each).
- With the rows dropped, 15 min of tracking left the memory level (217 MB), and so did the model alone (230 MB) and reading
  alone (226 MB). With them kept it grew by 25 MB over the last 9 min. So the lists were what grew with the length.
- What is left at 15 min against 3 is there before the first frame is measured: the checked reader (`ChunkChecked`) holds
  up to two chunks of the file, of 64 MiB, and a third while it reads one. Alone, it peaked at 62 MB on the 7 MB file, 180 on
  37, 366 on 147 and 382 on 586: it levels off, so the peak follows the file's size until about 150 MB, and not the length.
- A row of 68 values and its span is 560 bytes, which is the output itself: at most 32 MB an hour for two tiles at `max_fps`
  8. The labels are references until the end. The frame times of the video add a few MB an hour.
- The outputs of `video.tiles`, `video.face_landmarks` and `video.facial_affect` were the same bytes before and after this
  change and that of the frame reader, on the parity call and on one read at a reduced size.

## packages/senselab/tests/video/tiles_test.py

`data/tiles_1x.json` is 1.x's output at the commit the file names, on the ten cases of `gallery_fixture.py`, whose tile
positions, gray means and six frames follow 1.x's own tests and are inputs. The test asks for equal boxes, and for equal confidences to
pytest's default tolerance. `SETTINGS` and `PAIR` are inputs.

## packages/senselab/tests/video/data/face_people.yaml

The portrait in the other tests of `video.face_embeddings` is of one person, so it cannot show whether the vectors tell
people apart. For that, 30 pictures of ten adults are compared in all pairs: 31 of one person, 404 of different people.

The test fails if a picture gives no face, if the median cosine of the pairs of one person is not above that of the
pairs of different people, or if it is not above that of the pairs chosen as alike. These conditions were written before
the first run. Pairs that overlap are printed and are no fault. No threshold and no accuracy is taken from the result.

Each picture is made into a video, as the task takes no picture: three equal frames, of which the first counts; the
longer side at most 1920 pixels, that of a common HD video, and never enlarged; MPEG-4 at 20 Mbit/s, a high rate so that
compression changes the faces little. These were chosen and not measured, and other values would give other cosines.

The first run passed. Cosines of all pairs:

| Pairs | Number | Lowest | 5 % | 25 % | Median | 75 % | 95 % | Highest |
|---|---|---|---|---|---|---|---|---|
| One person | 31 | 0.226 | 0.333 | 0.536 | 0.656 | 0.740 | 0.818 | 0.862 |
| Different people | 404 | -0.157 | -0.041 | 0.049 | 0.112 | 0.154 | 0.247 | 0.357 |
| Different people chosen as alike | 33 | -0.030 | -0.021 | 0.073 | 0.123 | 0.170 | 0.235 | 0.298 |

Two pairs of one person are no higher than the highest of different people: 0.226 and 0.235, both with the picture
`p02/2`, whose counted box is no face (below). 28 pairs of different people are no lower than 0.226. The
pairs of one person that are 18 to 23 years apart have 0.51 to 0.80, and no fall with the years is seen. That rests on
four such pairs, of three people. It is no finding on aging, and says nothing about children, whose faces change quickly.

Diagnosis after the numbers: in `p02/2` and `p10/1` the detector found two faces. The test prints since then the box, the
score, the height and the likeness of each face of such a picture. The last column is the median cosine with the person's
other pictures. What each box shows was seen by looking at the picture.

| Picture | Box | Area, share of the picture | Height | Score | Median cosine | Shows |
|---|---|---|---|---|---|---|
| `p02/2` | 0, counted | 0.0052 | 70 | 0.76 | 0.231 | the opening of a helmet held in the hand, with its mask |
| `p02/2` | 1 | 0.0038 | 69 | 0.93 | 0.704 | the person's face |
| `p10/1` | 0, counted | 0.0178 | 173 | 0.94 | 0.648 | the person's face |
| `p10/1` | 1 | 0.0025 | 63 | 0.67 | 0.132 | a hand on a helmet, and a strap |

So the two lowest pairs of one person come from a box that is no face, and not from a small face. This was seen after
the numbers and changes nothing in what counts: the first table is the result, with the helmet in it. Two boxes give no
value for the score.

### source

NASA, which its terms ask to be named. The pictures are fetched for the test and deleted after it.

### terms

NASA's words, from the address and on the day given there.

### alike

Four pairs of people alike by sex, age and appearance, which are harder to tell apart than people who differ.

### people

Chosen to differ, and to include the pairs of `alike`. Each has two to four pictures from different days, most of them
years apart. The people, the pictures and this list were fixed before any number was seen; nothing is added, dropped or
replaced afterwards. NASA does not version its files, so each is pinned by its sha256, and a changed one fails the test.

## packages/senselab/tests/video (tile_rows, tile_frames, face_landmarks, gaze and facial_affect tests)

Their numbers are inputs, or values computed by hand from them: a 20 degree rotation, an iris a fifth of an eye off center,
faces of a set size, frames of the 25 fps synthetic video. The tolerances 1e-6 degrees and 1e-9 are for rounding in float64.
A rate of at most 8 of 25 frames a second is every fourth frame, so 25 frames give 7; at most 2 is every 13th, so 2.
1.2 times the size of the values is the room a growing `array` may take: CPython adds a sixteenth when it grows, and the rest is
spare. A list of floats for each row takes 4.1 times.

## benchmarks/exit/orcd/lib.sh

`orcd_ffmpeg_links` links FFmpeg's libraries of `FFMPEG_LIB` and what they need, not the folder itself. A conda folder also has a
libstdc++ newer than the system's. First in `LD_LIBRARY_PATH`, it hid that `pyfeat` did not start on a CPU node: on Rocky Linux 8.10 the
old env's `torchcodec` loaded with the whole folder, and failed without it and with the links. 1.x's `torchcodec` 0.11.1 reads an audio
file with the links and fails without them; the samples are the same with the links and with the folder. `step-parity.sh`
passed with the links on a CPU (job 34809535: embeddings, and 16 to 8 kHz). A library that `ldd` does not
find ends the step at once, since 1.x would only fail later. Folders below `FFMPEG_LIB` are not read: conda's Python has other FFmpeg
copies there, in the wheels of `av` and others.

## benchmarks/exit/orcd/step-facial-analysis.sh

1.x runs with certifi's root certificates in `SSL_CERT_FILE`, for its process alone: it downloads the landmarker with
`urllib`, and uv's CPython found no roots on a cluster node (`CERTIFICATE_VERIFY_FAILED`). The workers of this package
download through `huggingface_hub`, which brings its own. 1.x's `pyfeat` lock holds `torchcodec` 0.17.0 from PyPI, which
links CUDA 13 beside a `cu128` torch. Its CPU build, used before, needs a newer libstdc++ than Rocky Linux 8 has, which the whole
`FFMPEG_LIB` folder gave. 1.x does not decode with it either, so the step puts an empty package in its place.
1.x's installer takes `torch` 2.11.0 from the index of the host's CUDA and `torchvision`
0.26.0 from PyPI, which is the `cu130` build: on a CPU node `import feat` failed with "operator torchvision::nms does
not exist". The step replaces it with the same version built for the installed `torch`, whose local version names the
index (`cpu`, `cu126`, `cu128` and `cu130` all hold both). Before the tests it imports what 1.x's affect worker imports
and runs one `nms` on the tier's device, and ends with exit 3 if that fails. On the GPU tier the step gives 1.x
`SENSELAB_TORCH_INDEX_URL` for `cu128`, the index 1.x's lock was made with: 1.x reads "CUDA Version:" from `nvidia-smi`,
driver 620.70.10 prints "CUDA UMD Version: 13.5", and 1.x then installed the CPU build (job 34667292). 1.x's
`mediapipe-face` env gets `mediapipe` 0.10.33 in place of 1.1.1, so that the run reports nothing to Google; the
landmarks are the same (see `mediapipe` under the env inputs above). `HF_HUB_DISABLE_TELEMETRY` stops the Hub client's
reports on its transfers.

3 hours, 8 CPUs, and 32 GB (CPU) or 64 GB (GPU), with 1800 s a test, are the requests of `step-video-embeddings.sh`, taken
as a **placeholder**: the CPU run fits them. On the GPU tier the tests took 15 minutes (job 34672586), and the memory of affect at
four lengths, 108 minutes of video, adds at most 54 minutes by the rate above, and the four shapes, 12 minutes, at most 20
by their pixels, so 3 hours hold both. That step has a cap of
7200 s and runs after the tests even when one failed, since its figures do not depend on them.

## scripts/data/license_policy.yaml (facial analysis)

### distributions

`env-lock/pyfeat` allows what `env-lock` does and `gpl-3-only`, as `env-lock/qwen-asr` does, because the lock holds
`easing-functions` 1.0.4 (GPL-3.0-only), a dependency of `py-feat`. This is a policy exception, for this lock alone: any
other lock, and the three published distributions, still fail the package.

- `easing-functions` comes in through `py-feat` only. The env is isolated: a worker process runs in it and no senselab
  distribution links it.
- In the `py-feat` 2.1.5 wheel one statement imports it, inside a function body (`feat/plotting.py`, line 1473), in a
  helper that interpolates action-unit values for animation. No other module names it.
- The worker imports `feat.detector_v2`, `feat.face_detectors.Retinaface.Retinaface_test` and
  `feat.multitask.inference`, so it does not import `easing-functions` unless that helper is called. This was read from
  the source on 2026-12-26; `test_the_affect_worker_does_not_import_the_gpl_package` in
  `packages/senselab/tests/video/facial_analysis_env_test.py` checks it in the env.
- A later lock could leave the package out. `scripts/lock_envs.py` has no option to exclude or override a dependency, so
  that needs a change to the script first.

`allow_bundled` of `env-lock/opencv`, `env-lock/mediapipe-face` and `env-lock/pyfeat` adds the copyleft set for bundled
libraries only, as `env-lock/av` does: the three envs hold the same `av` 19.1.0 wheel, which bundles libx264 and libx265
(GPL). Their packages are held to the sets they had.

### permissive-other

`MIT-open-group`, `HPND`, `HPND-sell-variant`, `IJG`, `libpng-2.0` and `libtiff` join it for libraries that the OpenCV
and Pillow wheels bundle. They are notice-only licenses. The three published distributions do not allow this set.

### bundled_libraries

The records of 2026-12-26 cover every library that `check_licenses.py --site` found in the three envs on Linux x86_64.
`pyfeat` has no `torchcodec` since #1021, so those of its CPU wheel are gone.

- Each names the text that was read: the license file in the wheel, or the library's own repository when the wheel has none
  for it. The repository was read at its main branch unless the URL names a tag, so it may differ from the bundled version.
- FFmpeg in the two OpenCV wheels is LGPL-2.1-or-later by the license string in the libraries themselves. It has no x264 or
  x265, unlike `av`'s.
- `mediapipe` is recorded by its wheel's own license. `libmediapipe.so` links other projects statically; the 0.10.33 wheel
  names none of them, and they have no records of their own.
- `nccl` keeps the license its package declares, `LicenseRef-NVIDIA-Proprietary`, though the wheel ships a BSD text.

### manual

`skops` 0.16.0 names no license beyond the classifier `License :: OSI Approved`, and its wheel ships the MIT text.
`nvidia-nccl-cu13` 2.28.9 declares `LicenseRef-NVIDIA-Proprietary` in its wheel's metadata, which the PyPI release JSON
omits. `easing-functions` 1.0.4 declares `GPL 3.0`, with no "or later", and ships the text of version 3. All three were
read from the wheels on 2026-12-26.

## packages/senselab/src/senselab/evaluation/data/evaluation.yaml

### confidence

The usual nominal coverage, and the one #645 reports.

### draws

#645's default. The Monte Carlo error of a 2.5 % bound's tail share over 2000 draws is `sqrt(.025 * .975 / 2000)`, 0.35 %.

### seed

Any fixed number: the default makes a comparison repeatable, and the result records it.

### max_undefined

#645's limit: past 5 % the draws with a value are no longer a sample of all draws, and the interval covers too little.

### block_cells

Memory only, never a result. A cell is an 8-byte integer, so a block of draws holds at most about 8 MB, and the sums made from
it a few times that. A block is never less than one draw.

### min_groups

60, from `benchmarks/evaluation_coverage.py groups`: 5000 simulated datasets of 2000 draws per cell, one seed. Each person has an
error rate; in one case the people are alike, in the other a few hard speakers carry most of the errors, as with disordered
speech. Each has 1 or 10 recordings, and the interval is of a tool's value or of the difference between two tools. The table is the
share of intervals that hold the true value:

| data | 10 groups | 20 | 30 | 40 | 60 | 100 | 200 |
|---|---|---|---|---|---|---|---|
| people alike, one recording each, a tool's value | .890 | .926 | .927 | .931 | .941 | .947 | .942 |
| people alike, ten each, a tool's value | .898 | .920 | .942 | .932 | .944 | .943 | .947 |
| a few hard speakers, one each, a tool's value | .715 | .814 | .859 | .890 | .911 | .921 | .935 |
| a few hard speakers, ten each, a tool's value | .723 | .842 | .885 | .902 | .920 | .930 | .940 |
| a few hard speakers, ten each, a difference | .880 | .880 | .886 | .902 | .924 | .928 | .941 |

The rule, written before the run: the smallest number of groups from which on, in every cell, the coverage less 1.645 standard
errors is at least .90. 40 misses it (.890) and 60 meets it (.911). Nothing in a small sample tells people who are alike from
people who are not, so the worst case sets the minimum.

### min_label_groups

40, from `benchmarks/evaluation_few_of_a_label.py`: 3000 simulated datasets of 1000 draws per cell. Each has 60 or 200 people with 1 or 5
rows each, one label per person, and normal scores whose true AUROC is .75, .90, or .97. The intervals are of balanced accuracy, macro-F1,
MCC, accuracy, F1, AUROC, and PR-AUC, of one classifier, of the difference between two equally good ones, and of that from one with an
AUROC of .75. The rule is that of `min_groups`: the smallest number of people of the rarer label from which on, in every cell, the share
of intervals that miss the true value, plus 1.645 standard errors, is at most .10. 30 misses it (.125, one AUROC of .97) and 40 meets
it (.089). With one number per metric only F1 of the positive label would be lower. The differences alone would need 25; one number is simpler and errs
on the safe side.

The rule holds up to an AUROC of .97. At .99 (`--auroc 0.99`, the difference also from .95) one classifier misses in .146 with 40 and .109
with 60, so no number tried meets it there. The minimum stays 40, the page and `help` say so, and #1204 has what could be better.

### few_of_a_label

For the table of the reference page: the metric with the most misses in that run, by the people of the rarer label and the true AUROC. The
column of the difference has the larger share of the equally and the unequally good pair.

### min_differing

2, from `benchmarks/evaluation_coverage.py differing`: 5000 datasets of 2000 draws per cell. 2 % or 5 % of people fail badly (error
rate about .8) and nobody else makes an error, so the interval rests on a few people. A group differs when its value is not the most
common one. The rule, written before the run: the smallest number for which, in every cell, (a) the share of all datasets that get
an interval and one that misses the true value, plus 1.645 standard errors, is at most .10, and (b) where at least half the datasets
get an interval, the share of those that hold the true value, less 1.645 standard errors, is at least .90. With 1, six cells fail;
with 2, none. The coverage of the intervals given with 2, and how many datasets get one:

| data | 60 groups | 100 | 150 | 200 | 300 | 500 |
|---|---|---|---|---|---|---|
| 2 % fail, 1 recording each, a tool's value | .990 (34 %) | .978 (60 %) | .953 (81 %) | .946 (91 %) | .920 (98 %) | .930 (100 %) |
| 2 % fail, 1 recording each, a difference | .981 (50 %) | .958 (76 %) | .923 (93 %) | .916 (97 %) | .910 (100 %) | .928 (100 %) |
| 2 % fail, 10 recordings each, a tool's value | .993 (35 %) | .990 (61 %) | .991 (79 %) | .980 (92 %) | .942 (98 %) | .936 (100 %) |
| 2 % fail, 10 recordings each, a difference | .976 (51 %) | .953 (80 %) | .928 (94 %) | .916 (98 %) | .918 (100 %) | .933 (100 %) |
| 5 % fail, 1 recording each, a tool's value | .963 (81 %) | .930 (96 %) | .922 (100 %) | .938 (100 %) | .935 (100 %) | .939 (100 %) |
| 5 % fail, 1 recording each, a difference | .936 (92 %) | .912 (99 %) | .919 (100 %) | .924 (100 %) | .941 (100 %) | .944 (100 %) |
| 5 % fail, 10 recordings each, a tool's value | .989 (81 %) | .953 (97 %) | .938 (100 %) | .935 (100 %) | .940 (100 %) | .940 (100 %) |
| 5 % fail, 10 recordings each, a difference | .931 (93 %) | .916 (99 %) | .937 (100 %) | .934 (100 %) | .943 (100 %) | .945 (100 %) |

What it cannot see: when everybody else makes a few errors too (rate .03), every group differs and an interval is always given. With
2 % of people failing, an interval of a tool's value then holds the true value .69 to .71 of the time at 60 groups, .80 to .86 at 100,
.89 to .90 at 200 and .91 to .93 at 300; with 5 % failing, .86 to .89 at 60 and .90 to .92 at 100. A difference stays at .89 or more
when the two tools are equally good. When only one of them fails on those people, which is what a comparison is to find, it does
not. `benchmarks/evaluation_coverage.py alone` (5000 datasets of 2000 draws, everybody else at .03 with both tools, an interval always
given) has the share of intervals that hold the true difference:

| data | 60 groups | 100 | 150 | 200 | 300 | 500 |
|---|---|---|---|---|---|---|
| 2 % fail, 1 recording each | .780 | .824 | .876 | .905 | .917 | .931 |
| 2 % fail, 10 recordings each | .707 | .851 | .891 | .906 | .928 | .931 |
| 5 % fail, 1 recording each | .870 | .904 | .927 | .927 | .934 | .952 |
| 5 % fail, 10 recordings each | .889 | .919 | .930 | .938 | .938 | .945 |

This is a stated limit and sets no minimum: people so rare may not be in the data at all, and no rule on the data can repair that. The
page states it, and the print shows the part of the errors, and of a difference, that the largest group makes.

### same_value

1e-9 of the largest value, or 1e-9 when that is below 1. A value pooled from recordings has a rounding error of about 1.1e-16 per term, so
at most 1e-10 over a million of them, and two people's equal values can differ in the last digits. Two rates that really differ are
further apart: 1/n and 1/(n + 1) by more than 1e-9 for any n below 30,000 words of a person.

### better

What each metric measures: `wer` and `der` count errors, the others correct finds (precision, recall, F1, average precision). A metric
whose measures go both ways has a direction for each. One that is not in it, or is a function, is printed without a direction.

### covers

A tool that looks at few frames can find everybody in those. With labels every half second in a video of 29.97 frames a second, a tool at 8 frames a second looks at 67 of 240 labeled frames, and its recall is over these alone. So a comparison prints that share for each tool, by the metric's own measure of it. `points` names the function that says which labeled points a tool gives in a recording: a point that a tool gives in none scores 0 for everybody, which looks like a bad tool, so the comparison names it.

### rare_failures

For the note beside every interval and the reference page. The lowest coverage with 60 and with 200 groups over the cells above (see
`min_differing`) where 2 % of people fail badly and everybody else is at .03: the interval of a tool's value. That of a difference with only
one tool failing is close, .707 and .905. The note says it in tenths, 7 and 9 of 10.

### worst_coverage

The lowest coverage over the cells of the same run, for the note beside an interval that a user asked for below `min_groups`.

### delong

`min_each` is 40 rows of the rarer label, from `benchmarks/evaluation_delong.py`: 3000 simulated datasets per cell of 60, 200, or 1000
people with one row each, normal scores, and independent or correlated classifiers. The pairs of true AUROCs are .75, .90, .97, and .99 each
with itself and with .75, .97 with .90, and .99 with .95. The rule is that of `min_groups`: the smallest number from which on, in every
cell, the share of 95 % bounds that miss the true difference, plus 1.645 standard errors, is at most .10. Up to .97 it gives 40: 20 rows
miss in .100, 30 in .096 (.105 with the error added), and 40 in .077. With .99 against .95 it gives 60 (.088), and 40 misses in .116.
The minimum is 40, the same as `min_label_groups`, which holds over the same range, and the page and `help` say what happens at .99. Two
equally good classifiers need fewer (.086 with 10), so a p-value is safer than the bounds. `missed` holds these shares for the page.

### boxes

`thresholds` are COCO's ten overlaps, 0.5 to 0.95 by 0.05 (`cocoeval.Params.setDetParams`), so that `mean_ap` can be put beside published numbers. They are choices of that benchmark, not measured here.

### detection

`shuffle_draws` is 10, the default of `shuffle_floor` in the 1.x module of #636; `seed` is any fixed number, so that a report repeats, and the report records both. More draws only make the mean score of the shuffled detections steadier: the time of a report grows with them.

### band

What `choose_band` suggests a `band` of `signal.group_embeddings` from. *Joined* is the highest similarity at which the
grouping's clustering joins two known people. *Held* is the mean similarity to the other recordings of their own person that
95 % of the embeddings reach. The band is (joined, the larger of held and joined + `margin`), and there is none when held is not
above joined, or when the second number would be 1, at which only copies are joined. All of this was chosen and tested on made-up vectors, never on real voices or faces.

`margin` 0.04: chosen on one set of simulations and confirmed on another. In the first, which gave a band to people who
overlap too, 0.02 and 0.04 were compared on a family of three kept back, 180 runs each with three in ten turns noisy. At a
likeness of 0.8 in the family, more than 2 % of the turns went to another person in 12 runs with 0.02 and in 2 with 0.04. The
second is the test below.

`held_share` 0.95: chosen, not compared with others. It leaves about one in twenty of the known embeddings under *held*.

`min_people` 3 and `min_recordings` 2: the fewest that were tested. Every number of people (3, 4, 6, 12) with every number of
embeddings each (2 to 24) had merges in at most 4.4 % of the runs. Fewer were not tried: with one recording of a person,
nothing says how alike their recordings are, and two people say little about others.

`max_rows` 10 and `max_listed` 3: bounds on what is read at a glance; all people and recordings are in the result.

The test is 12,000 runs, seeds 100000 to 111999. Its rules, settings and marks were written down on 2026-12-27 at 08:01:42 UTC,
before the first run. The script has the sha256 895f4113e4b8d34e343e62c3e8a4933f4e58f70ff4ba464b37db840b936a239e, and
`tests/evaluation/data/choose_band.json` holds four made-up sets with the bands it gave. Drawn for each run:

- 24 or 192 dimensions;
- noise of length 0.5 on each turn, and of 0.3, 0.7 or 1.0 on three in ten;
- a likeness of 0.5 to 0.9 within a family, and 0.2 between strangers;
- a shift of length 0, 0.3 or 0.6 for each recording;
- 3, 4, 6 or 12 known people: families of three, one such family among strangers, or strangers only;
- 1 to 3 recordings of each person with 1, 2, 4 or 8 turns.

The band was used on a new family of three with 2 recordings of 10 turns each. A run counts as merged when more than 2 % of the
turns are in a group that is mostly another person's. In the 5,389 runs with relatives known and two or more recordings each:

| Rule | Merged | Turns without a label | A person in two groups | A band where one could work |
|---|---|---|---|---|
| this one | 2.1 % | 9.5 % | 9.8 % | 66.5 % |
| no margin | 3.5 % | 10.3 % | 8.6 % | 66.5 % |
| the middle of joined and held | 7.5 % | 12.0 % | 1.6 % | 66.5 % |
| this one without `recordings` | 1.4 % | 11.2 % | 28.6 % | 71.3 % |
| always 0.4 and 0.6 | 28.0 % | 16.8 % | 24.3 % | 100 % |

A band could work when one of 13 second numbers from 0.3 to 0.9 grouped the new family without a merge and with half of the turns
right. The marks were merges in at most 5 % of the runs with a band and at most 10 % at any one setting (the worst was 5.2 %, at
a shift of 0.6), at most 35 % of the turns without a label, and a band in at least 70 % of the runs where one could work. **The
last was missed.** That a person can be in two groups was not among the marks.

With only strangers known (2,665 runs), this rule merged people of the new family in 26.7 % of the runs, and 0.4 and 0.6 in
27.2 %.

The known and the new relatives had one likeness in each run, so 2.1 % is for new people about as alike as the known ones. A
small check, not part of the test: 120 sets each, seeds 810000 to 810119, 192 dimensions, three known relatives with 2
recordings of 4 turns and a new family of three. Sets with a merge, of those with a band, by the likeness of the new family; the
mean similarity measured between recordings of its members is beside it:

| Known people | New people | Noise 1.0 on three in ten turns, shift 0.3 | Noise, shift, recordings and turns drawn as in the test |
|---|---|---|---|
| 0.7 | 0.7 | 1 of 116 (measured 0.46) | 1 of 118 (0.49) |
| 0.7 | 0.8 | 50 of 116 (0.53) | 15 of 118 (0.56) |
| 0.7 | 0.9 | 115 of 116 (0.60) | 46 of 118 (0.63) |
| 0.5 | 0.8 | 61 of 120 (0.53) | 17 of 120 (0.56) |

The recordings to listen to are of three kinds: more like another person than like the others of their own; holding the
embeddings least like their own person, which are those at or under *joined* or under *held*; and, without a band, the two that
hold the two most alike turns of the two most alike people. None has a constant of its own, so the second kind is never empty.
They were tried on 100 made-up sets at each likeness of 0.4, 0.6, 0.8 and 0.9 with 192 dimensions and 3 recordings of 4 turns of
each of four people. Counting only what is printed, what was wrong was named in all 400 sets each with one
recording under a relative's name, one noisy turn, one noisy recording, or one noise in a turn of two people. With one turn in
which two people speak it was named in all 373 sets without a band and in 24 of 27 with one.

## packages/senselab/src/senselab/evaluation/data/robustness.yaml

None of these decides whether a tool is accurate. They choose what is tried and when a hint is printed (#914).

### time_limit_s

The longest generated recording is 300 s, so a tool three times slower than the recording still ends. Chosen, not measured; set it
for a slower tool or longer recordings.

### end_after

Three calls that each ran into the time limit, or lost their worker, cost the most a check should spend on a tool that does not work here,
and are enough to look into. Other errors do not count: they are quick, and a tool that needs two channels breaks on every recording with
one. Chosen, not measured.

### timeout_grace_s

pydra waits a minute after the limit for a call to end by itself. A tool in this check that is past 15 minutes is not about to end, so 5 s
is enough to hand back a result that is just late.

### replacements

An error of an unknown kind can be the machine's, so its call is tried again on a new worker. The check tries it twice, not the six times
of the packaged profiles: each try can load a model, and every recording that breaks is then tried again alone.

### again_s

A bare `except` can swallow the first attempt to end a function. A second later is soon for a person and leaves a clean-up handler time.

### same_rel

A float32 number is exact to 1.2e-7 of its size. Sums over many samples, and kernels that add in another order, lose about two digits more.
Differences up to 1e-5 of the largest number are that, not another answer. Whole numbers have no tolerance. Chosen, not measured.

### slack_steps

A time read from a grid can be off by one of its own steps, as when the last frame reaches past the end. More than one step is not
explained by rounding.

### same_answer_min

Two recordings can well have one answer (a language, no speech in either). Three is the fewest for which one answer to all of them is
worth a look; it stays a hint.

### max_rows

The 20 sound conditions twice. More recordings are counted instead of listed.

### max_reason

About two lines of a terminal. The full text is in the tables.

### max_names

As many recordings or columns as fit a line with the message. The tables have all of them.

### ranges

What the unit allows by definition: a probability lies in 0 to 1, a count, a number of words or a frequency is not negative, and a sample
relative to full scale lies in -1 to 1. A sample of a float file may lie outside; that is what the hint is to show. Units without
a bound, such as dB, are not listed.

### voice

A sound with the pitch, formants and rhythm of speech, not speech. `vowels` are the mean formants of five vowels of men (a, i, u, epsilon
and open o) from Peterson and Barney (1952, doi:10.1121/1.1906875). Four syllables a second is within the usual 3 to 6 of
read speech, and seven of them before a pause make a phrase of about two seconds. The other values shape the sound only: a
formant width that covers a harmonic of a high voice, harmonics to 5 kHz so that each formant is excited, and a slow movement of
the pitch by a tenth. A stretch of 10 s keeps the 300 s recording fast to make. The seed makes each file the same every time.

### audio

One property is changed at a time from `defaults`: a mono 16 kHz 16-bit WAV of 5 s, the form most speech tools read, at 50 dB over the
noise and 6 dB under full scale. `distant` changes three, since a far microphone does. The strengths are past what a good recording
has, so that a tool that needs one is seen, and are chosen, not measured:

- `noise` 0 dB: as much noise as voice.
- `echo` 0.25 s at 0.6: longer than the 50 ms in which an echo is heard as one sound with its source.
- `distant`: a reverberation time of 0.8 s, a room's sound 6 dB over the direct one, noise at 15 dB, and a peak of -30 dBFS.
- `low_level` -60 dBFS: a peak of about 33 steps of 16 bits.
- `clipping` +12 dBFS: peaks four times over full scale, cut off.
- `very_short` 0.02 s: shorter than the 25 ms window of most speech features, so a tool that needs one window must say so.
- `long` 300 s: ten times the 30 s window of Whisper, so a tool must cut or refuse.
- `two_speakers`: pitches of 120 and 210 Hz, about the means of men and women, with turns of 1.5 s that overlap by 0.3 s.
- rates: telephone (8 kHz), CD (44.1 kHz) and video (48 kHz). Channels: 2, and 6 for a 5.1 recording.
- formats: those libsndfile writes and people send (24-bit and float WAV, FLAC, Ogg Vorbis, MP3).

### video

`defaults` is 3 s at 10 frames a second of 320 by 240, small enough to make in a moment. `small_frames` is under the input size of common
detectors, `large_frames` is full HD, with 10 frames so that the file, which is not compressed, stays near 60 MB. `uneven_rate` leaves
out single frames and runs of two and three, as a phone or a call does. `one_frame` has no movement to follow. `clip` has 64
frames, what V-JEPA 2 reads: it says that a shorter video has no result, and refuses a longer one. The sound is mono at 16 kHz, what
the model that hears video takes; `low_rate_sound` keeps 8 kHz, so that its refusal is seen, and `phone` is upright with stereo
sound at 48 kHz.

### tone_hz

`multimodal.demux` puts the sound of each video on a clock of its own, and a run refuses equal sounds on two clocks (#1035). With one tone
for all, the sounds of videos of one length were equal, and `video.localize_events` could not be planned. Steps of 20 Hz from 440 Hz
tell them apart; the pitch itself means nothing.

## packages/senselab/src/senselab/multimodal/frames.py (#841)

One chooser takes frames at a rate, 1.x's rule (`iter_frames` of the facial analysis at `156acfc2`): the first frame at or after
each instant `k / fps` by the frame's own time, no frame twice.

The early tolerance is max(0.1 ms, the timestamps' rounding error). Where times are rounded to a tick, the error is half a tick.
Where the container counts frames (AVI, MXF), times are exact and the error is zero, and so it is for any tick that is a whole
fraction of a frame, such as 1/50 s at 25 fps. Half the 40 ms tick of a 25 fps AVI would take the frame at 0.48 s for the instant
0.5 s, whose frame is the one at 0.52 s.

The tick and the stated rate alone cannot tell the two apart: 1 ms divides the 40 ms of 25 fps, and an uneven video on 1 ms ticks can
state 25 fps. The times can. They count as exact when every frame is a whole number of stated frame periods after the first (`on_period`,
to the ns times are kept in); one frame off its period shows that the tick rounds. A task that reads a video in one pass
(`video.sample_frames`) counts them exact until the first such frame.

Known limit: a 60000/1001 GIF states 100 fps on 10 ms ticks. Its stated period is itself one tick, so its times read as exact although they
are rounded, and it gets 0.1 ms.

`EARLY_NS`, the 0.1 ms, is 1.x's tolerance, and covers the 90 kHz ticks of MPEG streams (error 5.6 us). It is a fortieth of the
4.2 ms between frames at 240 fps, so it takes no frame of the instant before. 1.x applied it once in seconds and once in steps, so a
frame a little early could be followed by a second one for the same instant; here both are the same.

Read back from 8 s files written by ffmpeg 9.0.2 and PyAV 17.0.1 at 24000/1001, 24, 30000/1001, 30 and 60000/1001 fps (GIF, WMV and MXF
by ffmpeg alone; Ogg not tried, for want of an encoder):

| Container | Tick | Error in ticks, least and most |
| --- | --- | --- |
| Matroska, WebM, FLV, WMV | 1 ms | -0.48, +0.50 |
| GIF | 10 ms | -0.50, +0.50 |
| MP4, MOV, 3GP, NUT | 0.016 to 0.08 ms, a whole fraction of a frame | 0, 0 |
| MPEG-TS | 1/90000 s | -0.25, +0.50 |
| MPEG-PS by ffmpeg | 1/90000 s | -2 (0.02 ms), +0.50 |
| MPEG-PS by PyAV | 1/90000 s | -9.25 (0.103 ms), +0.50 |
| AVI without B-frames, MXF | one frame | 0, 0 |

No format rounds down a time it stores. Three errors are not rounding, and the tolerance is deliberately not widened for them:

- **MPEG-PS, up to 0.103 ms early.** The format stores a time per packet, not per frame: 15 for the 191 frames of the 24000/1001 file by
  PyAV. The stored ones are within half a tick. FFmpeg's demuxer fills in the others by steps of a whole number of ticks, 3753 for 3753.75,
  and falls behind until the next stored one. Files with few frames to a packet stay within 0.02 ms.
- **MPEG-PS, some frames one whole frame late** in four of the ten files. In the three examined, 3 to 14 frames in a row are late: one stored
  time in the file is that of the next frame, and the demuxer counts on from it: a defect of the writer, FFmpeg's muxer, which PyAV also uses.
- **H.264 AVI with B-frames, up to three frames off** (written by ffmpeg or PyAV alike). AVI stores no presentation times, so the
  demuxer gives the decoding order. This is how such files behave, not a writer's defect. Their times do not ascend, and the
  frame reader refuses that (`NOT_ASCENDING`).

An instant is counted from the first
frame, whose time is rounded too, so two errors can add up to a whole tick. An instant whose frame before reads within twice the
tolerance of it, but not within the tolerance, may therefore have a frame one too late; `Taken.late` names it and
`video.localize_events` records it (`late_frames`). Only a tolerance of half a tick comes from rounding. Where the tolerance
is 0.1 ms, a frame that reads 0.1 to 0.2 ms early, such as the 0.103 ms of MPEG-PS above, is passed over for the next one, and `Taken.passed_over`
names the instant (`passed_over` in the record). A confirmed constant rate names neither.

A confirmed constant rate needs no tolerance for rounding. At 10000/1001 of a 30000/1001 video on 1 ms ticks, frame 6 is at 200.2 ms,
its instant, and reads 200 ms. Where the frame times confirm a constant rate each frame is at the exact time `i / rate` its read time
stands for. Confirmed means `native_rate` finds a rate: one ratio, the stream's stated one or a standard rate, puts every frame of the
item within 2 ms (`REPRODUCE_NS`, two roundings to the 1 ms grid) of its place counted from the first frame, and without a stated
rate only one standard rate does. One frame further off, or two rates the times cannot tell apart, and every frame is taken by the
time read. A rate that divides a confirmed rate therefore takes every `d`th frame, as before #841.

A rate just under the frames' own must leave some out. 30000/1001 of a 30 fps video on 1 ms ticks:

| Video | Frames left out | Instants without a frame |
| --- | --- | --- |
| 30000 frames, rate confirmed | 30, one in 1001 (4, 1005, 2006, ...) | 0 |
| 30000 frames, one moved 5 ms, so not confirmed | 220, about 7 in 1000, in clusters (7, 10, 13, 16, 18, 21, 24, 1009, ...) | 190 |
| 10 frames, no stated rate, so not confirmed | 1 (7) | 1 |
| 40 frames, no stated rate, so not confirmed | 7 (7, 10, 13, 16, 18, 21, 24) | 6 |

The clusters are where the two rates have drifted apart by about half a tick, so that rounding puts one frame before its instant and the
next after. With no stated rate, 60 frames are enough to confirm 30 fps.

`video.embeddings` and `video.frame_metrics` keep their versions. The requests of `video.localize_events` are compared in the next section.

## packages/senselab/src/senselab/video/tasks/localize_events/vllm.py (#841)

An instant without a frame is sent the frame on screen then, a step of this task alone. The model reads the frames as evenly spaced at
`fps` and interleaves the audio by time. With a gap left out, the frames after it would run ahead of the audio, and one mapping of the
reply's times could not be right for an event seen and an event heard. `held_frames` counts these instants and its spans say where they
are, so a mostly frozen recording can be told from a normal one.

**Version 4: windows are split at an instant.** The model places frame `j` of a window at the window's start plus `j / fps`. Version 3
chose a window's frames by the times they read and split a refused window at the middle of its length. The first frame of the
second half could then lie up to one period after the half's start, and all its frames ran ahead of their sound by that much. With #841 a frame that
reads early by the tolerance could also fall in the half before its instant: 20 s at 2 fps, with the frame of 10 s reading 44 us early, was
sent as 21 and 19 frames for 10 s of sound each. Now each frame sent is at its instant, and a refused window is split at the instant nearest its middle. So:

- Every half but the first starts at the instant of its first frame. Frame `j` is at `start + j / fps` exactly, to the rounding of each instant to 1 ns.
- The sound of both halves is cut at the same time, at the first sample at or after it (`frame_at`), so none is lost or sent twice.
  The cut is less than one sample after the instant, 0.0625 ms at 16 kHz.
- Reply times are offset by the same boundary.
- A half is split again at one of its own instants. One with a single instant, or shorter than twice `min_window_s`, is not split, and the item is
  `Absent` (`too-long`) as before. Each split leaves fewer instants on both sides, so it ends.
- A half may be shorter than `min_window_s` by at most half a period, 0.25 s at 2 fps: the instant nearest the middle is at most that far from it.
  The exception is an item whose first frame comes after its middle and at most one period after its start: it is split at the instant after that frame, wherever that is.
- The halves' items are put together as they are. An interval across the split is two that touch there, and an instant exactly at the split that both
  halves report is there twice. The `localize_events` pipeline chains both within `gap_s`; the task alone does not.
- An item's first window starts at the item's zero, not at an instant, when its first frame comes at most one period later, as in a clip cut
  between two frames. That offset stays in the first window. After a longer gap the window starts at the first frame (version 6).
- An instant at or after the item's end is not sent: its frame belongs to the time after the item, though it may read just before the end.
  Version 3 sent such a frame, one more than the item's sound has room for.

**Version 6: a late first frame (#847).** The model takes the first frame and the first sample as one moment. When an item's first frame came later than
its start, the frames ran ahead of their sound by that gap, and an event seen was reported early by it; one heard was not. Above one period of `fps`, the first window now starts at the first
frame, with sound and reply times cut and offset as for the second half of a split window; the sound before it is not sent. Up to one period, 0.5 s
at the packaged 2 fps, the requests are those of version 5: it is the spacing of the frames, so an event is not placed more finely by them, and clips cut
between two frames keep the same requests. `first_frame_gap` records every gap. It concerns a whole video, or a clip span made by hand:
`signal.crop` starts a clip's extent at its first frame, so the clips of the `localize_events` pipeline have no gap.

**Version 7: enlarged frames are counted (#879).** `upscaled_frames` counts the frames the processor enlarges. It rounds each side to a multiple of 32 (`patch_size` times
`merge_size`) and enlarges when that area is below its limit for video, so 484 x 272, just above the limit, is enlarged too. The limit is the one a
call merges from the processor's defaults, 131072 pixels. `video_processor.size` of the pinned model says 3136, which is the limit of an image, read from its
`preprocessor_config.json`. Measured with transformers 5.19.0: 320 x 240 becomes 448 x 320 and 352 x 352 becomes 384 x 384, while 384 x 384 stays.

The requests of 165 items at a constant rate, each asked at five rates, were compared with those of version 3, which are those sent before #841 as well
(`tests/video/localize_requests_fixture.py`, first recorded at 290f6351b): seven standard rates, ns, 1 ms, 1/600 s and 1/90000 s ticks,
whole videos and clips, stated and unstated rates. The 165 requests that fit one window are the same. All 660 that were halved moved, for every kind of item:
the split is at another time and one half has another number of frames. In 144 of them a prompt also states another length, in tenths of a second. As each
item is halved at some rate, all 165 digests were recorded again. They all moved because the items have 121 frames: the middle, where version 3 cut, falls
between two instants, and version 4 cuts at one of them. A window whose middle is an instant is split as before, unless a frame's read time put it on
the other side.

## packages/senselab/tests/video/localize_events_split_model_test.py

Two kinds of video at 30 fps. The pinned processor keeps a video frame between 131 072 and 786 432 pixels (`Qwen3OmniMoeProcessorKwargs`, which
overrides `preprocessor_config.json`), so 640x360 becomes 640x352 and 1280x720 becomes 1152x640.

| Size | Length, rate asked | Tokens for two frames | Frames and video tokens of the whole | Of a half | Split |
|---|---|---|---|---|---|
| 640x360 | 40.1 s, 6 fps | 11x20 = 220 | 241, 26 620 | 120 or 121, about 13 300 | 20 s, middle at 20.05 s |
| 1280x720 | 41.3 s, 2 fps | 20x36 = 720 | 83, 30 240 | 41 or 42, 15 120 | 20.5 s, middle at 20.65 s |

vLLM refuses each whole because its encoder cache holds 25 088 tokens, the largest video it plans for: two steps of 12 544, the most tokens of one image
(12 845 056 pixels). It does not refuse them for `max_model_len`: the prompt of a 1280x720 video with its sound is 30 792 tokens, measured with the processor
(job 34683577), under 32 768. `localize_events_env_test.py` counts the tokens with the processor on a CPU node. The
engine's limit is taken from vLLM's own rule on a GPU node, in the split test's file: importing `vllm.multimodal` imports TorchCodec's CUDA build, whose library
`libnvrtc.so.13` is not found on a CPU node (job 34692550).

The reply must equal the replies to the two halves given as clips, the second moved by the split: they are the same requests, as at 30 fps each instant of
2 or 6 fps is a frame's time. A split elsewhere sends other frames and sound. An event counts as found when a reply in its own half has both edges within 1 s,
which is the output's time step at 2 fps: two frames of the model's temporal grid. The mark is kept at 6 fps, where the step is 1/3 s. The event across the split
counts as two parts. Of each group of 8 far events, and of the 5 parts near the split, 2 may be missed, the margin of the usecase's minimums. These marks were set
before any run at these lengths and sizes.

The silent videos were 1280x720 at first and missed the mark: 4 of 8, 0 of 8 and 2 of 5 (job 34683578), while the tone met it (8 of 8, 7 of 8, 5 of 5). Job
34685407 found the cause in the frame size (#883): of one square in 29 silent clips of 1280x720 at 2 fps, from 7 to 20 s long, 28 replies started at 3.7 s and 7
had both edges within 1 s. At 640x360 (20 s) 6 of 6 did, and at 320x240 (7 to 40 s) the replies followed the square, 23 of 41 within 1 s. The square covered the same share of
the height at every size, and every frame sent was the right one. So the judged silent videos are 640x360. Those of 1280x720 stay: their split is asserted and
their events are counted without a mark until #883 is settled.

Job 34689406 asked the same of vLLM and of transformers, on silent clips of 7 and 14 s at 2 fps with one square of 3 s, 12 for each size. The inputs were
the same in both, and so was the result:

| Size | vLLM, both edges within 1 s | transformers |
|---|---|---|
| 320x240 | 11 of 12 | 11 of 12 |
| 640x360 | 11 of 12 | 11 of 12 |
| 960x544 | 2 of 12 | 3 of 12 |
| 1152x640 | 1 of 12 | 2 of 12 |
| 1152x672 | 1 of 12 | 1 of 12 |
| 1280x720 | 2 of 12 | 2 of 12 |

From 960x544 up, 86 of the 96 replies started at 3.6 to 3.8 s. Sizes between 640x360 and 960x544 are not measured.

Job 34688372 measured the halves of three candidates at 640x360, each half as a whole video in one window with the test's own events, on one H100:

| Rate | Whole, halves | First half | Second half | Near the split |
|---|---|---|---|---|
| 6 fps | 40.1 s, 20 s | 8 of 8 | 8 of 8 | 5 of 5 |
| 4 fps | 60.2 s, 30 s | 6 of 8 | 8 of 8 | 3 of 5 |
| 2 fps | 116.2 s, 58 s | 4 of 8 | 3 of 8 | 3 of 5 |

6 fps was taken: 4 fps meets the mark with nothing to spare and 2 fps misses it. At 2 fps, all 10 events that begin 29 s or
more into the window were placed 1.1 to 2.6 s early, and 10 of the 11 before 20 s were within 1 s. Rate and length changed together, so which of them
matters is not known. The rate was picked on the clips the test uses, so the test shows that splitting works, not how accurate the task is. The packaged setting, 2 fps
with windows of 30 s, was not measured for the drift. One of the eight replies at
6 fps also held an event that was not there, 18.5 to 20.1 s. The test asks for the true events and does not count extra ones.

The test itself then ran whole (job 34692554, one H100) and passed. Every video was refused once and every reply equalled those of its halves. Events within 1 s:

| Event | First half | Second half | Near the split | All |
|---|---|---|---|---|
| Square, silent, 640x360, 6 fps | 8 of 8 | 6 of 8 | 3 of 5 | 17 of 21 |
| Tone, 1280x720, 2 fps | 7 of 8 | 6 of 8 | 5 of 5 | 18 of 21 |
| Square, silent, 1280x720, 2 fps (counted only) | 6 of 8 | 0 of 8 | 4 of 5 | 10 of 21 |

The silent 640x360 videos hold the events for which the halves job gave 21 of 21. One second half came back as 20 made-up events of 0.5 s, one a second, and lost its
three events. One event near the split, 16.9 to 19.9 s, came back as 15 to 17 s and 19 to 20 s. The halves job drew and encoded each half as a video of its own,
so the pictures differ in small details. That such details tip the model is a reading and was not tested. Three groups are at the mark's limit of 2 missed.

## packages/senselab/src/senselab/video/tasks/sample_frames/pyav_backend.py (#841)

Version 2: a regular frame may read before its instant by the shared chooser's tolerance, 0.1 ms or half a tick, where version 1
allowed 1 us. A frame between the two is now kept; version 1 kept the next frame.

## packages/senselab/src/senselab/audio/data/turn_taking.yaml

Every value is inherited from 1.x (`turn_taking_projection`) and unfitted: none was chosen from labelled dialogue. The
reasons below say what each value corresponds to; they are not evidence that it is the best one.

### backchannel_max_s

1.0 s, inherited and unfitted. Single backchannel tokens run about 0.2 to 0.7 s, so 1 s holds one or two of them.

### projection_window_s

0.5 s, inherited and unfitted. Five frames, inside the 0 to 0.6 s ahead that `p_now` covers.

### pause_offset_s

0.05 s, inherited and unfitted. Half a frame, to pass the tail of the last syllable.

### pause_read_s

0.2 s, inherited and unfitted. Two frames.

### min_pause_s

0.25 s, inherited and unfitted. `pause_offset_s` plus `pause_read_s`, so a pause holds its whole reading.

### shift_threshold

0.5, inherited and unfitted. The two speakers' shares of `p_now` sum to 1, so above 0.5 a speaker has the larger one.

### opportunity_threshold

0.5, inherited and unfitted. The midpoint of the sigmoid that gives `p_bc`; the model's calibration was not measured.

### opportunity_separation_s

1.0 s, inherited and unfitted. Longer than one backchannel token and shorter than a usual interpausal unit.

### response_early_s

0.5 s, inherited and unfitted. Allows a listener who anticipates the opportunity.

### response_late_s

1.0 s, inherited and unfitted. Allows a listener who reacts within a second.

## packages/senselab/src/senselab/signal/data/mask.yaml

### ramp_s

0.05 s, inherited from 1.x and unfitted. 1.x's specification of a speaker mask: a ramp of half a projection frame, long
enough that the edge of a span is not a click.

## packages/senselab/tests/audio/tasks/turn_taking/turn_taking_maai_backend_test.py

`SHARES_ATOL` 1e-3: MaAI divides each speaker's projected activity by their sum S plus 1e-5, so the two shares sum to 1
less about 1e-5 / S. The shortfall was 1.6e-5 at most over 250 frames of noise on one CPU. 1e-3 admits an S down to
0.01; it is a bound from that formula, not a fitted one. The real-weight test projects 250 frames (25 s) and the same
audio cut to 210 (21 s): both pass the 20 s context, so the cut is compared where frames have left it, and exactly,
because each frame is computed from the same past samples in the same order. Noise of amplitude 0.3 is inside full scale.
`RATE`, `FRAME` and `FRAME_NS` restate the model's 16 kHz and 100 ms. Other counts are the smallest that show the rule.

The passes at once: 1, 2 and 3 are every count there can be. The fake model's 9 and 8 ask for an error and an exit, and
are no sample of real audio. Nor are 7, 6 and 5, which ask for a result that cannot be read, an error in the worker's own
pass and a pass that never ends. The items of a fault test have the same length, so a result left over from one would fit
the next. 60 s bounds a process that would never end; nothing is judged by time.

## packages/senselab/src/senselab/audio/tasks/turn_taking/maai.py

How many passes run at once is not a setting: `PASSES` counts them (the projection, and the backchannels of each
speaker), and torch's own thread count bounds them, which is the process's CPUs or `OMP_NUM_THREADS`. Each pass then has
one thread, as in 1.x. More threads in a pass did not help: 16.4 s with four against 16.8 s with one, for 60 s of audio.

On a laptop CPU, for 60 s of audio and all three passes, the frames being equal in every case: one process 17.5 s, two
12.4 s, three 7.2 s. Three threads in one process took 10.0 s, held back by the interpreter lock. For 600 s with three
processes, 0.4 s of 70.8 s lay outside the slowest pass, and each process did all its work on one thread, with torch's
count at 1; on a Linux node too, one thread of each process used a full core and no other thread more than 1 % of one
(job 34679340). The times are design figures from a laptop in use; `benchmarks/turn_taking_speed.py` measures both versions on
one node.

Memory for 600 s of audio on a Linux node (ORCD job 34677254): the peak resident sizes of the worker, its two helpers
and multiprocessing's tracker sum to 1.9 GB. That is an upper bound: pages the processes share are counted in each, and
the peaks need not fall together. With one CPU there are no helpers.

An item that fails ends the helpers, so that no result of it is left for the next. The cost is that the next item with
helper passes starts them again and they load their models again. That time was not measured.

On a GPU the passes run in turn in the worker's process. The memory the pool counts as held does include a worker's
child processes (`nvidia-smi`, by process), but the device peak of a request, which batch sizes are fitted to, is read
from torch in the worker's process alone, so it would miss what helpers use. This costs time: for 600 s of audio on an H100 (ORCD
job 34677259, three runs each) the median was 101.4 s, against 62.5 s for the three processes of 1.x. 8 CPU cores of
other nodes took 76.8 s (job 34679340) and 97.2 s (34677254), so a CPU is the sensible device for now. #874 tracks it.

On the CPU the two versions take about the same time. Over ten runs each in turns (job 34679340) the medians were 79.6 s
for 1.x and 76.8 s for 2.x, which was faster in every pair. Three runs each on a busier node (34677254) gave 89.2 s and
97.2 s, with overlapping ranges. Both are one length of audio.

The worker reads the whole recording, and each helper process receives a copy, so memory grows with the length of the
recording. Only one length was measured, so the rate of growth is not known. Reading in bounded windows is #821.

The pinned checkpoints are the English ones trained only on MaAI's Online Conversation Dataset, by the package's
`readme/vap.md` (`en_kyoto`) and `readme/vap_bc.md` (`en`); the model cards name no language. The encoder's Libri-light
is English audiobooks. No other language was tried.

## benchmarks/turn_taking_speed.py

`--seconds` 600 is the length 1.x was timed on (`speed_10min.json` of its turn-taking spec: 73.7 s with three workers).
`--repeats` 3 is the fewest that give a median; the versions alternate, so a change in the node's load falls on both.
`WARM_S` 2 is a few frames, enough to load everything. The noise, at a tenth of full scale, does not clip.

## packages/senselab/tests/audio/tasks/turn_taking/turn_taking_parity_test.py

`DYADS` 2: two pairs of LibriSpeech test-clean speakers, the fewest that show the result is not one pair's; not a sample
to estimate accuracy from. On the CPU frames are compared exactly, because both versions run the same code on one
thread; on another device, to the run config's `value` threshold, never restated. Masked channels are
compared exactly, as both versions apply the same float32 mask. Rows of every table are compared in label, times and
all columns; 1.x's numbering of opportunities and backchannels is turned into 2.x's rows. Times and columns are compared within 1 ns of seconds, the
2.x time grid, except the columns of `MEANS`. Those are means over a window of frames, which 1.x takes in float32 and 2.x
in float64, so 2.x is the more exact. The float32 mean of n values that are not negative takes n operations, each off by
at most `UNIT_ROUNDOFF` 2^-24 relatively, so it is within n * 2^-24 of the exact mean: 3.0e-7 for the 5 frames of
`projection_window_s` and 1.2e-7 for the 2 of `pause_read_s`. With 1.x's rules run on 300 synthetic dyads the largest
differences were 1.6e-7 and 6.0e-8. A mean of such means, in `speakers` and `dyad`, has the same bound. The property that tests this draws values from 2^-7 to 1 and refuses an error of three
times the bound: 1.x's own rounding takes up to one, so three is outside whichever way it fell. Each dyad must hold at least one shift, pause, opportunity and backchannel, so that no table is compared empty. The
comparison's own test uses a bound of 1e-3 and an error of 5e-3, which only need to lie on either side of each other.

The dialogue (`benchmarks/turn_taking_golden_1x.py`): `GAPS_S` 0.6004, -0.3003 and 0.9007 give an overlap between two
gaps longer than `min_pause_s`; the odd ten-thousandths keep a turn from ending on a frame, where the two versions'
times round differently. `LISTENER_CUT_S` 0.5 is under `backchannel_max_s`, so the insertion is a backchannel.
`LISTENER_AT_S` 1.5003 puts it inside the other speaker's turn, off the frame grid. All are constructed, none is fitted.

## packages/senselab/tests/audio/tasks/turn_taking/turn_taking_events_test.py

`STEP_S` 0.1 is the model's frame. Expected values follow by hand from the constructed tracks and times. The peak
property runs at most 60 frames and separations of 1 to 8 frames: tracks several separations long, small enough to check
against a direct search. It draws many frames from 0.25, 0.75 and 1.0, so that ties and flat tops occur on both sides of
the 0.5 threshold. The 80 frames of alternating 0.1 and 0.9 hold 40 ties, more than the 16 that a sort may order by
insertion.

## packages/senselab/tests/signal/mask_by_label_test.py

`RATE` 1000 Hz makes a sample 1 ms, so spans read as sample indices; `RAMP_S` 0.01 is then `RAMP` 10 samples. `1e-6`
is several float32 steps at 1, for a mask computed in float32 and compared with one in float64. The property uses 200
samples, up to 8 spans and ramps up to 60 samples, so that spans overlap, touch both ends and share ramps.

`signal.mask_by_label` holds the whole series: its peak was 2.3 GB for one hour of audio with two labels, on a laptop.
Reading in bounded windows is #821.

## packages/senselab/src/senselab/audio/tasks/turn_taking/forms.py

The contract inputs, on the harness's 1 s of two turns whose boundary lies anywhere from 0.1 to 0.9 s. The projection
gives the holder 0.9 and the other 0.1, on either side of both 0.5 thresholds, so events are found. `units` starts a 300
ms pause, longer than `min_pause_s`, a tenth of the span plus half the first turn in: from 0.15 to 0.55 s, so it always
ends inside the span and still differs between items. The other speaker's unit at 20 to 80 ms lies inside the first turn
at its shortest, so there is a backchannel. All are constructed, none is fitted.

## benchmarks/word_masks.py (#1117)

ES2004a, IS1009a and TS3003a are the first scenario meeting of three series of the AMI corpus, one from each of its rooms, 7,118 words that overlap in time in 23 %. `LONGEST_S` 10 s and `PAUSE_S` 1.5 s of `stream` give segments of the length a recognizer gives; 30 s and 1 s of `turns` are a long turn and a pause within one. `EDGE_S` 0.2 s stands for a segment that starts a little early; `LEAST_S` keeps a segment from being shorter than its last word's start. `HEARD_S` 5 ms is half a step of the reference, whose times are in 10 ms; the mask is rounded to 1 ms, at `MASK_RATE`.

`benchmarks/qwen_aligner_times.py` gives the classes of "Words of no length of `qwen-aligner`". `REACH_S` is the `pad_s` of `speech_pii` and `MARGIN_S` the `MARGIN_SAMPLES` of `audio.align`.

## benchmarks/event_times.py and event_times.yaml (#883)

**The videos.** Perception Test, chosen by a rule before any answer of a tool existed, so that no video is picked for its answer: events of one kind, 2 to 8 of them, at least 0.5 s long and 1 s apart; 12 to 30 s of video; no
pretended or tried action, which the picture cannot tell from a real one; for each of ten kinds the six lowest video numbers. Upright videos are rare there (24), so their rule is looser, 0.3 s apart and up to 36 s, and takes the kind
with the most events. The start, middle and end of up to three events were compared with the picture in all of them; `video_1205` was left out, as the thing lifted is behind a box. "Turning on" is mostly heard. A model may have been trained on these videos, so the report has each split apart.
Two MEVA videos of one door stand for longer video. An event runs from the door's opening to the last person through it, from the annotated activities that lie within 1 s of each other. The annotated starts are before the door visibly moves, by up to about 1 s.

**The lengths.** `seconds` is frames over frame rate in the annotations, which is within 0.05 s of how long the pictures of the pinned files last, except in two: `video_1956` (28.1 s against 31.83 s) and `video_4604` (25.17 s against 25.78 s). The table has the file's length for these. In the pictures of both, the events are where the annotations say, and no further one is seen in the part they leave out.

**The score.** `TOLERANCE_S` is 1 s, the main measure of #883's plan. Chance is high in short videos: evenly spaced answers in the true number get 26 % of the landscape starts, so the share is given less that of as many evenly spaced answers. `PLACINGS` (60) places the first of them every sixtieth of
the space between two. Answers are not joined, as some events lie 1 s apart: joining cost the default model of `video.localize_events` 6 of its 49 starts. That model's results are in #883.

**The blind tools.** Evenly spaced answers are not the best guess without looking: events come early and few come at the end, so answers placed there score above 0. `BLIND` has two: one at 1.5 s, and one every 4 s from 1 s to 3 s before the end. They get 9 % and 12 % of the landscape starts less chance, and the default model of `video.localize_events` 18 %. So a score is read against the better of the two, on the same videos. Both were chosen after seeing where the events lie, so they are a hard baseline.

## packages/senselab/src/senselab/video/data/localize_events_glimmer.yaml

Every value is that of the sweep in the trial of #982 (added by #988): 24 public Perception Test videos, 59 events, one run, seed 0. The
trial found 36 starts within a second, with 65 answers of which 10 were made up, at 61 GPU seconds a minute of video.

The videos, in the trial's order: 90, 741, 109, 1674, 3992, 9286, 3664, 2716, 126, 754, 129, 2255, 5021, 10396, 3666, 3282,
134, 881, 174, 2265, 5866, 4235, 4173, 136 (`video_<n>`). One label each, in turn: showing, opening, putting on top,
lifting, covering, pouring, turning on, taking out; then again, leaving pouring out the third time, and showing once more.

What differs from the trial, on purpose:

- **Engine.** The trial ran a development build of SGLang with a JSON schema that the reply had to follow. This backend runs
  vLLM and checks the reply instead: a grammar can turn a confused reply into a valid one. The model still reads the schema
  in its prompt, as in the trial, since its chat template writes it there.
- **Picture marks.** vLLM writes a start and an end mark around each picture, as the model's own processor does; the trial's
  server left them out. That is 2 tokens a picture, 112 a window.
- **Edges.** 4 of the trial's 95 answers start 0.01 to 0.02 s before their window, as its first picture was on screen
  before the edge. A time counts as in the window up to the edge as the prompt writes it, to the hundredth; any other time
  outside makes the reply invalid. Clips here hold only frames in the window, so no picture's time is before the edge.
- **Pictures.** The trial sent JPEG pictures that fit 640x360 and took the frame on screen at each instant. This backend sends
  the frames as they are, scaled to a longer side of 640, and takes the baseline's frame, the first at or after each instant.
  Only the 4:3 video, 5866, becomes larger by this: 640x480 instead of 480x360, which is 170 more tokens a picture.

The 50 prompts were built on a CPU and counted against the trial's. 47 have 112 tokens more, the picture marks. One has also a
57th picture (305), and the 2 of video 5866 have the larger pictures (9 520). Picture times differ by at most 0.07 s.

### tests against the trial

The same 24 videos in 50 windows, with the settings above, on one H100. A start counts as found within 1 s.

**First test,** its rule fixed before the run: over seeds 0 and 1 the mean is 30 to 42 of 59 starts, precision at least
45 %, at most 16 answers made up, at most 2 of 50 windows failed in each run; not decided if the two differ by more than 6.

| seed | starts found | answers | precision | made up | windows failed | GPU s a minute of video |
|---|---|---|---|---|---|---|
| 0 | 39 | 64 | 61 % | 12 | 0 | 52 |
| 1 | 32 | 64 | 50 % | 14 | 0 | 55 |

Verdict: **not decided.** The runs differ by 7. All other limits are met.

**Second test,** its rule fixed on 2026-12-27 10:02 UTC, before its job was submitted: seeds 2 and 3 are added, with the same
settings and code. Over all four seeds the mean is 30 to 42 of 59 starts, the mean precision at least 45 %, the mean
number of made-up answers at most 16, and at most 2 of 50 windows failed in each run. The spread has no limit; the page
gives the lowest and the highest run. No further seeds follow.

| seed | starts found | answers | precision | made up | windows failed | GPU s a minute of video |
|---|---|---|---|---|---|---|
| 2 | 39 | 70 | 56 % | 19 | 0 | 54 |
| 3 | 36 | 68 | 53 % | 16 | 0 | 55 |

Verdict: **met.** Over the four seeds the mean is 36.5 starts (32 to 39), precision 55 % (50 to 61) and 15.25 made-up
answers (12 to 19), with no window failed. The made-up answers are close to their limit, and each run has more of them
than the trial's 10. What the model adds over guessing is precision more than starts. On the same videos,
less chance being the share of starts found less that of as many evenly spaced answers:

| tool | starts found | answers | precision | made up | less chance (95 %) |
|---|---|---|---|---|---|
| a guess every 4 s, without looking | 35 | 122 | 29 % | 64 | 14.2 (1.5 to 27.2) |
| default model, `localize_events` as packaged | 19 | 31 | 61 % | 3 | 19.7 (7.4 to 32.2) |
| default model, windows, rate and joining of `sweep_events` | 26 | 51 | 51 % | 6 | 24.2 (14.1 to 34.9) |
| `glimmer`, seed 0 | 39 | 64 | 61 % | 12 | 40.9 (28.4 to 52.3) |
| `glimmer`, seed 1 | 32 | 64 | 50 % | 14 | 29.5 (14.2 to 43.6) |
| `glimmer`, seed 2 | 39 | 70 | 56 % | 19 | 39.6 (25.9 to 52.3) |
| `glimmer`, seed 3 | 36 | 68 | 53 % | 16 | 34.5 (19.8 to 47.3) |

The default model's answers are those of #982's trial, one run each.

**From run to run.** 26 of the 59 starts were found in all four runs, 10 in three, 4 in two, 4 in one and 15 in none. The
made-up answers lie at 25 places (starts within 1 s): 9 came in all four runs, 3 in three, 3 in two and 10 in one. 12 of
the 24 videos got the same number of answers with starts within 1 s in all runs.

**Memory and the runtime.** The GPU memory is under `data/device_memory/localize_events_glimmer.yaml`. The worker's host
memory grew from 2.0 to 5.8 GB with 50 windows queued. `sweep_events` ran on one of the videos through the runtime on the
same card: 213 s with the model's load, both windows answered. It asked one window at a time: 142 s for the first, the
engine's start included, and 49 s for the second. At 14 s a window that is 210 GPU s a minute of video, from one window; the 52
to 55 s in the tables above are with 50 windows queued at once.

### request

- `long_side_px`, `reasoning_effort`, `temperature`, `top_p`, `top_k`, `seed`, `max_reply_tokens`: the trial's.
- `current_date`: the model's chat template writes the date of the day into every prompt, so a result could not be made again
  the next day. The value is the trial's day.
- `prompt`: the trial's wording, with the labels as `video.localize_events` takes them. The example's times are fixed shares of
  the window (5/28 and 3/7), which are the trial's 2.5 and 6 s in 14 s. `points` is new and not measured.
- `queued_at_once` 64: pictures wait in host memory, about 39 MB for 57 pictures of 640x360, so an hour of video queued
  whole would take 10 GB before the first answer. 64 are 2.5 GB, and enough to keep 12 requests running (`max_num_seqs`).
- A reply is read strictly: one JSON object with `events` alone, every item whole. The baseline's lenient reading would
  take "unreadable [] sorry" as no events, and would drop the second of two lists.

### sweep

The trial's windows of 14 s that tile, the last one ending at the video's end, at 4 pictures a second. `gap_s` 0: only answers
that touch or overlap are joined, as the trial did, since some events lie less than a second apart.

## packages/senselab/src/senselab/data/device_memory/localize_events_glimmer.yaml

### device_memory_bytes

75 139 MiB, 78 788 952 064 bytes: the card's used memory at its peak in the second test (75 137 MiB in the first), on an H100 of 81 559 MiB. The weights take
56.05 GiB and the KV cache 12.14 GiB. The engine takes a share of the card (`gpu_memory_utilization`), so less may be enough
for fewer requests at once; no smaller card was tried.

## packages/senselab/src/senselab/data/device_memory/judge_masking_glimmer.yaml

### device_memory_bytes

That of `localize_events_glimmer.yaml`: the same model in the same engine with the same share of the card. On an H100 of 81,559 MiB the task used at most 71,851 MiB, under the stated 75,139 MiB.

## packages/senselab/src/senselab/data/server_settings/judge_masking_glimmer.yaml

### settings

`max_model_len` 32768: the prompt of a transcript of 5,000 words has about 7,000 tokens, and a reply with its reasoning is given up to 16,384. `max_num_seqs` 1: the worker asks about one text at a time. `gpu_memory_utilization` 0.9 and the other keys are those of `localize_events_glimmer.yaml`, the same model in the same engine.

## packages/senselab/src/senselab/data/server_settings/judge_masking_vllm.yaml

### memory

The figures of `pii_spans_vllm.yaml`: the same model in the same vLLM. `kv_requests` is 1 where that file has 2, as a request here is twice as long: the server needs the same memory. Requests that do not fit together wait.

### settings

`max_model_len` 16384, twice that of `text.pii_spans`: a transcript of several thousand words is judged whole, so that a name is read with all that is said about it. It leaves 12,288 tokens for the prompt, about 9,000 words. A longer text is refused by the server, which counts the tokens. The other values are those of `pii_spans_vllm.yaml`.

## packages/senselab/src/senselab/data/server_settings/localize_events_glimmer.yaml

### settings

- `limit_mm_per_prompt`: 57 pictures. 14 s at 4 a second are 56; a clip is cut at whole frames, so it may last a little
  longer than its window and hold one more. The model takes no sound; video is sent as pictures.
- `max_model_len` 49152: the trial's prompts of 16:9 videos have about 17 500 tokens, and a 4:3 picture of 640x480 needs
  more than a 640x360 one; with 12 000 for the reply this leaves room for 57 pictures of any shape at 640.
- `max_num_seqs` 12: the trial's number of requests at once.
- The other keys: as derived for `localize_events_vllm.yaml`.

## packages/senselab/src/senselab/data/env_locks/inputs.yaml (vllm-glimmer, #988)

- `vllm` is the wheel vLLM's own index holds for commit `db427dc2d`. No release reads the model's `use_ij_pos_encoding`:
  0.36.0 loads the model and swaps height and width in every picture without an error, so the worker refuses such a build
  (`check_picture_order`). The first release that holds the commit takes the wheel's place.
- `max_cuda` 13.2: this vLLM pins torch 2.14.0, torchaudio 2.11.1 and torchvision 0.29.2, which only the `cu132` index holds
  together. The last two are one wheel for every Python 3 (`py3-none`), which the lock's index check takes as served.
- `excluded`: `humming-kernels` also requires `cuda-toolkit`, so the resolution on PyPI, whose torch is the `cu130` build, would
  write CUDA 13.0 libraries over the 13.2 ones that torch brings from its own index.

## packages/senselab/src/senselab/data/catalogue.yaml (Muse Glimmer 1.5, #988)

The model's license is Apache-2.0, and its README asks users to follow a use policy as well. A license record has no
place for such a policy (#758), so `source` names its file and commit.

## packages/senselab/src/senselab/signal/data/embedding_bands.yaml

### format

The version of the file's layout; not a chosen value.

### bands

Empty: no pair of similarities has been measured for a model senselab packages, so a call without `band` is refused. For the
default speaker model, SpeechBrain's 0.25 is the default argument of a generic pair-verification function; neither the
model's card nor its training configuration gives a threshold. 1.x used 0.25 for a pair and 0.45, 0.5 and 0.75 for
groups, none with a derivation. The face model's 0.363 is OpenCV's value for that model alone. An entry needs the
similarities within and between known people in that space, a centered space being one of its own.

## packages/senselab/src/senselab/words.py

`UNSPACED` lists the scripts whose words are not separated by spaces: Han, Hiragana, Katakana, Thai, Lao, Khmer, Myanmar and the Tai and Ahom scripts. The list is a statement about writing systems, not fitted. Where a word ends there takes a dictionary per language, and two recognizers cut differently, so a letter with its marks is the unit, as in the character error rate that these languages are scored with. Korean is written with spaces and is not in the list.

## packages/senselab/src/senselab/audio/tasks/word_consensus/consensus.py

### point_width_s

0: a word that a recognizer gave as one instant stays an instant. 1.x read it over 0.32 s, the median duration of the timed words of one recognizer on one dataset (`profiles/adult_clinical_speech/word_timing.yaml` on `alpha`), which says nothing of another recognizer or other speakers. It is a param so that a pipeline can give the width that fits its recognizers.

### The time of a word

The median of the recognizers' times, which with three or more leaves out one that is far off, and the middle of two. It is a convention and says nothing of who is right; every recognizer's own time is in `agreement`. Where medians run backward, neighbors are joined and take the median of all their times, starting from single words, until none decreases (the pool-adjacent-violators algorithm with medians, as in 1.x). With two speakers at once, written one after the other, this moves words far while the recognizers agree on them: of 30 words of one speaker and 30 of the other, both from 0 to 30 s, half move, by up to 14.5 s. `moved_s` tells it.

## packages/senselab/src/senselab/audio/tasks/word_consensus/alignment.py

`SUBSTITUTION` 4 and `GAP` 3 are the costs of NIST's `sclite`, which 1.x used too: two different words side by side cost less than one word added and one dropped, 4 against 6, so a disagreement is one word with two readings. They are summed over every pair of transcripts. Times never outweigh them. Between alignments of equal cost the one with the smallest sum of distances of starts and ends is taken, in steps that let every sum fit in an int64: 17 ns for three transcripts of 1,000 words, 17 µs for three of 10,000 and 0.2 ms for five.

1.x aligned every transcript with one of them, the reference, and joined what the others added there by its position. A word that two added was then one word only when both had it at the same position, and the result could depend on which was the reference. Here each transcript is aligned with all placed before it, and then each again with all others until none can be placed better. The alignment of three or more at the least cost of all takes a table as large as the product of all lengths, so it is not made. On 3,000 sets of three random sequences of 1 to 4 letters of 3, 58 (1.9 %) were not at the least cost. On 300 sets each of three kinds of sentences with random errors 5.3 %, 1.3 % and 0.7 % were not, and 26 %, 27 % and 10 % before the second step.

The transcripts are taken in the order of their words and times, not of the list, so the list's order decides only which of equally many readings is the word.

Differences from 1.x's `align_sources`, each on purpose:

- Words that several recognizers add at one place are matched by the word, as above. In 12 synthetic recordings (`tests/audio/tasks/word_consensus/data/word_consensus_1x.json`) all of two recognizers have the same words, shares, times and spreads as 1.x. Of three, those that differ are aligned at the same or a lower cost.
- A word made of many repetitions of one syllable votes like any other; 1.x left such a reading out of the choice.
- A word without a time has none; 1.x gave it a time of no length between its neighbors. A time of 0 to 0 is one.
- The spreads are missing, not 0, where fewer than two gave a time.
- The agreement of a single transcript is 1; 1.x gave none.
- `ice-cream` is two words, and a letter of an unspaced script is a word. What stands in brackets is read like any other word: a name can stand there, and nothing in the text tells it from `[UM]`. 1.x's list of bracketed sounds belongs to triage. `metrics.asr_agreement` does leave `[...]` and `<...>` out, as in 1.x.
- No recognizer is chosen for its times (`arbitrate_time`, `word_arbitration.py`): that is a rule of a pipeline, and `span` of the agreement has what it needs.

## packages/senselab/tests/audio/tasks/word_consensus/word_consensus_test.py

- **Golden cases** (`data/word_consensus_1x.json`, written by `benchmarks/word_consensus_golden_1x.py` in a 1.x checkout at `a7150058f4`): 12 recordings of random words (seed 754, the issue number), half with two recognizers and half with three. The vocabulary, pace, shift of the times and shares of words dropped, replaced and added are choices: few words, so that many repeat, and errors in about a quarter.
- **The properties** draw up to 4 transcripts of up to 6 words of 4: enough for repeated words, ties and times that contradict the order. The texts of the least-cost property have up to 9 letters of 3.
- **4,000 words** of the memory test: enough that a table of numbers (8 bytes a cell) or of bytes would not fit under one byte a cell, while its run takes less than two seconds.

## packages/senselab/src/senselab/signal/tasks/group_embeddings.py

`min_group_fraction` 0.05 and `max_clustered` 2000 are 1.x's defaults for faces (`cluster_identities`), inherited and not
fitted. The first drops tracks of false detections and, with them, a person who appears briefly, which the param's
description says. The second bounds the pairwise distances to 2 million, 16 MB; the time grows with its square.
`max_pairs` 100 is a stated bound on how much is read by hand: n groups have n(n - 1) / 2 pairs, so all pairs of 14 groups
are listed, and 2,000 groups of noise, with 2 million pairs, stay a small value. All are counted in `may_be_one_count`.

The text of a result has a line for 10 groups and 10 pairs at most (`LINES` in `kernel/embedding_groups.py`), a bound on what
is read at a glance and not fitted; the others are counted there and are all in the fields.

`lowest_similarity` is said because average linkage chains: a group can hold two members that are less alike than the lower
similarity. On the seven sets of the golden, with nothing left out and one value t for both similarities, 8 of 20 groups of
two or more held such a pair. With a band from t - 0.1 to t + 0.1, or 0.2 to each side, none of 20 and none of 21 did, while
one of them still held two of the made-up people. So the line is a sign, and that there is none says nothing.

Differences from 1.x's `cluster_identities`:

- With no more than `max_clustered` embeddings the clusters are the same (`tests/signal/data/embedding_groups_1x.json`). 1.x
  then labeled every member; here a member is `unsure` when another cluster is more like it, two are at least the upper
  similarity like it, its own is less like it than that, or no member of its cluster is clearly in it.
- With more, 1.x clustered an evenly spaced sample of the order given and compared the others with each cluster's
  normalized mean. Here the sample is evenly spaced over the embeddings sorted by value, and the others are compared by the
  mean similarity to the members, which is what average linkage cuts at. So the order given does not change the groups.
  The others join until none is at least the upper similarity like a group as it then is, so a reason agrees with the
  similarities given.
- A cluster that is left out for its size makes an embedding of another unsure only when it is nearer than its own. When
  each one that was alike enough counted, noise hid good rows: in 25 made-up families of 179 embeddings of 192 numbers,
  three in ten noisy, 19 had a label on average, against 132 now. It is no protection against a wrong merge.
- Ties of the linkage are broken in the sorted order too.
- Cosines are held to 9 decimals: below the precision of float32 components and above the rounding of float64 sums, so a
  similarity that equals a value of `band` is not under it by a last digit.

The contract sample of `band`, 0.4 and 0.6, is made up; so is the one of the docs example, which says so.

## scripts/data/robustness_records.yaml

What `scripts/record_robustness.py` tries every tool on, for the docs' "Runs on" page (#914).

### gpu_hours

A hard stop, not a budget to use. The first run of all tools, on an H100 on 2026-12-27, took 1.2 h, and the third, on 2026-12-28, whose records are in the repository, 1.4 h; all runs together 4.2 h. Before it the estimate was 3.5 h, and 7 h if every tool that was not measured took twice as long; the stop stays there. The estimated minutes per tool, with both passes over the recordings, loading and starting included:

- Measured with the script: `audio.speech_to_text` with Whisper turbo 8.0, `text.pii_spans` on vLLM 5.2.
- From one pass as the maker of another tool's input, times 3.3 (the two tools above took 3.5 and 3.1 times their one pass): Qwen3-ASR 4.3, the pyannote diarizer 3.4, Sortformer 3.8, the ECAPA embeddings 2.5, the AST classifier 1.9, the sentiment classifier 1.
- From one earlier call on 4 to 6 short items, times 12 for a model in the worker and 5 for a server or a large model that is mostly loading (Whisper turbo took 12 times such a call, `text.pii_spans` 2 times): Canary-Qwen 22, `video.describe_scene` 12 and 9, `video.facial_affect` 11, `video.localize_events` on vLLM 9, `text.dialogue_acts` 8, brouhaha 8, CrisperWhisper 6.5, the three aligners 2 to 3 each, the emotion classifier, the wav2vec2 embeddings and the smaller V-JEPA 2 each, SepFormer 1.5.
- From the 49 s a window in the derivation of its settings: `video.localize_events` on `glimmer` 25.
- Without a measurement, by likeness: `text.pii_spans` in the worker 10, the Pasketti recognizer 4.5, the Whisper embeddings and the larger V-JEPA 4 each, `video.standardize` on `nvenc` 3.
- Beside the tools: making the inputs 15, and building the envs that are not there yet about 15.

### tool_s

A worker takes no work when its Slurm job has less time left than one call may take, 900 s. Nothing that is answered then is kept, and no tool is started that could run into it: one is started only when this many seconds are left before that. The slowest tool is estimated at 25 minutes and making all inputs took 11; 45 minutes is nearly twice the first.

### heartbeat_s

A run that is killed loses at most this much of its time from the count, and runs beside each other pass the stop by at most this much each. 30 s of a run that takes minutes is under a tenth, and one small file per 30 s is nothing to a shared disk.

### unstated_licenses

A model whose authors state no license may not be used, so it is not run. A license for research alone, or with conditions, is stated and allows this test.

### for_children

The card of the children's recordings asks every user not to try to find out who a speaker is. A tool may therefore have them only when its task, and the task of every tool that makes one of its inputs, is named here: tasks about sounds, words and signals. The list is of what is allowed, so that a new task is given none by default.

### not_for_children

The other tasks tried on sound: those that tell speakers apart, take or give an embedding of a voice, or read the turns of a diarizer. It decides nothing. It is there so that a test fails for a new task until somebody has put it in one of the lists.

### not_tried

`signal.detect_peaks` reads channels of type `ecg` or `accel`. Every recording here is sound, video, or text, so it would
refuse each one, which says nothing about it.

### params

The `on_level` of `signal.activity` in the example of the task, 12, is in dB over a floor; the level given here is in dB of full scale, at most 0, so with 12 no recording could give a span. -20 is 20 dB below the largest value, above the noise of most recordings and below a voice.

nvenc encodes only the smaller copy that is thrown away after use, `transient`; the example of the task asks for `archival`. The windows of `signal.synchronize` are 30 s in the example and it needs two in a recording; the generated recordings last 5 s, so they are 1 s, with a lag of a tenth of that.

`signal.select_rows` and `signal.select_embeddings` need a rule, and no param of theirs is required alone, so a label is given: `SPEAKER_00`, the first that the default diarizer gives, and `spk0`, one of the made-up rows.

### memory_faults

The names the pool, PyTorch and vLLM give a lack of memory. A tool on a GPU that ends with one was too large for that GPU, which is no error in it.

### notes

A tool with params of its own, or with one recording for two inputs, is not tried as the others are, so the page says how and what follows from it. The aligners get a transcript of sounds without words (#1026): in the first run MMS refused seven of them, as Whisper had written no letter it knows. `video.localize_events` looks for what its example names, which none of the generated videos shows, so an empty answer is the right one and shows nothing.

### recordings

Beside the generated ones, one real recording for each condition that a recipe imitates worst: a far microphone in a room with several people (AMI), speech in loud noise and on a radio channel (Apollo 8), children, people seen from afar and from the side (AMI's corner camera), a face near the camera with sound, and a scene with nobody in it. The frames of each video were looked at before it was described. All licenses allow the use and are in the manifests. Children's recordings are kept more strictly than their license asks: only the status leaves the machine that ran them (`status_only`). Three clips are enough to see whether a tool runs. A sentence of LibriSpeech, 3.5 s, is the one short recording of clear adult speech: without it two of the three aligners refused everything, as the generated sounds have no words and the other speech is longer than they take or in Icelandic. The texts are written for this: the lengths (0, 1, 9 and 20 000 words) go from nothing to more than any model here reads at once, and the invented person holds each kind of identifier once.

### producers

The default backend and model of a task makes the inputs of the others, as it would in a pipeline; a video is cut into windows by a backend of its own. A metric compares two outputs, so the second is of another model, of another output of the same tool or, for a series, of the series filtered. One embedding, of `clean`, is the second of a pair, so that recordings are compared with a proper one; a tool that takes a list of embeddings gets both. The tools that read a measured track refuse sound, so they get its `level`, with the settings of the example of `signal.background_level`.

### types

What a pipeline would most often give: words of a transcript, turns of a diarization, sentiment of a text.

### ports

Where a type alone would give an input that makes no sense, such as speaker turns for a tool that reads sound scores. A key can name one backend of the task, as `signal.crop--pyav.spans`. Series are cut by plain windows and not by turns, so that these tools run where a diarizer finds nobody. `made`, the values of the contract tests, is for inputs that no tool gives: scored trials, events, turns with a measurement of each, a series in units that can be converted, a recording of one irregular group, measurements with more than one row, and one result for each of several pieces of a recording. A run of all tools on a CPU showed which of them refuse every recording, or give nothing, for want of these. `signal.synchronize` is given one series twice, as a filtered one hardly correlates with it; it still refuses most recordings, since a voice is too periodic for one best lag.

## packages/senselab/src/senselab/data/catalogue.yaml (#868)

The Libri-light CPC encoder has an entry of its own. Until now its missing license was joined to the records of both MaAI
models as `MIT AND LicenseRef-none-stated`, because no other record told of the encoder. A backend now declares its
companions, so each license stands with the weights it is of: the two MaAI models are MIT by their cards, and the encoder is
`LicenseRef-none-stated`. The libri-light README says "The Libri-light code is released under the MIT license" and says
nothing of the weights (read 2026-12-27).

The encoder is a file on a web server, not on the hub, so its id is the URL and its revision the sha256 of the file.
`Catalogue.sources`, from which a profile's default `model_sources` comes, holds the host of each such URL beside the hub
organizations, so the default profile accepts what is packaged and a stricter one can refuse the host.

FCPE's weights are in the `torchfcpe` wheel that the `praat` env installs, so the id is the package, its version and the path
in it, and the revision is the sha256 of the file. The wheel and the repository (https://github.com/CNChTu/FCPE, read
2026-12-27) are MIT, and the repository holds the same file. Its README says of the bundled model only that it is "another
model which released earlier", and names no training data. The weights of the paper (https://arxiv.org/abs/2509.15140,
https://huggingface.co/ChiTu/FCPE, CC BY-NC-SA 4.0) are a later model, trained on speech and singing made again from M4Singer
(CC BY-NC-SA 4.0) and VCTK (CC BY 4.0). Whether the bundled model saw the same sets is not known.

nagisa's model is in the `nagisa` wheel that the `qwen-asr` env installs, and has the same kind of id. The wheel and the
repository (https://github.com/taishi-i/nagisa, read 2026-12-27) are MIT. The README tells how to train a model of one's own
and names no training data for this one.

The Haar cascade `haarcascade_frontalface_default.xml` is in the `opencv-python-headless` wheel of the `opencv` env. It is a
trained detector, "Stump-based 24x24 discrete(?) adaboost frontal face detector. Created by Rainer Lienhart", and decides in
`video.tiles` what counts as a face. The wheel is Apache-2.0, but the file has a license of its own at its head, the "Intel
License Agreement For Open Source Computer Vision Library" (read 2026-12-27): use and redistribution with the notice kept, and
no endorsement in Intel's name. SPDX has no id for this text, so it is `LicenseRef-Intel-OpenCV`. The head names no training
data.

## The license gate (#758)

The owner's rule of 2026-12-27: refuse what is non-commercial and what is unknown, and let the user allow it. senselab
still ships all of them.

- **Class.** `license_class` reads the license record: `non-commercial` when it forbids commercial use, `unknown` when there
  is no record, or when commercial use cannot be told from it. There is no list by hand.
- **Training data** refuses no model (#1371, the next section).
- **Environments.** Only `non-commercial` counts: a package that forbids commercial use is a tool the user would not expect,
  and today that is openSMILE alone. NVIDIA's runtime libraries have terms that cannot be told from an id; refusing
  `unknown` there would refuse every GPU environment.
- **`accept`** is one set of names and classes, so that one line allows a model, a class or all. It is not part of the rule
  that a run's policy is never loosened (`laxer_than`): a user who allows one model and later its whole class plans the same
  run, and must not be refused for it. Each result records what was accepted for it instead.
- **Stored results.** The check is before the lookup, so a result made with a refused model is served only when the model is
  allowed now. There is no other mechanism.
- **Keys.** The policy, the class and the training data are in no key and no plan hash.

## What a model was trained on (#1371)

The owner's rule of 2027-01-01: a model is refused only for the terms of its weights; what is known of its training data
is always shown. Until then a model was also refused when its publisher named training data with non-commercial terms. That
struck those who name their data: SepFormer was refused and FRCRN called the open choice, though its authors name WHAM! too.

Every term below was read at its source on 2027-01-02. A data set whose terms were not read is never called restricted.

- **Restricted** is a data set whose own terms do not allow every use: non-commercial, research only, or by permission.
- **"For research" beside an open license is open.** The page of VoxCeleb offers it "for research purposes" under CC BY 4.0;
  that license allows any use and its older page said "commercial/research purposes". The entry has the wording in its note.
- **"Research and education only" is restricted,** without the word non-commercial: CASIA-WebFace, AffectNet, and the
  Emotion set. So are ImageNet and Objects365, which say non-commercial and academic.
- **A backbone counts.** AST started from a model trained on ImageNet, and V-JEPA 2's classifier was trained on
  Something-Something v2. A backbone whose data nobody names is told in the note.
- **Something-Something v2** was free for academic research, with a commercial license on request. Its page is gone; an
  archive copy is linked. MS-Celeb-1M, withdrawn, is linked in the same way.
- **LDC.** Nonmembers and nonprofit members may use its corpora for noncommercial work only; for-profit members may use them
  commercially. NVIDIA does not say which it is, so its models are `restricted` with that note. Authors who state that they
  hold a commercial license for a corpus make it not restricted for their model, and the entry says so: spaCy's `meta.json`
  says this of OntoNotes 5.
- **Labels and recordings.** AudioSet, AVA, and Open Images are open by the license of their labels; the note says that the
  sound or the pictures belong to others.
- **Unknown** is also a card that tells hours or kinds of data and names no set.

Four pages could not be fetched directly and were read in the copies of web.archive.org: the licensing page of LDC, the
download page of ImageNet, ISEAR's, and Something-Something's.

A plan says it once, in one line of the log and of `explain()`, and no step repeats it.

## Companion models of a backend (#868)

`companions` of a backend is the one place that holds a companion's commit. The worker got it from a constant of its own
before, and only a test held that constant to the catalogue, so nothing outside the worker knew of the model.

nagisa's model splits Japanese text into words, so another one gives other words to place. The `qwen_asr` library imports the
package at its start, and the package loads the model then, for every language. So it is a companion of `qwen-aligner` and of
`qwen-asr` with no `when`, and all keys of the two backends moved (2026-12-27). The two workers check the file's sha256 before
that import. The dictionary beside it, `nagisa_v001.dict`, and the library's Korean word list, `korean_dict_jieba.dict`, are
data of the packages, whose versions the env's lock fixes.

A companion may be a hub repo, a file at a URL or a file of an installed package. FCPE, nagisa and OpenCV's cascade are of the last kind. A backend of a task
with no model may have companions too. A test holds the version in the reference to the env's lock.

`when` names params because a result must not name a model that did not run: Qwen's aligner is not run with
`timestamps: none`. The worker gets every companion all the same, because one loaded worker serves calls with different
params. MaAI's backchannel model has no `when`: its worker loads the file for every call, and what is loaded is declared.

The companions of a call are in its key (`CallIdentity.companion_models`, by role), so another commit of a companion makes
another key. They are left out of the digest when there are none, so a backend without companions keeps its keys. Those that
moved with this change are of `qwen-asr` (calls that ask for word or segment times), `canary-qwen`, `praat`, `maai` and
`pyfeat`; a result one of them stored before is computed again. The alternative was to have the record of code versions
(`code_versions.json`) ask for a new backend version. It binds only who edits this repository, and a key binds every store.

The companions are also in the execution context of a result (since `execution-context@4.1`) and in a placement
(`placement@4.1`), and not in the context's fingerprint. A record made before holds None there, which the lineage says as
"companion models not recorded"; an empty one says that there were none.

A plan whose placement names other companions than its backend now loads does not run (`placement_of_record`). The backend's
version need not have changed, and the results would name a model that the plan's own record and its licenses lack. Planned
again over the same store, it computes only what moved.

`packages/senselab/tests/companion_models_test.py` refuses a commit, a digest or a URL of weights written in a worker's
source, and a repo or revision given to a library's loader other than from init. It reads the sources each env gets and what
a host worker imports of senselab. It does not see a name built at run time, or a file a library opens by itself.
`scripts/check_offline_models.py` does: it runs each backend online and offline with a new home directory whose caches hold
only its declared models, and traces the files that are opened. The online run is there because a library may try to fetch a
file and go on without it: offline that leaves nothing behind. The home itself is new because a launched worker is given
`HOME` and not the variables that name a library's cache, so a cache set by `TORCH_HOME` alone stayed in the old home, where
an earlier run had already put the file.

A weights file that the offline run makes too is no fetch: it was unpacked or converted from a declared model, as NeMo does
with its `.nemo` archives. Such files are matched by name, so an online fetch of the same name would pass; the report says
so.

Weights are not always known by their suffix: spaCy keeps them in files named `model`. So the check also lists each other
file of `LARGE_BYTES` (100 kB) or more that is no code, library, font, certificate or package metadata. The smallest file of
trained weights found in the packages at hand is 147 kB, `au_to_mesh_pls_v4.npz` of py-feat, which the `pyfeat` backend does
not open (2026-12-27). The list fails nothing, as packages also hold large data that no network was trained into. A smaller
file with an unknown suffix is not seen.

`READ` holds the files that a person read, by sha256, with what each is, so a run lists only files that are new or that
another version changed. One that is a model must be declared, whatever its suffix: the run of 2026-12-27 over all CPU
backends listed OpenCV's cascade as a large file only. The others of that run are nagisa's dictionary and the Korean word list
of `qwen_asr`, and two tables of language codes that openSMILE's package brings. The GPU run added pycountry's language
codes and Triton's `libdevice.10.bc`, NVIDIA's math functions as LLVM bitcode, both from the vLLM server envs.
scikit-image's two `_decompositions.npy` are the structuring elements of its morphology functions.

vLLM compiles each model at its start and keeps the code in `.cache/vllm/torch_compile_cache` of the home directory, 822
large files in that run. `COMPILED` leaves these out of the list. A file there with a suffix of weights is still reported.

The check sees files. It does not see weights that are compiled into a library or written as numbers in its code. By the names
of the packages in the env locks no backend has such a model (2026-12-27); the libraries' code was not searched.

One example runs for each model, and one more for each companion that the example does not turn on; what other params load
is not covered, and the report says so. What the report lists as `large` or `made` does not fail the run, so a person must
read it. `video.localize_events` on `glimmer` passed on 2026-12-27 (job 34812117): 12 minutes, no large
undeclared file and nothing to read.

## packages/senselab-core/src/senselab_core/runtime/execution/providers.py (#1001)

A pool worker in a process of its own had no registered digest for an accepted `Absent`, so the check of a job's inputs
gave another digest than the submission and failed every such job. A load registers the digests now. The keys are made
at submission and do not change. The tests before ran the pool in the submitting process, which had the digests.

## packages/senselab-core/src/senselab_core/runtime/data/absent_causes.yaml (rows of embeddings)

A row of `EmbeddingRows` without an embedding has one of the `content` causes, so that a cause has one name whether a whole
value or one row is missing. A cause of `environment` is refused there: the matrix is stored and reused, and such an absence
never is. Two causes are new. `no-face`: the picture was read and holds no face. `too-small`: what was found has too few
pixels for the model. A picture that could not be read is `unreadable`, and a turn under the model's shortest input
`too-short`, which were there. `invalid-vector`: the model gave a vector without a length or with a component that is no
number, though what was found was not too small.

## packages/senselab-core/src/senselab_core/runtime/data/comparison.yaml (rows of embeddings)

`embedding-rows@1` compares its `vectors` within `embedding`, as the `vector` of `embedding@1`, and `missing` and `space`
exactly. It holds content when a vector has a number. `source`, `row` and `absent_source` of `embedding-groups@2` are places and are exact, as is `absent_cause`.

## packages/senselab/src/senselab/audio/tasks/speech_to_text/token_confidence.py (#1028)

`drop_encoder_attentions`: transformers has one flag, `output_attentions`, for the decoder's cross-attentions, from which
word times are read, and for the encoder's own, which nothing reads. `generate` forces it on for word times and keeps the
encoder's of each pass: 32 layers of 20 heads over 1500 x 1500 positions, 5.36 GiB in float32 and half that in float16 for
one recording. A forward pre-hook, torch's public API, asks the encoder for none.

Peak memory with the encoder's attentions and without: of the worker on a CPU in float32, and as torch allocated it on an
L40S in float16:

| Device | Backend | Input | with | without |
|---|---|---|---|---|
| CPU | `transformers` | one recording of speech, 32 to 103 s | 14.8 to 15.1 GiB | 4.2 to 4.3 GiB |
| CPU | `transformers` | three recordings in one call | 32.2 GiB | 5.3 GiB |
| CPU | `crisperwhisper`, `transformers` engine | one recording of 32 to 52 s | 14.7 to 14.8 GiB | 4.2 GiB |
| GPU | `transformers` | one recording of 24 to 103 s | 4.3 to 4.4 GiB | 1.7 GiB |
| GPU | `transformers` | three recordings in one call | 10.0 GiB | 2.1 GiB |
| GPU | `crisperwhisper`, `transformers` engine | one recording of 24 to 103 s | 4.3 to 4.5 GiB | 1.7 to 1.8 GiB |

The wire forms (text, words, times, confidences) were identical in every pair. On the CPU:
eight inputs for `transformers`, among them French, Japanese, silence and the call of three, and four for
`crisperwhisper`. On the GPU: ten and nine. transformers was
5.22.1 for `transformers` and 5.18.0 for `crisperwhisper` on the CPU, and 5.16.1 for both on the GPU.

This is a workaround for transformers. huggingface/transformers#51058, open on 2026-12-27, drops the encoder's attentions
only when the caller did not ask for `output_attentions`. So it replaces the hook for the `transformers` backend alone,
once the oldest supported release has it: the `transformers` case of
`test_word_times_are_made_without_the_encoders_attentions` then fails. CrisperWhisper 2.0.1 asks for `output_attentions`
itself, and keeps the hook until its library no longer does or asks for the cross-attentions alone.

`cut_repeats`, `decode_again` (#923): what CrisperWhisper 2.0.1 and qwen-asr 0.0.6 do to the model's text, on by default.

- CrisperWhisper decodes a window to its end or to `max_new_tokens`, and then looks for a piece that stands many times on end
  (`hallucination.find_token_loop`): 8, 8, 4, 3, or 3 copies of 1, 2, 3, 4, or 5 tokens (`DEFAULT_REPAIR_THRESHOLDS`). It cuts it to one copy, bans
  its first token for one step, and decodes the rest of the window anew, at most 3 times a window. senselab lets it do so only in a
  window that stopped at `max_new_tokens` without the token that ends a text, and from `copies_to_cut` copies on, of a piece of up to
  `max_new_tokens / copies_to_cut` tokens. As the library looks after the decode, the condition costs no time. The copies are counted in
  the first text of the window against the last.
- It decodes a window again in two cases, which `decode_again` turns off together (`temperature_fallback`, `early_eot_recovery`): under 0.5
  words per second of at least 5 s of speech, when the model's other mode finds at least 8 words and twice as many; and a stop with
  probability under 0.7 that leaves 2 s of speech (4 s when another window follows). A window counts when its text was replaced, not when a
  second decode was made and dropped. A replaced text has no repeats cut, so its count of them is 0.
- Qwen cuts a piece of 1 to 20 characters that stands 20 times or more on end (`inference.utils.detect_and_fix_repetitions`). `REPEATED` finds the
  same pieces in the text before the cut, and a piece still whole in the text after it is not counted. On 20 000 made-up texts of
  repeated syllables, run through the library's function, the characters counted were those it removed, in each one. A long run of spaces
  next to a repeated piece can be counted as one copy fewer.
- The time of a change by CrisperWhisper is its window of 30 s. That of Qwen, which has no windows, is from the end of the word before
  to the start of the word after, as the aligner placed them; all the audio when no times were asked for.
- No unit of a count is a word: a token can be a part of one.
- Measured with Qwen on one recorded voice, a piece of it said on end: 0.9 s said 30 times gave 2 copies with the cut, and 23 without;
  0.3 s and a pause was not cut at 6 or 12 times, and reached 512 tokens at 30.
- Whisper's guard against words in silence is not here: the decoding of `transformers` changes with #1182.

`loses_the_end`, `crisperwhisper._cut_off` (#918): a transcript that lost text at `max_new_tokens` is a content fault, unless the
caller sets `accept_cut_off`.
Whether a stop at the limit loses text depends on what decodes the rest of the window:

- Whisper in transformers, without timestamps: one decode per window, so no end token means a lost end. The end token is
  read from the raw `sequences`; the plain output leaves it out.
- Whisper in transformers, with segment or word timestamps: it decodes again from the last pair of adjacent timestamps and
  loses nothing. Without such a pair, or with a single timestamp last, it takes the window as done and the rest is lost.
- CrisperWhisper 2.0.1, both engines: the next window starts at a fixed time, so a window of `max_new_tokens` ids
  without the end token lost its end. Ids below the limit with no end token are whole: the sampled decode of the
  library's fallback leaves the end token out.

Measured on 2026-12-28 on an H100 (jobs 34942529, 34947061 and 34952670), transformers 5.16.1, whose decoding with timestamps
differs from the pinned 5.22.1 in form only: 30 YODAS2 recordings of 1.5 to 8 minutes, the first of its English, Hindi and
Telugu parts (the speech in them is not always in that language), FLEURS test (60 English, 24 Hindi and 24 Telugu
utterances, the language given) and three AMI recordings. Ten YODAS2 recordings with under ten words a window are left out.
Whisper large-v3 turbo, tokens per decode at a limit of 444, and windows that lost their end at 128 and at 444:

| Windows | none: median, largest that ended | lost at 128, 444 | word: median, largest that ended | lost at 128, 444 |
|---|---|---|---|---|
| FLEURS English, 60 | 25, 47 | 0, 0 | 27, 55 | 0, 0 |
| FLEURS Hindi, 24 | 133, 220 | 13, 0 | 136, 222 | 9, 0 |
| FLEURS Telugu, 24 | 230, 407 | 20, 2 | 244, 430 | 21, 4 |
| YODAS2 English, 90 | 58, 128 | 0, 0 | 37, 134 | 3, 1 |
| YODAS2 Hindi, 79 | 240, 425 | 59, 8 | 190, 428 | 55, 18 |
| YODAS2 Telugu, 95 | 59, 291 | 20, 12 | 49, 405 | 17, 12 |
| AMI, 169 | 31, 120 | 1, 1 | 20, 159 | 3, 2 |

With segment timestamps the lost windows differ from those with words by two at most in each cell. The rule held: the
recordings accepted at 128 have as many words as at 444 (6,340 and 6,340 without timestamps, 6,570 and 6,556 with segments,
5,166 and 5,179 with words, a run of one phrase counted once). Of 26 windows without timestamps that were cut off at 444, 22 repeat one phrase to the limit and
four are speech, in Hindi and Telugu.

CrisperWhisper 2.0 turbo at 256 and 380 tokens, the same recordings: 67 windows of 468 lost their end at 256 with `ct2` and 75 of
478 with `transformers`. The recordings accepted at 256 have 7,617 words there and 7,604 at 380 with `ct2`, and 7,040 at both
with `transformers`.

`max_new_tokens`: Whisper has 448 positions for the prompt and the new tokens. The prompt of `transformers` has 4 tokens without
timestamps and 3 with, so its default and its largest value are 444: a lower one only cuts off speech. The prompt of
`crisperwhisper` has 9 in the first window, so nothing above 439 can work, and it grows with the words of the window before,
to 157 in windows that were decoded. Its default stays 256: 380 cuts off nearly as many windows, and fails on 9 recordings with
`ct2` and 10 with `transformers`, where 256 fails on 3 and 2 (#1061).

Time on four recordings, 20 minutes in all, that reach the limit, with `transformers` in batches of 16 windows, at 128 and at
444: without timestamps 5 and 9 s, with segments 10 and 21 s, with words 20 and 48 s; the peak memory is 4.6 GiB, and 8.8 GiB with
words at 444. The model ran with eager attention there, as it does after a first call with word timestamps.

`_attention_without_cudnn`: PyTorch gives cuDNN's attention the lengths a decode grows through, and cuDNN compiles for each new
length and batch size. One run without timestamps at 444 took 973 s for that reason, where 128 took 29 s after it. Seconds for a
recording whose lengths are new to the process (GPU jobs 34954637, 34955331, 34955574 and 34955697, H100):

| torch, cuDNN | with cuDNN, new lengths | with cuDNN, again | without cuDNN, new lengths |
|---|---|---|---|
| 2.11.0, 9.19 | 67 to 80 | 1.4 | 1.5 |
| 2.15.0, 9.26 (the lock) | 10 to 12 | 1.4 | 1.4 |

With the lock's versions two of three recordings got the same words with and without it, and the third 99% of them. The same
model and recordings then ran with this code, transformers 5.22.1: 1.1 to 1.7 s without timestamps, new lengths included.

## packages/senselab/src/senselab/audio/data/segment_times.yaml

When the times of a transcript's segments cannot be right, told without a reference, so that a fault as #1182 is not silent
again. The values were chosen on the six recordings under `speech_to_text_pieces.yaml` below, so what they find elsewhere is
not known. Before: the segments of the default recognizer with the fault. After: without it.

| | before | after |
|---|---|---|
| segments | 363 | 1,563 |
| with a word more than 1 s outside | 72 | 89 |
| above 30 letters a second | 33, 27 of them among the 72 | 1, not among the 89 |
| seconds outside every segment for more than 5 s and loud | 1,078, 795 of them speech | 59, 12 of them speech |
| speech outside every segment, in all | 892 s | 108 s |

Each of the six recordings before had such a stretch. A segment that is long enough for its text can still have a wrong time.

### most_letters_per_s

30, letters and digits: 99 % of the segments after had at most 17 to 27 in each recording, and the second most in any was 28.6. At 20
it was 58 segments, 5 of them wrong. Scripts that write a syllable or a word with one character have fewer a second, so there
it finds less.

### longest_gap_s

5: at 2 s there were 153 s after, at 10 s 756 s of speech before.

### least_loud_share

0.2 of the 0.1 s frames at least as loud as the median of what is in segments: at 0.5 it was 531 s of speech before, and 10 s
after. With the 25th percentile in place of the median it was 279 s after.

### frame_s

0.1: shorter than a syllable, longer than a period of the voice.

## packages/senselab/src/senselab/audio/data/speech_to_text_pieces.yaml

Whisper hears 30 s at once. The transformers pipeline can cut a longer recording into windows that overlap by 10 s and join
their texts, but it joins them wrongly (#1182), so the backend cuts it into pieces that do not overlap. The last two pieces
are of like length, so that no piece is too short to hold a sentence.

Measured with `openai/whisper-large-v3-turbo` on three AMI meetings (ES2004a, IS1009a, and TS3003a; each with the table
microphone and with the mean of the headsets; 6 recordings, 1.9 h) against the word times of the corpus, which do not come from
Whisper (jobs 35100365 and 35135560). `outside`: the share of matched words more than 1, 3, and 10 s outside their segment,
the mean of the recordings.

| | outside, > 1 s | > 3 s | > 10 s | word error rate | time |
|---|---|---|---|---|---|
| windows with overlap (before) | 14.5 % | 12.4 % | 10.0 % | 31.1 % | 57 s |
| windows without overlap, joined by the library | 6.4 % | 2.5 % | 0.1 % | 30.0 % | 48 s |
| one decode of the whole recording, times from the pipeline | 9.5 % | 3.3 % | 0.1 % | 29.2 % | 59 s |
| the same decode, times from `generate` | 1.3 % | 0.1 % | 0.0 % | 29.2 % | 59 s |
| pieces of 30 s | 2.7 % | 0.7 % | 0.1 % | 29.8 % | 65 s |
| **pieces, `cut_within_s` 5** | 1.3 % | 0.1 % | 0.0 % | 28.9 % | 13 s |
| pieces, `cut_within_s` 10 | 1.1 % | 0.1 % | 0.1 % | 28.9 % | 22 s |
| pieces, `cut_within_s` 15 | 1.3 % | 0.3 % | 0.1 % | 29.0 % | 23 s |

The times are of one run each on a shared node with an H100, 24 pieces at once, so upper bounds. One decode of the whole
recording was not taken: it cannot hear recordings of different length in one batch, it names one language, from the first
30 s, and it wrote French after English in English.

Another kind of recording: four HCRC Map Task dialogues (two people, one task; q1ec1, q2ec1, q3ec1, and q4ec1; the mixed channel;
1,389 s, 3,413 words), the same model, before and after (job 35158985):

| | outside, > 1 s | > 3 s | > 10 s | word error rate |
|---|---|---|---|---|
| windows with overlap (before) | 28.3 % | 26.1 % | 21.7 % | 18.1 % |
| **pieces, `cut_within_s` 5** | 0.1 % | 0.0 % | 0.0 % | 15.4 % |

Before, three of the four had 7.6 %, 43.7 %, and 61.7 % of their words more than 1 s outside, and the fourth 0.1 %.

### cut_within_s

5.0: chosen; 10 and 15 were measured beside it and are no better. More gives shorter pieces, so less context and more
decodes. 0 cuts every 30 s. In these meetings, where four people talk over each other, the quietest place is no safe place:
115 of 245 cuts were inside a word of someone, as were 108 of 222 cuts every 30 s. Of the words within 2 s of a cut 71.8 % were
found, elsewhere 72.7 %.

### quiet_s

0.2: chosen, not fitted. It is longer than the closure of a stop inside a word (about 0.1 s) and shorter than most pauses
between phrases, so that with one speaker who pauses the quietest 0.2 s are in the pause.

## packages/senselab/src/senselab/audio/data/speech_to_text.yaml

How the language of a recording is detected when the call names none (#919). `heard_language.window_starts` gives the windows
of `crisperwhisper`: 30 s every 20 s, with 5 s of context on each side. `transformers` had the same windows when this was
measured; since #1182 it detects a language in each of its pieces, which do not overlap. A recording gets the label of its
likeliest language, the one with the greatest sum of squared probabilities, when a window has it at `min_language_probability` or more and no window has another
at that. Otherwise it is `und`. A wrong label is worse than none: an aligner given it places the words wrongly and says
nothing, and one given `und` refuses the recording and says what to set.

Squared, because one French window at 0.99 with three quiet ones heard as English at 0.35 is otherwise decoded in English,
while five English windows at 0.7 still outweigh one Welsh at 0.81. On all recordings measured below, the plain sum gives the
same label and the same likeliest language; 420 of them have more than one window.

### min_language_probability

0.8, chosen on 2026-12-27 on 63 public recordings (GPU jobs 34829081 and 34830591), and then tried on 3,960 others (GPU job
34846187), with Whisper large-v3 turbo and CrisperWhisper 2.0 turbo.

The 63 are FLEURS dev in ten languages (en fr ja de es hi zh pt nl ar), each as joined utterances, 20 and 40 dB quieter, with
pauses of 2 to 50 s, and as pieces of 0.5 to 4 s every 30 s; four AMI headset recordings of 14 to 17 minutes; and nine of the
examples. Loudness made no difference. Windows with little or no speech give a language at random, mostly English at 0.2 to
0.5, and Whisper writes words such as "Thank you." in them, so words do not tell them apart; the probability does. None of
the 63 got a wrong label. At 0.8 five are `und` with Whisper and four with CrisperWhisper: one without speech, Hindi heard as
Urdu, and pieces under 4 s of Dutch and of Arabic.

The others are FLEURS test in 29 languages, LibriSpeech dev-clean and dev-other, and speechocean762, English read by native
speakers of Mandarin, 104 of them children of 6 to 12. No public set of children who are native speakers of English was found.
"Before" is the rule without a least probability for a label: the likeliest language when no window counts.

| Recordings | n | Whisper: wrong before | wrong | `und` | CrisperWhisper: wrong before | wrong | `und` |
|---|---|---|---|---|---|---|---|
| LibriSpeech and FLEURS English, one utterance | 936 | 1 | 0 | 1 | 1 | 1 | 0 |
| the same, a speaker's utterances joined (1 to 10 min) | 74 | 0 | 0 | 0 | 0 | 0 | 0 |
| speechocean762, up to 12 years, one utterance (2 to 10 s) | 832 | 69 | 21 | 219 | 14 | 0 | 192 |
| speechocean762, 13 to 17 years, one utterance | 144 | 1 | 0 | 10 | 0 | 0 | 11 |
| speechocean762, adults, one utterance | 1,024 | 31 | 3 | 151 | 5 | 0 | 104 |
| speechocean762, a speaker's 20 utterances joined (1 to 5 min) | 250 | 0 | 0 | 1 | 0 | 0 | 0 |
| FLEURS in 28 other languages, one utterance | 672 | 58 | 10 | 58 | 61 | 4 | 81 |
| the same, joined (4 to 10 min) | 28 | 2 | 0 | 3 | 2 | 0 | 3 |

So a recording of a minute or more is labeled rightly, and a single short utterance of a child is `und` about one time in four.
Wrong labels of English are mostly Icelandic; of other languages, neighbors such as Urdu and Hindi, or Malayalam, Telugu and
Tamil. Single utterances of children by the least probability, `und` / wrong:

| Model | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| Whisper | 55 / 44 | 87 / 35 | 146 / 25 | 219 / 21 | 357 / 12 |
| CrisperWhisper | 41 / 3 | 69 / 2 | 105 / 2 | 192 / 0 | 382 / 0 |

A lower value names more languages and more of them wrongly. Not tried: disordered speech, and people who change language.

### copies_to_cut

40, chosen on 2026-12-29 (GPU job 35181896, CrisperWhisper 2.0 turbo, 256 tokens a window). One to four words cut
from LibriSpeech test-clean were said 3 to 20 times on end, 0.1 or 0.35 s apart, 258 recordings of under 29 s:

| Cut | Of 203 texts that ended by themselves, changed | Of 55 at the limit, ended |
|---|---|---|
| none | 0 | 0 |
| the library's | 105 | 12 |
| from 30 copies | 2 | 20 |
| from 40 copies | 0 | 20 |

Of the 105, 16 came nearer to the number said and 58 went farther from it. In the texts that ended, the longest run was of 35
copies; at the limit it was of 42 or more, as 256 tokens hold 42 copies of a piece of 6. The other 35 stay at the limit, and the
recording is refused, or taken with `accept_cut_off`. To keep 40 copies in place of one ends about 33 of the 55, and writes 40 copies of
which nobody said more than 20, so one is kept.

Real children and people who stutter were not tested.

## packages/senselab-core/src/senselab_core/runtime/folder.py (#811)

**Content, not suffix.** Sound is what `open_audio`'s reader opens (libsndfile 1.2.2). On 3,480 files that are no sound
(this repository, matplotlib, scikit-learn, torch, transformers, Pillow, SciPy) it opened none by mistake, and it opened
the nine WAV files among them. Core has no video decoder, so a video is told by its first bytes. Made files with real
encoders were told right: MP4, AVI, MPEG program and transport streams, WebM, M4A.

**Suffixes** only tell a broken recording from another file: a `.wav` that does not open is `unreadable`, a `.txt` is
`other-kind`. The first stops a plan, the second does not.

**Sound in containers** has its own reason, as such a file is not broken. libsndfile has no AAC. `multimodal.demux`'s own
code read made files with sound only: M4A from ffmpeg and from Apple's encoder, one with a cover picture, MP4, WebM and
raw AAC, each 3 s of stereo at 48 kHz (2026-12-27, PyAV 19.1.0). That `files(kind="audio")` takes them itself is #1051.

**Links.** A linked file is read, as in a DataLad or git-annex dataset. A linked folder is not entered, as it may lead
back to a folder above it, and stops a plan, as it may hold recordings.

**A pattern** is matched on the paths of the same walk, not by `glob.glob`, which enters linked folders: with two links
back to the top it did not end in 25 s, and it says nothing of a folder it cannot read.

**The log names a suffix only if it is one of sound or video:** what follows the last dot of any other name can be a
person's name.

**An empty dataset is refused** by `files` and by `Dataset.layout`: a run over no records ended without a word.

## packages/senselab-core/src/senselab_core/kernel/declare.py, `source_keyed` (#1066)

A clip's identity is that of its frames, so tasks that read pictures share results between equal clips. An output that
names the clip's source is not made of its frames alone: `signal.crop` of a clip copies the source, so its key holds the
source file's content and the span. So does the key of `multimodal.demux`, whose sound is not in the frames. A whole
video and sound have no span, and their keys stay.

An entry records the span of each clip it holds, and now the source's content with it. One recorded before lacks it, so
`signal.crop` of a video runs once more. Its clips have the same content, so nothing that reads them does. A run
holds one value per content, so clips of equal frames from two places cannot both be its inputs for a task that keys their
place, and are refused there. For tasks that read pictures only they are one value, as a black screen or a camera that is
off gives many of them.

## Fetching ahead of an offline run (#875)

- **Refused at the start, warned at plan time**, as for licenses: a plan may be made before the fetch, and the fetch takes it.
- **Offline** is `network: offline` or `HF_HUB_OFFLINE=1`; the second closes only the hub, so an environment can still be built.
- **What is there.** The hub's cache does not say whether a repository is whole: a worker downloads only the files it reads,
  and the folder of a commit exists from the first file on. `fetch` keeps its own record beside the files, `started` and then
  `complete` with each file and its size. Without a record, a model counts as there, so that offline runs that worked before
  the record existed go on; a link to nowhere is a lost file.
- **Complete is judged by the Hub's file list**, names and sizes, not by the end of `snapshot_download`: when the Hub cannot
  be asked, that returns the folder of the commit as it is. Nor does it replace a file that has another size than listed.
- **A failed or killed fetch hides no model that worked.** The `started` record keeps the files that were there before.
  One that names no file is overruled by the kept list, as an online run may have downloaded the model since.
- **A part of a file (`*.incomplete`)** lies in a folder shared by all commits. It hides a model only if the library's kept
  file list (`trees/<commit>.json`) has the file and its whole is missing. Files of the list without a part are warned of and
  not refused: the workers of `mms`, `canary-qwen` and `pasketti-phonetic` download by name, and leave a list with most of its
  files missing and a model that works. Offline there would be no way on.
- **A record holds what was left out.** A pattern taken out of `unused` later makes the model missing until it is fetched again.
- **Stored results.** Models are looked for before the store is read; the store is read only when one is missing. A shared
  store can then be read by someone without the models. An environment is always needed, as a result's context names it.
- **`unused`** is set for the repositories with the same weights in several formats, where it saves most. Sizes from the
  hub's file lists of 2026-12-27:

| Model | Whole repository | Fetched | Left out |
|---|---|---|---|
| `openai/whisper-large-v3` | 24.7 GB | 3.1 GB | the Flax and PyTorch files, the 32-bit copy |
| `facebook/mms-1b-all` | 29.2 GB | 14.6 GB | the PyTorch files; the adapters of all languages stay |
| `facebook/vjepa2-vitl-fpc64-256` | 6.4 GB | 1.3 GB | `original/` |
| `facebook/vjepa2-vitg-fpc64-256` | 20.6 GB | 4.1 GB | `original/` |

  A file list cannot prove that a worker does not read a file. On 2026-12-27 the worker of each row answered an example on a
  CPU, with the network closed to it and a cache that held only what the fetch had downloaded.
- **Rights in a shared cache.** The hub's library makes files by the umask of whoever downloads, so the next user of a group
  cannot take its locks. New entries get the group and the group's rights of the cache's top folder; entries of before, or of
  others, are never changed. The library itself gives the large files it shares between repositories the rights of the top
  folder, read-only.
- **The command** names the device beside each backend, as one plan may use several, and never a path: a profile that is not a
  packaged one is `YOUR_PROFILE.yaml`. An item without a model is an environment alone, as for a model that is a folder.
- **Errors** lose the query of an address in a fetch's message, the log of a retry and every fault record, as a signed one is a
  key to the file.

## packages/senselab/src/senselab/item_faults.py, `refuse_other_form` (#915, #1117)

**A tool refuses, a pipeline converts.** The worker of a tool refuses a recording whose channels or rate its model does not
take, and names the steps to put before it. The runner does not look at the form of a recording: it is one more rule for
every input, and the worker's refusal is needed in any case for audio another step makes. A pipeline that takes any
recording has both steps, without a check before them.

**Never unasked.** Two channels may be two speakers, whom an average would mix.

**The steps make another input.** The identity of a sound read from a file is that of its bytes, and after any step that of
its samples, so a mono 16 kHz file that has gone through both steps is another input although every sample is the same.

**`audio_channels` and `audio_rate` of a backend** are what its own worker checks; `backend_audio_form_test.py` gives each
worker mono and stereo at two rates. Where the model's publisher states the same:

| Model | Rate | Where |
| --- | --- | --- |
| pyannote/speaker-diarization-community-1 | 16 kHz mono | README.md at the pinned revision |
| nvidia/diar_sortformer_4spk-v1 | 16 kHz mono | README.md |
| speechbrain/spkrec-ecapa-voxceleb | 16 kHz, one channel | README.md |
| speechbrain/sepformer-wham16k-enhancement | 16 kHz | hyperparams.yaml, `sample_rate` |
| pyannote/brouhaha | 16 kHz | config.yaml, `architecture.sincnet.sample_rate` |
| nvidia/canary-qwen-2.5b | 16 kHz mono | README.md; config.json, `sample_rate` |
| drivendata/pasketti-word | 16 kHz mono | README.md |
| Qwen/Qwen3-ASR-1.7B, Qwen/Qwen3-ForcedAligner-0.6B | 16 kHz | `SAMPLE_RATE` of the qwen_asr package |
| jh4574/yamnet | 16 kHz mono | README of YAMNet in tensorflow/models |
| maai-kyoto/vap_en_kyoto | 16 kHz, one speaker in each of two channels | readme/vap.md of MaAI |
| Qwen/Qwen3-Omni-30B-A3B-Instruct | 16 kHz | preprocessor_config.json, `sampling_rate` |

`transformers` of `audio.speech_to_text` and `vllm` of `video.localize_events` take the rate of the model's processor,
which the catalogue states. `opensmile` takes any rate.

**In `evaluation.compare`** a recording in another form is refused by that tool alone: a form one tool takes may be
another's.

## packages/senselab/src/senselab/signal/data/channels.yaml

A channel and the same with its sign turned do not add up to exact zero in a file of whole numbers: rounding, and full
scale having one more negative step, leave up to one step.
Only sound has a full scale. Channels in another unit cancel at exact zero alone. A bound for channels that cancel in
part needs measured recordings (#1069).

### silence_peak_fs

One step of 16 bits, 2^-15, the
coarsest format in common use; it covers 24 bits and float.

### sound_peak_fs

Four such steps, 2^-13, for each channel averaged. Dither of 16 bits peaks at two steps, so two
channels of dither, which must stay below eight, pass. A single channel with sound among n silent ones has a mean of 1/n
of its peak; above the bound that is more than four steps, so it is never taken for silence.

## packages/senselab-core/src/senselab_core/runtime/execution/table.py (#915)

One rule from the fields a type declares: an array is a column, a segment of a transcript a row, a single value one row;
a field in ns is in seconds. Fields that name the clock, the content or the format are left out. An embedding is an array
too, but its elements are no rows, so the types with rows are listed.

## packages/senselab-worker/src/senselab_worker/container.py, `SEEKABLE` (#821)

A range of a stream must have the samples that the whole decode gives there, or the same second of sound would differ with
the clip it is cut from. Each codec was sought in made files, 2026-12-27, PyAV 19.1:

| Codec | After a seek |
| --- | --- |
| PCM, FLAC, ALAC | the same samples at once, at the start, inside, at the end and past it |
| AAC, Apple's encoder | the same after one frame |
| AAC, FFmpeg's encoder | never the same in 7 of 8 files; the same in all 4 without noise substitution |
| HE-AAC, HE-AACv2, Opus, AC-3 | never the same |
| MP3 | the same after about four frames |

No header says whether an AAC file uses noise substitution, so only PCM, FLAC and ALAC are sought and the rest is decoded
from the start. Matroska and WebM time a frame to a millisecond, which does not say at which sample it starts: they are decoded from
the start whatever the codec.

A cut file has frames in its index that are not in its bytes. A seek there finds none, as past the end, while the whole
decode fails. So a seek that finds no frame is followed by a decode from the start, which gives the fault or the end.

A frame of FLAC or ALAC may have a timestamp that is one sample off, which the whole decode lets pass, as it counts
samples. A sought range would lie one sample off, so the frame found must start a whole number of blocks after the
first; if not, the range is read from the start. A block is the longer of the first frame, which an edit list may cut
short, and the frame found, which may be the short last one. The frames of PCM have no fixed length to check.

### SEEKABLE_FORMATS

MP4 with its family, and AVI, have an index that says which packet holds a time. In other containers a seek may land
elsewhere without a fault. Made files showed it: a cut MXF with PCM gave sound from up to 4.6 s earlier, and sound behind its cut; an intact Ogg with FLAC was wrong in 46 of 300 ranges
at 44.1 kHz and in 31 of 300 at 48 kHz; cut DV and CAF files differed or failed. FLAC in AVI is not sought either: AVI
does not time it to the sample.

A jump of the timestamps before a range that is sought is not seen, and the range lies where the file's timestamps say. A
whole decode refuses such a file. A fault after a range is not seen with any codec.

Ten seconds of one hour of stereo at 48 kHz in MP4, each read twice in a process of its own on one cluster node,
2026-12-28. The samples of each pair have one hash. Memory is the peak of the process.

| Sound | Range | Whole decode, cut | Range | Frames read |
| --- | --- | --- | --- | --- |
| AAC | from 300 s | 4.9 s, 4.1 GB | 0.27 s, 71 MB | 14,532 of 168,750 |
| AAC | from 3590 s | 4.9 s, 4.1 GB | 3.0 s, 71 MB | 168,750 of 168,750 |
| FLAC | from 300 s | 5.4 s, 4.1 GB | 0.04 s, 63 MB | 106 of 37,500 |
| FLAC | from 3590 s | 5.4 s, 4.1 GB | 0.02 s, 62 MB | 106 of 37,500 |

The whole hour takes as long and as much memory as before.

## packages/senselab/src/senselab/data/task_settings/pii_spans_clairic.yaml

### max_items

32: the list length the model's pinned code takes as its own bound where a request states none (`MAX_LIST_ITEMS`, used for requests with images). Not measured on text. Every query up to max_items + 1 is run, for each category, so a larger value costs time and device memory; a text whose list is full fails and names max_items.

## packages/senselab/src/senselab/data/task_settings/decide_clef.yaml

### max_input_tokens

16384: the default `max_length` of `encode_record` in the model's pinned code, which cuts the state to it without a sign. senselab counts first and refuses. The base models take longer inputs; how well the decision head reads them was not measured.

## packages/senselab/src/senselab/data/task_settings/judge_masking.yaml

### task

`instruction`, `kinds`: the wording that found most in `benchmarks/left_identifiers.py`, with six kinds in place of five, named as the categories of `text.pii_spans`; the kind of numbers was split in CONTACT and ID. The wordings of `question` for `clef` are the same words as a question. Saying in the question that placeholders do not count made Clef miss names beside placeholders, so the placeholders are replaced before it reads. `placeholder`: capitals in square brackets, the form that triage writes.

### vllm

`max_new_tokens` 4096: about 100 rows. `template` is empty: with `enable_thinking` Gemma found no more and flagged more clean texts (9 against 4 of 216 without capitals).

### glimmer

`reasoning_effort` high is what was compared. `max_new_tokens` 16384: twice the bound of that comparison, in which no reply was cut off, as a long text can hold more. `current_date` fixes what the template would else fill in with the day of the run. `answer_opens`: the mark of the message to the user in the model's reply; the reasoning before it can hold a draft.

### clef

`least_probability` 0.5 and `piece_words` 100. On the 432 short texts of `benchmarks/left_identifiers.py` every identifier left gave at least 0.130 and no clean text more than 0.073, so a cut of 0.1 was tried. It was kept only if texts it was not chosen on confirmed it, by the rule below. They did not: (b) failed, with 20 of 216 clean texts flagged (9.3 %) in `short` and in `short-plain`. (a) and (c) held: over the sets with something left 0.1 found 1030 of 1036 and 0.5 found 954, and `long` had 0.42 false rows per 1,000 words. So the cut is the even chance, at which Clef found 204 of 216 in the written short texts and 177 of 216 in those without capitals, and flagged none. `piece_words` 100: a piece of 100 words is not much longer than those short texts, and a row says where to look. `stand_ins`: the neutral words of the comparison, for the names of placeholders that a masking may use.

Rule for `least_probability`, written down before any score on the texts of `benchmarks/judge_masking.py` was seen. 0.1 stays if all three hold on those texts, and it is 0.5 otherwise. (a) Over the sets with something left (`short`, `short-plain`, `several`, `several-plain`, `long`), taken together, 0.1 finds at least 1 percentage point more of what is left than 0.5. (b) At 0.1, at most 5 % of the clean texts of `short`, and of `short-plain`, are flagged. (c) At 0.1, `long` has at most 1 false row per 1,000 words.

## packages/senselab/src/senselab/signal/data/above_background.yaml

### window_points

200 points. The percentile of a window is taken over so many of its samples, as sorting every sample of a window at every
sample would take hours for an hour of sound. `above-background.md` has the error for 50, 100, 200, and 400 points. Time
grows with the square of the number: an hour at 16 kHz with a window of 0.5 s takes 8 s of processor time with 200.

## packages/senselab/src/senselab/signal/data/activity.yaml

### rise_below_peak_db

1 dB. On a steady sound the highest value can be anywhere, so the time to it says little. The rise of a tone of 60 ms at
-17 dBFS, in ms, over the rates 8, 16, 44.1, and 48 kHz, tones of 1500 and 3000 Hz, and four draws of noise, on the
level that the knock example of `signal.above_background` measures (`off_level` 6 dB over the background):

| White noise, dBFS | To the highest value | Within 0.5 dB | Within 1 dB |
| --- | --- | --- | --- |
| -60 | 2.4 to 60.2 | 2.0 to 2.6 | 1.9 to 2.6 |
| -40 | 2.1 to 59.8 | 1.6 to 2.8 | 1.5 to 1.9 |

At one frequency and in one level of noise, 1 dB differs by at most 0.25 ms between the rates and the draws, which is two
samples at 8 kHz; 0.5 dB differs by 1.1 ms. A burst of noise still reads 2 to 23 ms with 1 dB, as its level is not
steady.
The spans that the knock example keeps with a limit of 10 ms:

| Sound | To the highest value | Within 0.5 dB | Within 1 dB |
| --- | --- | --- | --- |
| conversation, 21 s, without a knock | 6 | 7 | 9 |
| knocking on wood, 6 s | 7 | 7 | 7 |
| Apollo 8 liftoff, 132 s | 241 | 248 | 257 |

A track in other units keeps the highest value, as a decibel is no step of theirs.

## packages/senselab/src/senselab/audio/tasks/speaker_diarization (the settings of the number of speakers)

`GROUPING` holds what the pinned pipeline has: `Fa` 0.07 and `Fb` 0.8 in its `config.yaml`, and 0.2, the default of
`min_active_ratio` in `BaseClustering.filter_embeddings` of pyannote.audio 4.0.7. `THRESHOLDS` is `PostProcessingParams`
of NeMo 3.0.0, which the model takes when it is given no file. The pyannote worker compares its values at each load and
refuses a model that differs; an env test compares Sortformer's.

- pyannote checks no range for `Fa` or `Fb`, and searches `Fa` from 0.01 to 0.5 and `Fb` from 0.01 to 15 when it is
  tuned. So they have no upper limit here. `Fb` divides, so it is above 0.
- `min_active_ratio` is no parameter of the pipeline: its clustering calls `filter_embeddings` without it. The worker
  puts a function in the place of that method, which gives the share and counts what is left out. At 0 the method also
  takes the silent voice slots of a window, and two people became one, so it is above 0.
- `offset` may not be above `onset`: NeMo ends a turn at the step after its start while the probability is between the
  two, so a steady 0.35 with 0.2 and 0.5 gives 200 turns in 4 s.
- `Fa` and `Fb` are named `evidence_weight` and `speaker_penalty`: they weigh the evidence of the voice prints, and what
  a further speaker must bring, in the variational clustering (VBx).

What they do, on three recordings of VoxConverse with 8, 5, and 4 speakers in the reference
(`benchmarks/speaker_settings.py`, an A100). The seconds of speech of pyannote are the same for every value: its settings
say whose the speech is, not where it is.

The number of speakers and the seconds of speech; `equal` marks turns equal to those of the defaults:

| Backend | Setting | `ralnu`, 8 speakers | `xmyyy`, 5 speakers | `ytmef`, 4 speakers |
| --- | --- | --- | --- | --- |
| pyannote | defaults | 6, 148.9 s | 5, 232.7 s | 4, 495.2 s |
| pyannote | `evidence_weight` 0.02 | 1, 148.9 s | 2, 232.7 s | 3, 495.2 s |
| pyannote | `evidence_weight` 0.04 | 3, 148.9 s | 3, 232.7 s | 3, 495.2 s |
| pyannote | `evidence_weight` 0.15 | 7, 148.9 s | 13, 232.7 s | 5, 495.2 s |
| pyannote | `evidence_weight` 0.4 | 11, 148.9 s | 18, 232.7 s | 6, 495.2 s |
| pyannote | `speaker_penalty` 0.1 | 9, 148.9 s | 13, 232.7 s | 6, 495.2 s |
| pyannote | `speaker_penalty` 0.4 | 6, 148.9 s, equal | 7, 232.7 s | 4, 495.2 s, equal |
| pyannote | `speaker_penalty` 2 | 3, 148.9 s | 3, 232.7 s | 3, 495.2 s |
| pyannote | `speaker_penalty` 10 | 1, 148.9 s | 2, 232.7 s | 3, 495.2 s |
| pyannote | `min_active_ratio` 0.01 | 8, 148.9 s | 6, 232.7 s | 4, 495.2 s |
| pyannote | `min_active_ratio` 0.05 | 8, 148.9 s | 6, 232.7 s | 4, 495.2 s |
| pyannote | `min_active_ratio` 0.1 | 6, 148.9 s | 6, 232.7 s | 4, 495.2 s |
| pyannote | `min_active_ratio` 0.4 | 4, 148.9 s | 5, 232.7 s, equal | 4, 495.2 s, equal |
| pyannote | `min_active_ratio` 0.6 | 4, 148.9 s | 6, 232.7 s | 3, 495.2 s |
| sortformer | defaults | 4, 165.8 s | 4, 224.0 s | 4, 491.5 s |
| sortformer | `onset` 0.2, `offset` 0.2 | 4, 219.0 s | 4, 265.2 s | 4, 498.6 s |
| sortformer | `onset` 0.5, `offset` 0.2 | 4, 192.7 s | 4, 233.8 s | 4, 495.4 s |
| sortformer | `onset` 0.8, `offset` 0.5 | 4, 135.4 s | 3, 205.1 s | 4, 488.0 s |
| sortformer | `onset` 0.8, `offset` 0.8 | 4, 114.9 s | 3, 189.9 s | 4, 481.2 s |

- The defaults given explicitly, no setting, and the version before the settings give equal turns.
- pyannote's `threshold`, 0.6, is no setting. It decides where the grouping starts, and VBx then corrects that: from 0.4
  to 0.8 no turn changed in the three recordings. At 1.2 all people were one, which `evidence_weight` and
  `speaker_penalty` reach too, and 1.x did not give it to its users.
- Raising `evidence_weight` gives more speakers and raising `speaker_penalty` fewer, in all three. `min_active_ratio` has
  no such direction: 6, 5, and 6 speakers with 0.1, 0.2, and 0.6 in the second recording.
- Sortformer's thresholds change the seconds of speech, and the number of speakers in two cases of twelve.
- No value is better than another here: three recordings of broadcast speech in the wild do not tune a setting.

## packages/senselab-core/src/senselab_core/runtime/data/uv.yaml

### lock_wait_s

An hour. uv's own 300 s were too short for a second install of the same torch build, whose first one had run for more than
40 minutes on a cluster when it was looked at (#1032). It is a bound, not a measurement of a slow line: a wait ends as soon
as the other install lets go of the lock, so a larger value costs time only behind an install that hangs. A user with a
slower line sets `UV_LOCK_TIMEOUT`. The wait for a build of the same env covers it (ADR-003, 2026-12-29).

### say_after_s

Thirty seconds. Not measured. A wait for a small package ends before it and is not worth a line; a user who sees nothing
for longer thinks that the program hangs.

## packages/senselab/src/senselab/data/device_memory/face_boxes_metrika.yaml

### device_memory_bytes

771817472, the card's used memory on an H100 (ORCD job 35200430) after three random tiles each of 540 x 960, 960 x 960, and
1707 x 960 pixels (height x width; the last an upright 1080 x 1920 tile at `tile_width` 960), one backend to a process.
It did not grow with the tile.

## packages/senselab/src/senselab/data/device_memory/face_boxes_retinaface.yaml

### device_memory_bytes

1776353280, the card's used memory on an H100 (ORCD job 35200430) after three random tiles each of 540 x 960, 960 x 960, and
1707 x 960 pixels (height x width; the last an upright 1080 x 1920 tile at `tile_width` 960), one backend to a process.
At 960 x 960 it was 1,277,231,104, at 540 x 960 992,018,432. A taller tile needs more.

## packages/senselab/src/senselab/audio/data/vocal_affect.yaml

The default of `audio.vocal_affect` (#1297).

### min_length_s

1 s. The middle piece of each length of 614 LibriSpeech test-clean utterances of 10 s or more, against their first 12 s, the
model's longest input. Mean absolute difference over arousal, dominance, and valence, and the share of pieces with a value
outside 0 to 1: 25 ms 0.18 to 0.75 and 90 %; 50 ms 0.13 to 0.17 and 2 %; 0.1 s 0.10 to 0.15; 0.25 s 0.08 to 0.09; 0.5 s 0.07 to
0.08; 1 s 0.06 to 0.07; 2 s 0.04 to 0.06; 2.75 s 0.03 to 0.05; 5 s 0.02 to 0.04. The standard deviation over the utterances
is 0.08 to 0.09, so two utterances differ by about 0.1: at 0.25 s and below a piece says about as little of its utterance as
another utterance does. There is no step in the curve; 1 s is a judgment. 2.75 s, the shortest turn of the training corpus,
would leave most turns of a conversation without values.

## packages/senselab/src/senselab/audio/data/speaker_roles.yaml

The defaults of the backends of `audio.speaker_roles` (#798).

### windows_at_once

16 windows of 10 s, for both backends. They are padded to the same length and scored on their own, so the number changes memory
and speed, and the scores by rounding only.

### vtc

`kchi_cutoff`, `och_cutoff`, `mal_cutoff`, and `fem_cutoff` are the ones the makers of VTC 2.1 publish for the highest F1 on
their validation set. They publish a second set for fewer false finds: 0.8, 0.52, 0.75, and 0.8. `window_step_s`, `min_gap_s`,
and `min_duration_s` are those of the makers' documentation: windows of 10 s every 2.5 s, whose scores are averaged; gaps under
0.1 s are filled and then spans under 0.1 s are dropped.

With these values the scores are those of the original on 23 recordings of 32 to 60 s, to 0.000005: three examples of the docs
and 20 conversations put together from speechocean762. Of 261,048 frames of a label, 50 differ in the spans, all beside a gap or a span of exactly 0.1 s,
which the original sometimes counts as shorter. The windows that reach beyond the end of the recording count too: without them, scores in the last 7.5 s differed by up to 0.60.

### whisper_child_adult

`window_step_s` is 10 s, windows that follow each other, as the original has it. `smooth_frames` is 3: the original gives each
frame the most frequent label of three, found from what it returns for public recordings. It does so within a window; here it
is done over the whole recording, so that the first frame of a window, which the model often gives as silence, does not split a
span.

With these values the probabilities are those of the original on the same 23 recordings, to 0.002. Of 165,000 frames of a
label, 54 differ in the first or last frame of a window and 5 elsewhere, where two classes are nearly as likely as each other.

## packages/senselab/src/senselab/signal/data/synchrony.yaml

### max_lag_s

1.0: the delays between two people's movement, pitch or level in turn-taking that the first uses ask about are under a second. A design choice, not a fit to any recording; each call may set it.

### n_surrogates

1000: the most shifts, each used once; a share of them then comes in steps of 0.001, fine enough to read it against 0.05 and 0.01, and a minute of a 100 Hz track takes under a second. A design choice.

### seed

0: any fixed value, so a call gives the same baseline each time.

## packages/senselab/src/senselab/audio/tasks/speaker_diarization/sortformer.py: STREAMING

The streaming settings of the backend `sortformer` of `audio.diarize` (#1294), for
`nvidia/diar_streaming_sortformer_4spk-v2` at `84edd514b8ef68004c10086918cd62f2148cbd59`. Its card, read on 2026-12-29,
gives four configurations in frames of 80 ms: very high latency (chunk 340, right context 40, FIFO 40, update period
300), high (124, 1, 124, 124), low (6, 7, 188, 144), and ultra low (3, 1, 188, 144), each with a speaker cache of 188.
The first is taken: senselab reads recorded files, and the card gives it the lowest error of the four for recordings
with five or more speakers, and on the full DIHARD III set without post-processing tuned to a dataset (19.68 %).

### chunk_len

340: the card's very high latency configuration.

### chunk_right_context

40: as `chunk_len`.

### fifo_len

40: as `chunk_len`.

### spkcache_update_period

300: as `chunk_len`. NeMo 3.0.0 pops `min(max(period, forced), queued)` frames from its queue, so only periods from
`m - fifo_len` to `m` differ in effect, `m` being the first multiple of `chunk_len` above `fifo_len`: 300 to 340 at
these settings. Its own warning names `chunk_len` to `chunk_len + fifo_len`, which its code does not follow. On the
VoxConverse recording `ralnu` (175 s), 100 and 300 gave the same turns, 340 and 380 the same, and 340 others than 300.

### spkcache_len

188: the card, for all four configurations.

The card also says: a newer model, `nvidia/nemotron-3-diarization`, tells eight speakers apart (not in senselab);
license CC-BY-4.0 and no sign-up; training data includes the AMI meeting corpus and VoxConverse v0.3; the repository holds a `.nemo` file and
a `.gguf` file, and senselab fetches the first. The NeMo of the locked env (3.0.0) loads it. The cutoffs of a turn are
those of version 1; the post-processing settings of the card's tables that are tuned to a dataset are not used.

## packages/senselab/src/senselab/audio/tasks/augment.py

`noise_low_hz` 20: the lower limit of hearing, about 20 Hz. Noise below it is not heard but counts in the signal-to-noise ratio, and most of the power of brown noise lies there, so without the limit the heard ratio is far above the one asked for.

## packages/senselab/src/senselab/data/device_memory/facial_affect_emotieff.yaml

### device_memory_bytes

771 817 472 bytes, the figure of `face_boxes_metrika.yaml`, whose detector this backend runs first. With both models on
an A100 (job 35288428, commit df680f8a24), tiles of up to 1706 x 960 pixels with 9 or more faces had at most
657 457 152 bytes of the GPU in use, less than the detector's figure on an H100, so the larger figure is kept.

That job took, on the A100 and 8 CPUs, for 10, 100 and 1000 frames of 960 x 540 with one face each: 2.3, 5.5 and 39 s,
and on the 8 CPUs alone 2.3, 11 and 108 s. The peak resident memory of the processes under the caller was 0.8 GB on the
CPU and 1.9 GB with the GPU, the same for 100 and 1000 frames.

Equality with EmotiEffLib 1.1.1 (job 35288241): its torch engine on the crops of the boxes that the backend reported,
on 30 public NASA portraits (`face_people.yaml`), gave the same top emotion on all 30. The largest difference of a
probability, `valence` or `arousal` was 7e-7 on the CPU and 6.2e-4 on the A100.

## packages/senselab/src/senselab/data/device_memory/pii_spans_gliner.yaml

### device_memory_bytes

2498 MiB, 2619342848 bytes: the most `nvidia-smi` showed on an A100 for `nvidia/gliner-PII` in float32 over texts of up to 5,600 tokens, read in windows of 384, one window at a time. A card with less is refused at placement.

## packages/senselab/src/senselab/text/data/embeddings.yaml

### tokens_per_pass

32768: one window of the longest model in the catalogue (Qwen3-Embedding-0.6B, 32768 positions). A
causal model pads a batch of unequal windows with a square mask over the window length, so two windows of 32768 tokens
would hold a mask of 2 x 32768 x 32768 values before any hidden state. Models with short windows still batch (four of
8192, or the 32 of `windows_per_pass`).

### longest_window

`google/embeddinggemma-2: 8192`: its card gives one context of 8192 tokens for every input, and no file of the
repository states it (`text_config.max_position_embeddings` is 262144, the tokenizer sets no limit).
