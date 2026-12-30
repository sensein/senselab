# Engineering standards for senselab 2.x

These apply to every commit, by humans and agents alike. This file holds the authoritative text of P-27..P-35,
P-39 and P-40; [`principles.md`](principles.md) keeps their ids and stubs. Testing tiers are in
[`testing.md`](testing.md).

## Exemplar and sources

**Algorithmic efficiency: `src/senselab/utils/fastio.py`.** It is the model for *how a performance
problem is solved*. A network-filesystem walk is latency-bound, so fastio changes the algorithm:
a bounded thread pool walks the tree concurrently and does the per-file work inside the walk,
instead of running serial loops and second passes. It stays elegant (one private engine, thin
public functions), testable (pure callbacks, deterministic outputs, injected error handling) and
robust (worker errors carried to the caller, a bounded pool, explicit cancellation).
- The lesson: identify the cost model first (latency, compute, memory, I/O), then choose the
  algorithm and data layout that fit it. Examples: vectorised numpy over Python loops, streaming
  over materialising, batching over per-item calls, concurrency for latency-bound work.
- Write that algorithm once, behind a small interface, with tests that pin its behaviour.

**Everything else follows current practice for clean, robust, reusable and efficient code.**
- **Design:**
  - Small, deep modules: simple interfaces hiding substantial work, with information hiding.
  - A functional core with an imperative shell: pure computation, with I/O and side effects at
    the edges.
  - Composition over inheritance, and protocols for boundaries.
  - Dependency injection at boundaries instead of global state.
  - Immutable data where practical.
- **Correctness:**
  - Explicit types (mypy strict on core).
  - Explicit, typed errors; no silent fallbacks.
  - Idempotent, deterministic operations.
  - Validation at boundaries (pydantic), trusted values inside.
- **Reuse:** one implementation per concept, generic over types where the algorithm is generic
  (P-26), with stable, documented public APIs and private internals.
- **Efficiency:** measured, not assumed (P-33). Know the complexity of each hot path; avoid
  accidental quadratics, repeated I/O and per-item process or model start-up.
- **Quality gates:**
  - static analysis (ruff, mypy, import-linter for layering);
  - property-based and fault-injection tests (P-34);
  - reviewed changes: a review package over 1200 diff lines (the source-file budget) is split before dispatch,
    or the reviewer is briefed per named chunk;
  - continuous profiling at scale.

## Standards

| Standard | Rule | Enforced by |
|---|---|---|
| **Minimal verbosity** (P-31) | Say a thing once, in the fewest words that are exact. A docstring states what and how to call it. A comment exists only where code cannot say it. History, measurements and rejected alternatives go to `specs/` (P-21). The same applies to logs, errors, CLI output and agent-facing text: an error names the cause and the fix in one line. | development-time review by the per-PR reviewer (roster below), who compacts prose before commit. No word lists and no model in CI (P-31). The one blocking rule is the exact-pattern check for spec, register and round ids (`F-n`, `R-n`, `rNN`) outside `specs/` (`spec-ids` hook). |
| **Clean, robust, reusable, efficient code** (P-32) | Follow the sources above: deep modules with thin surfaces, a functional core with an imperative shell, one implementation per concept, typed explicit errors, and algorithms chosen for the cost model (the fastio lesson), not naive loops. No duplicated logic: a second copy is factored before merge. No dead code, no flags for removed behaviour (P-14). Dependencies stay out of core (P-13). | ruff, with complexity (`C901`) and pylint (`PL`) limits from the root `pyproject.toml` (derivations in `config-derivations.md`); mypy strict on core, a duplicate-code check, and file and function size budgets reported per PR |
| **One implementation per behaviour** (P-37) | Two functions must not do the "same" thing, and code must not be copied with variants. A variant of a behaviour is a typed parameter, a strategy object or a backend over **one** engine. Consolidation must not create brittleness: the merged function never branches on its caller, a dataset or a model id; it has no flag that only one caller uses; and each variant keeps its own contract test. Prefer deleting a redundant function to wrapping it. | a duplicate-code check (token- and AST-similarity across the tree, with a threshold); the task registry refuses two tasks with the same declared operation and port types; an adversarial "find the duplicates" agent pass each phase; review checks flag count and caller-specific branches |
| **Efficient at every scale** (P-33) | Code is measured at four scale points: 1 item, 10², 10⁴, and a long signal (hours of audio, days of actigraphy). Time, peak memory, files written and bytes moved per item must not grow with scale. Profiles find the hot spots, not guesses. | until Phase 3 Task 20: the PR quotes the measurement. After it: the `benchmarks/scale/` ladder runs per PR on touched modules (small points) and nightly (large points), with Scalene profiles attached on regression. Flatness and the regression band are data (P-33); a regression beyond the band blocks merge |
| **Brittleness checked always** (P-34) | A change must not make the system depend on an accident: timing, ordering, one dataset, one host, one model's quirk, a magic number, a string match on output. Every boundary is exercised with bad input. Failures are typed and isolated. | property tests and fault injection in the logic tier (killed worker, stale lease, NFS rename race, network off, missing license, corrupted cache entry, truncated audio), over the bad-input set in `testing.md` §3. A brittleness checklist in the PR template. Review rejects special-casing. `scripts/check_fixed_parameters.py` in pre-commit and ruff `PLR2004` (P-34 Check) |
| **Adversarial agents set standards** (P-35) | Agents are used to break the system: hostile inputs, races, scale, misuse of the API, and attempts to make a test pass by special-casing. Each break is fixed **by an architectural change**, not a patch for that case: a new invariant, a type, a contract test or a lint rule. The fix is generalised into the standards here or into a principle. | each phase ends with an adversarial round scoped to its new surfaces (`design.md` §6.2). Findings go to [`review-register.md`](review-register.md) with their architectural resolution. A fix that only adds an `if` for the found case is rejected. Before the first release, a break that is rare in the driving use cases is not fixed: a check at the boundary makes it loud, and the fix is an issue (owner, 2026-12-27) |

## Per-commit checklist

The 2.x PR template (`.github/PULL_REQUEST_TEMPLATE/2x.md`) carries this checklist, generated from this section by
`scripts/check_pr_template.py --write`; the `pr-template` hook fails when the two differ. `scripts/check_pr_models.py`
(the `pr-models` job) refuses a PR body missing a line of it. Pre-commit and CI check what they can.

- [ ] Prose is minimal: no history, no ids, docstrings say what and how (P-31).
- [ ] No duplicated logic; surfaces are thin over shared engines (P-32).
- [ ] No second function for an existing behaviour, and no copied variant. Variants are
  parameters, strategies or backends, with no caller-specific branches (P-37).
- [ ] Per-item time and peak memory at 1 and 10² items are measured for touched modules and quoted in the PR
  (`benchmarks/scale/` once Phase 3 Task 20 lands; until then `scripts/profile_with_scalene.py` output or a timed
  test). An unmeasured change says so (P-33).
- [ ] New boundaries have bad-input, fault and property tests; there is no special-casing (P-34).
- [ ] No fixed parameters: every numeric literal in runtime, execution and test-bound code is either an invariant
  in the form P-34 defines or config (profile, run config or data file) with its derivation; sizing comes
  from measurement before scaling (P-34, amended 2026-11-07).
- [ ] No identifiers, no local paths and no content copied from a referenced local file in any committed text: code, specs, tests, data, commit messages, PR bodies; placeholders instead (P-28). Tests are scoped and serial (P-29).
- [ ] Every new task, backend or profile is declared, so contract tests cover it (P-30).
- [ ] The PR records the implementer and reviewer models; the reviewer ran in a fresh context on a different model, or both are the top tier on a kernel item and the PR says so (P-40).
- [ ] The ledger mark is current for any 1.x area touched (P-39).
- [ ] No user scenario in [`user-scenarios.md`](user-scenarios.md) that the change's area touches is broken; the
  PR names the scenarios checked, and an unchecked one is recorded as unchecked, never assumed to pass. A break
  is blocking unless the owner amends the scenario (added 2026-11-08, owner).

### Size budgets

`scripts/check_size_budgets.py` reads three limits (the function limit serves source and tests) from `scripts/data/size_budget.yaml`; each follows from a standard
here, not from the tree.

- **Function, 100 lines (source and test).** ruff caps a function at 50 statements (`PLR0915`, P-32). A wrapped
  call or
  a literal takes two lines, so 50 statements fit in 100 lines; past that a function holds more than one idea. A
  test function past it is a scenario that wants splitting.
- **Source file, 1200 lines.** A reviewer reads a module whole in one pass (P-32). The read tool returns 2000 lines at a
  time; 1200 leaves the reviewer's notes and the module's tests inside one window.
- **Test file, 1300 lines.** A test file is read beside its subject, so it may exceed the source limit by one function
  limit.

A function or file over its limit is split, or listed in `exempt` with one of two reasons: a literal table, or
vendored code kept diffable. Each exemption is re-read at each phase gate and removed or re-justified. The tree is measured against these
limits on every pre-commit run, which prints the five longest files and functions.

## What "special-casing" means (rejected in review)

- A branch on a dataset, recording, subject, model id or host name.
- A numeric literal added or changed in the same PR as the test it makes pass, with no entry in
  `config-derivations.md` (P-17).
- A retry, sleep or timeout added to hide a race instead of removing it.
- A test that asserts the current output of a model, or a measured number, outside `benchmarks/`.
- A try/except that turns an unknown failure into a default value.

## Agents and model selection (P-40)

Every 2.x task is done by an agent sized to it, and reviewed by a different one. The aim is speed
without trading away P-31..P-39.

| Task | Agent | Model, effort | Isolation |
|---|---|---|---|
| Lookups, inventories, fact checks, `migration-ledger.md` drift scans (P-39) | Explore | haiku, low | read-only; cites `file:line` |
| Mechanical changes: rewires, renames, module moves, applying a spelled-out pattern, doc consistency fixes | implementer | sonnet, low | worktree |
| Implementing a phase item: a backend port, a task, a dataset adapter, kernel or concurrency code, tests and test runs | implementer | sonnet (opus after the second failure) | worktree |
| Design, ADRs, synthesis across threads | main thread or fork | opus | — |
| Per-PR review, once before the merge (standards and checklist, P-31..P-37) | fresh reviewer | opus; fable only for the high-stakes classes below | read-only |
| End-of-phase adversarial round (P-35) | general-purpose lead with subagents | opus, high; subagents sonnet | read-only |
| Phase-gate architecture review | senselab-architect; the main thread checks its claims | opus | read-only |
| Verifying a reviewer's claims before acting on them | the main thread, or Explore for many files | haiku or sonnet, low | read-only; cites `file:line` |
| ORCD jobs (benchmarks, GPU limits, env builds) | an agent submits; the main thread holds the wait | sonnet, low | pinned checkout per job |

**Rules**
- **The agent file sets the model.** The lab's [implementer](https://github.com/sensein/agent_skills/blob/main/agents/implementer.md) and
  [reviewer](https://github.com/sensein/agent_skills/blob/main/agents/reviewer.md) come with its plugin; `.claude/agents/` holds
  `senselab-architect`. Pass another model only where the table names one.
- **Escalation.** A failure is a review that asks for changes, or a test that the change itself breaks. After the
  second on one task, the next round goes to a fresh agent one tier up (sonnet to opus), and the ledger line
  says `escalated`. A usage limit, a broken environment, a missing file, or a wrong test is not a failure: repair it and
  go on at the same tier. Fable reviews only the high-stakes classes in the 2026-11-09 amendment, which
  include proofs about the lease and store protocol (ADR-003). Fix rounds
  on one symptom are counted separately (P-35); when the task counter and the symptom counter disagree, the
  stricter one wins.
- **One review.** Each PR gets one full review by a fresh reviewer. After a fix, the next review covers only the lines
  changed since, and what they affect.
- **New agents, not long ones.** A resumed agent keeps its model and sends its whole history again. Give a fix round or
  a second review to a new agent, with the brief, the open findings, and the diff.
- **Reviewer independence.** A review never runs on the model and context that produced the work.
  A sonnet implementation gets an opus review in a fresh context; so does an escalated
  opus implementation, the pairing recorded, and fable only for the
  high-stakes classes (P-40 Check, amended 2026-11-09). A reviewer gets the code and the principles, not the
  implementer's conclusions.
- **Glimmer implements, amended 2026-12-30 (owner).** Muse Glimmer may implement any task, and opus reviews it as it
  does sonnet's work. Glimmer never reviews. Until fresh reviewers are available, the coordinating session may be that
  reviewer; the PR then says that the context was not fresh and which corrections no one else has read. Work that
  the session wrote or rewrote itself, and privacy or identity work, waits for a fresh reviewer.
- **Fix, detect, or park, added 2026-12-30 (owner).** Every fault or finding gets one of the four labels of the lab's
  [reviewer rules](https://github.com/sensein/agent_skills/blob/main/agents/reviewer.md): fix now, detect and
  park, park, or nit. Implementers act on them the same way. senselab adds:
  - *fix now* includes a public shape that would have to change after a release;
  - *detect and park* adds the smallest check that reports the fault, and files one issue labeled `parked`; *park*
    files the issue and adds no code;
  - a *nit* goes on the nit list, not to the author. All nits are judged together at the end of the phase.
- **Every brief is a file with three headings**, implementer and reviewer briefs alike:
  - `## Principles`: P-31..P-40 by id, one line each; the other P-ids and ADRs the task touches; the test tier
    expected (`testing.md`); P-28 (no identifiers) and P-29 (serial, scoped tests; cluster limits); the
    reconciliation mark to check (P-39);
  - `## Checklist`: the per-commit checklist above, verbatim;
  - `## Files`: the exact files to read.

  No implementing or reviewing task is delegated without that brief. `scripts/check_brief.py` refuses a brief
  missing any of the three headings or whose checklist differs from this file's. The standing contracts are rendered
  from the tracked templates `scripts/data/briefs/{implementer,reviewer}.md` (`scripts/check_brief.py --render`), and a
  CI test holds the templates' checklist to this file's.
- **A review reports against the checklist.** The reviewer's report carries one line per checklist item marked
  `pass`, `fail` or `n.a.`, with evidence for each `pass` that a tool can give (for P-34, the output of
  `scripts/check_fixed_parameters.py`). A review without that table is returned, not read.
- **Parallelism.** Independent items fan out with `effort: low`, by default two agents at a time, and never more than
  three. Several agents on ORCD share the QOS cap (P-29). Agents never hold cluster waits; the main thread does.
- **Claims are verified before acting on them.** Before a fix round is dispatched on a blocking finding, the
  controller, or a haiku verifier, quotes `file:line` for it in the ledger line. A finding without a quoted
  location is not blocking.
- **Record the tier used.** Each PR notes the implementer and reviewer models, so escalation rates
  per task type can be measured and the table tuned.

## Process and engineering principles

The authoritative text of P-27..P-35. `principles.md` keeps their ids and stubs.

<a id="p-27"></a>
### P-27 Commit and push early and often
- **Status**: active
- **Statement**: Each unit of work is committed when done and pushed promptly. Work in progress
  stays visible on a branch with a PR. 2.x is built on the `2.x` branch. A change to an ADR's decision is a
  dated amendment (ADR-000).
- **Amended 2026-11-07**: Phase N code is on `2x/phase-N`, cut from the previous phase's head; spec work is on
  `2x/phase-N-spec`; both merge to `2.x`. [`STATE.md`](STATE.md) names the current pair. This replaces the
  docs-PR and code-PR pair (#617, #619) of Phase 1.
- **Source**: owner, 2026-10-30: "commit+push early often"; "in place on alpha". Amended by the
  owner, 2026-11-01: "are PRs being merged into a 2.x branch or to alpha? should be the former"; and
  decision D-7, "move specs to the docs PR" ([`decisions-2026-11-01.md`](decisions-2026-11-01.md)).
- **Check**: no local-only work older than a session.

<a id="p-28"></a>
### P-28 No identifiers leak
- **Status**: active
- **Statement**: No participant, subject or session identifier, no personal path and no site
  credential enters the repository, a spec, a test fixture, a commit message or a PR. Examples use
  synthetic identifiers.
- **Amended 2026-11-03**: nothing that can be committed (code, specs, tests, data files, commit
  messages, PRs) contains a local path or the content of a referenced local file. Local values live
  in a gitignored `references.local.yaml` at the repository root; tracked text uses only placeholder
  names (`${ORCD_GROUP_SCRATCH}`, `${CPU_PARTITION}`, `${AGENT_SCRATCH}`, …), which the committed
  `references.example.yaml` lists without values. A repository-relative path is not a local path.
  Synthetic examples use the generic account (`/home/user/a.wav`).
- **Source**: owner, 2026-10-30: "ensure no identifiers leak in"; owner, 2026-11-03: "separately create
  a gitignored file that can contain references, but anything that can be merged into a commit (such
  as a spec) should not contain path or content of file references".
- **Check**: the review checklist item for P-28, applied to every change by its reviewer. A hook is
  only a generic backstop and names nothing specific to one developer, machine or cluster: the
  participant-id hook, and a home-directory check (`/Users/<name>/`, `/home/<name>/`,
  `C:\Users\<name>\`, the generic accounts excepted; `~/<name>/`, the tool and cluster conventions
  `~/.cache`, `~/.local`, `~/.config`, `~/.ssh`, `~/.cargo`, `~/ffmpeg`, `~/orcd/scratch` and `~/orcd/pool`
  excepted).
  Amended 2026-11-07: the generic accounts are `user`, `runner` and `ec2-user`, the list
  `scripts/check_local_paths.py` holds; synthetic examples use `user`.

<a id="p-29"></a>
### P-29 Fast test cycles locally and on the cluster, within shared limits
- **Status**: active
- **Statement**: Tests run locally for fast cycles and on ORCD for GPU and scale. Agents running in
  parallel share both machines: scope test runs to what changed, run serially (never
  `pytest -n auto`), respect the cluster's partitions and QOS caps, and do no compute on login
  nodes.
- **Source**: owner, 2026-10-30: "for testing do local tests and on orcd to have faster cycles, but
  keep load across agents in mind, and orcd partitions in mind".
- **Check**: test jobs name a partition and resource class; concurrent agent jobs stay within the
  QOS cap.
- **Amended 2026-12-26**: the rules for one developer's machine and cluster (the shared local venv, what runs on which
  machine) are not project rules and are kept in that developer's own uncommitted instructions.

<a id="p-30"></a>
### P-30 Tests are tiered; benchmarks are separate
- **Status**: active
- **Statement**: Tests come in tiers (`testing.md`):
  - **logic**: behaviour, with small synthetic inputs and no models;
  - **contract**: generated from declarations;
  - **limits**: parameter boundaries with real backends;
  - **use case**: realistic end-to-end pipelines;
  - **env**: locked environments build and round-trip.

  Tests are short and named for the behaviour they check. Parametrisation enumerates meaningful
  cases, never encoded history. **Benchmarks** are a separate evaluation on public data, run as
  senselab pipelines with provenance and tracked over releases rather than gated as pass/fail.
- **Source**: owner, 2026-10-30: "many tests in current senselab are overly verbose or strangely
  parameterized ... some tests should just exercise logic, and some tests should exercise the limits
  of parameters and use cases. then there should be benchmarks as a separate evaluation with public
  benchmarks".
- **Check**: every test belongs to exactly one tier (marker). No test docstring narrates a
  measurement history (P-21). No parametrize id is a register number.

<a id="p-31"></a>
### P-31 Minimal verbosity for humans and agents
- **Status**: active
- **Statement**: Code, docstrings, comments, logs, errors and agent-facing text say each thing
  once, in the fewest exact words. Reasons and history live in `specs/`.
- **Source**: owner, 2026-10-30: "we want to make verbosity minimal for the human and any agent".
- **Check**: the development-time review (per-PR review role above) reads each change for verbosity and
  compacts it before commit; the exact-pattern id check blocks. No word lists, no model in CI.
  Amended 2026-11-01 (D-1, owner item 39): replaces the advisory CI prose review.

<a id="p-32"></a>
### P-32 Clean, robust, reusable, efficient code
- **Status**: active
- **Statement**: Code follows current best practice for clean, robust, reusable and efficient code:
  deep modules with thin surfaces, a functional core with an imperative shell, one implementation
  per concept, explicit types and errors, and no duplicated logic.
  - Performance problems are solved algorithmically, chosen for the cost model. That means
    vectorisation, streaming, batching, and concurrency for latency-bound work, not naive loops.
  - `utils/fastio.py` is the exemplar of that elegant, testable, robust algorithmic efficiency.
- **Source**: owner, 2026-10-30: "code itself should be clear to read and compact/efficient (think
  fastio code)"; "the fastio example was more about an elegant, testable, robust algorithmic
  efficiency instead of just writing for loops. the rest of the pieces should come from best
  practices in the field today for clean, robust, reusable, and efficient code".
- **Check**: ruff (including complexity), mypy strict on core, import-linter, a duplicate-code
  check, the scale ladder (P-33), and review against `engineering.md`.

<a id="p-33"></a>
### P-33 Profiling detects inefficiency at every scale
- **Status**: active
- **Statement**: Every module is measured at several scale points (one item, many items, a corpus,
  a long signal). Per-item time, memory, files and bytes must stay flat with scale, and profiles
  locate regressions.
- **Source**: owner, 2026-10-30: "profiling should detect inefficiencies at different scales".
- **Check**: the `benchmarks/scale/` ladder with per-item budgets as data; Scalene profiles on
  regression.
  Amended 2026-11-07: flat means per-item cost at 10⁴ items ÷ at 10² items ≤ `scale.flat_ratio`; the
  regression band is `scale.regression_band` per module. Both are data with derivations (P-17). Until
  Phase 3 Task 20 lands they do not exist, and a PR calls its scale behaviour unmeasured.

<a id="p-34"></a>
### P-34 Brittleness is always checked
- **Status**: active
- **Statement**: No change may rely on timing, ordering, one dataset, one host, one model's quirk, a
  magic number or a string match. Boundaries are exercised with bad input and injected faults, and
  failures are typed and isolated.
- **Source**: owner, 2026-10-30: "brittleness has to be checked for always".
- **Check**: property tests and fault injection in the logic tier; the PR checklist; review rejects
  special-casing.
  Amended 2026-11-07 (owner): no fixed parameters. A value that can vary by execution scenario (host,
  partition, storage, substrate) or pipeline — a poll interval, retry count or backoff, timeout, join
  wait, start budget, quantum, batch size, worker count, test slack — is config (execution profile,
  run config or data file) with its derivation where P-17 puts it, never a code constant.
  Execution is optimized before it is scaled: per-item cost and resources are measured, and quantum,
  batch and worker counts are chosen from the measurement, not from a fixed guess. Owner: "we don't
  want any fixed parameters. parameters should become configs as they can vary across execution
  scenarios and pipelines. what senselab and/or pydra should contain is to be able to optimize
  execution before scaling."
  Amended 2026-11-07 (form): an invariant is a unit conversion, a protocol constant bound to a format
  tag (ADR-006), or a mathematical identity, declared as `NAME: Final = ...  # invariant: <why it cannot
  vary>`. Anything with a unit of seconds, bytes, attempts, workers, items or polls is config. Test slack
  is read through the `slack` fixture (`packages/conftest.py`) from `tests/data/test_slack.yaml` beside the test
  package; values only tests read sit under that file's `tests:` section and are read through the `slack_tests`
  fixture. Specs name profile keys (`lease.record_attempts`), never identifiers in capitals.
  `scripts/check_fixed_parameters.py` fails pre-commit on a module-level numeric assignment (outside classes and
  functions) under `packages/*/src` whose name ends in `_S`, `_MS`, `_BYTES`, `_ATTEMPTS`, `_RETRIES`, `_WORKERS`,
  `_ITEMS`, `_POLLS`, `_BUDGET` or `_MODE`, or on a non-zero literal argument to `sleep`, `timeout=`, `wait(` or
  `join(`. `scripts/data/invariants.yaml` lists the declared invariants, each with its reason, and the sites still
  in code under `pending`, each naming the register entry that moves it to config (R-219) and the count of sites it
  admits in its file; a different count, or an entry that matches no site, fails too. A bare literal in an
  expression (the beat-bound factor 2) is outside the hook; ruff `PLR2004` sees it only in a comparison, and is on
  outside tests, scripts and tutorial notebooks.

<a id="p-35"></a>
### P-35 Agents break the system to raise standards, not to add brittleness
- **Status**: active
- **Statement**: Agents are used adversarially to break the system. Each break is resolved by an
  architectural change (an invariant, a type, a contract test, a lint rule, or a principle), never
  by a patch for the found case.
- **Source**: owner, 2026-10-30: "agents should be used to break system to set architectural
  standards not more brittleness".
- **Check**: each phase ends with an adversarial round. Findings are recorded with their
  architectural resolution, and case-only fixes are rejected.
  Amended 2026-11-01 (D-1): a resolution is a design rule, not a guard that chases one bypass. Guards
  are the design's (import-linter contracts, the identifier check, the fixture budget, the
  workflow-expression guard); spelling-based lints over in-repo bypasses and tests whose only job is
  to make another test exist are not added.
  Amended 2026-11-07: a symptom that survives a fix is a design question. Before a second fix round on
  the same symptom the controller writes in the ledger the measurement, the component, and why the first
  fix could not have changed it. The second round goes one tier up with that mechanism in its brief. A
  third round on one symptom is not dispatched without an owner-visible ruling.

<a id="p-39"></a>
### P-39 Concurrent 1.x work is reconciled, never lost
- **Status**: active
- **Statement**: 1.x work continues on `alpha` during the migration. Every change made after an
  area's last reconciliation is either ported into 2.x, folded into a profile, or dropped with a
  recorded reason. Recurring reconciliation tasks keep `migration-ledger.md` current.
- **Source**: owner, 2026-10-30: "there is some work still happening in senselab, so even if a
  current alpha commit is frozen, we will have to look at changes made from that commit to alpha and
  incorporate, so some tasks should do this at somepoint".
- **Check**: the reconciliation task runs at each phase start, before each use-case migration and
  before any 1.x deletion. Deletion is blocked while an area's mark lags `alpha`. Phase 5 exits
  only when every mark equals `alpha`.

<a id="p-40"></a>
### P-40 Agents are sized to the task and reviewed independently
- **Status**: active
- **Statement**: Each task is delegated to an agent whose model and effort fit it (cheaper tiers by
  default, escalating on failure), with a brief that carries the governing principles. Each result
  is reviewed by a different model and context before it is accepted. The roster in
  `engineering.md` is tuned from the recorded escalation rates.
- **Source**: owner, 2026-10-30: "also do model selection for subagents and subagent reviewers for
  each task to keep moving things at a good clip and also with principles of good code (as stored
  in principles) in tow".
- **Check**: each PR records its implementer and reviewer models, and they differ. Briefs cite
  P-ids and the checklist.
  Amended 2026-11-07: the reviewer runs in a fresh context; its model differs from the implementer's
  unless both are the top tier for a kernel item, and the PR says so. `scripts/check_pr_models.py` encodes
  exactly this, with the template's `Kernel item` line. The top tier is opus or
  fable: an opus+opus or fable+fable pairing is allowed on a kernel item only. Briefs take the three-heading form and
  reviews the checklist table set out under Rules above.
  Amended 2026-11-08 (owner): implementation and testing agents run on sonnet; the first review rounds run on
  opus; the final review before a merge runs on fable. Escalation after a second failure still moves an
  implementation one tier up. Reviews judge the mechanism against the invariant it serves, with tasks as evidence
  only, and a component on its second fix round gets a design review, not another scoped re-review. Owner:
  "sonnet use for implementation and testing subagents, opus for initial review iterations, and fable for final
  review".
  Amended 2026-11-09 (owner): fable is used only for the most important issues. The final review before a merge
  runs on opus in a fresh context. Fable reviews only these high-stakes classes: identity, privacy and security
  (anything that could put a user's identifier where another user can read it, UX-28/UX-57); a change to the
  wire, lease or store protocol or to an ADR's semantics; and the design review of a component on its second
  fix round. An opus+opus pairing outside a kernel item is allowed in a fresh context and is recorded in the
  ledger. Owner: "reduce fable usage except for the most important issues".
  Amended 2026-12-30: one full review replaces the first rounds and the final review of 2026-11-08, and a later one
  covers only the changed lines. A failure is one the change caused. Two agents at a time is the default, and three the limit.

### Light path for extra models

Owner, 2026-12-26: "use the light path for extra models". An extra model is a backend or model added to a task that
already ships.

- **It qualifies** when it changes no task, kernel, runtime, key, stored form or shared helper, and does not handle
  private information, redaction, or the identity of a person. Anything else takes the full process.
- **It needs:** its declaration, with models pinned by commit, a license record and stated limits; the generated
  contract tests; one run of the real model on a cluster, compared with 1.x where 1.x has it; the robustness check;
  and one review in a fresh context.
- **The review checks** those items and that no result can be silently wrong. A finding of that kind is fixed and
  checked by the controller. The rest goes to the register. There is no second round.
- **User scenarios** the core does not meet yet are not checked again per model.
- **It ships marked "not evaluated"** until results from a comparison exist (`evaluation.md`).
- **It does not block a release.** One that is not ready waits for the next.

## Pydra-move fence

`packages/senselab-core/tests/lint/pydra_move_fence_test.py` holds, per module, the senselab names it imports.
`locks.py`, `storage.py`, `execution/queue.py`, `execution/epoch.py`, `execution/supervisor.py` and
`worker_pipes.py` are planned to move their generic mechanism to pydra after Phases 4 and 5 (`route-b.md`, §4). A senselab type imported into one
of them makes that move larger, so a new import fails the test until it is added to the baseline with its reason. Dropping an import also fails, so the baseline stays exact.
The baseline is the state at 2026-11-16: locks 9, storage 11, queue 24, epoch 8, supervisor 5, worker_pipes 2.
Shrinking an entry is the goal; adding one needs a ruling.
