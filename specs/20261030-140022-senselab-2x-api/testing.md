# senselab 2.x testing and evaluation design

Status: draft. Principles: P-30 (tiers; benchmarks separate), P-21 (no rationale in code), P-29
(local plus cluster within shared limits), P-28 (no identifiers), P-22 (Python range).
The 3.10 tree walk (`ownership.py`) is exercised only by `worker-floor (3.10)` in CI; a developer on the
pinned `.python-version` (3.13) does not run that path locally.

## 1. What the 1.x suite tells us

These figures come from an audit of `src/tests` at alpha `11992c7d`. Counts were rechecked.

**Size**
- 8,068 tests in 423 files, about 151k lines. Triage holds 38% of the suite.
- Docstrings and comments are 14% of all lines, and up to 45% in some files.

**Parametrisation and markers**
- There are 280 uses of `@pytest.mark.parametrize` and no Hypothesis.
- Variations are mostly hand-written as separate near-duplicate test methods, with setup stacks
  copied between them.
- The markers (`slow`, `large_model`, `network`) are not registered and not deselected. CI runs
  everything, so the markers are labels, not gates.

**Where the verbosity comes from**
- **History in prose:** "this assertion is inverted from what it originally claimed"; spec and
  round ids in headers and file names (`*_r37_test.py`).
- **Measured magic numbers in logic tests:** `0.267125` s, an observed bounding box.
- **Config change-detectors:** `triage/config_test.py` asserts packaged defaults such as
  `pitch_floor_divisor == 1.5`.
- **Source-text greps** of worker scripts.
- **Large inline seeding:** a 1,107-line `conftest.py`.
- **About 3,000 `monkeypatch` uses.** `ensure_venv`, `subprocess.run` and `resolve_revision` are
  stubbed again and again.

**What 1.x does well**
- Synthetic signals generated inline.
- Per-test cache isolation.
- Real exception objects instead of doubles where a double had hidden a bug.

The 2.x suite keeps those and removes the rest by construction: the declarations in `design.md`
let most tests be generated rather than written.

## 2. Tiers

Every test belongs to exactly one tier, by marker. Markers are registered and `--strict-markers` is
on. The default run is `-m logic`; contract, limits, use case and env are deselected unless a run names them.

| Tier | Marker | Exercises | Inputs | Runs where | Gate |
|---|---|---|---|---|---|
| **Logic** | `logic` (default) | Behaviour of code: data types, identity and keys, params validation, planner decisions, graph semantics, decision rules, codecs | small synthetic signals; the `fake` stack | every PR on Python 3.13, Colab's default (`scripts/data/default_python.yaml`; owner items 54, 55), from a core-only install (`core-only` job, `-m "(logic or contract) and not model"`); 3.11–3.14 nightly and on a PR labelled `full-matrix`; worker tests on the 3.10 floor from the built wheel (`worker-floor`) | blocking |
| **Contract** | `contract` | Every declared task, backend, env and profile meets the framework contract | declarations | every PR (`-m "logic or contract"`, `core-only` on 3.13, and 3.11–3.14 nightly and on `full-matrix`; worker contract on 3.10) | blocking |
| **Limits** | `limits` | Parameter boundaries and edge inputs against real backends | synthetic edge signals + 3–4 shared fixtures | GitHub: limits that need no model, nightly and on a PR carrying the `limits` label (`-m "limits and not model"`). ORCD only, submitted from a pinned SHA: every limit that loads a model or needs a backend env, and the GPU subset | blocking for touched backends |
| **Use case** | `usecase` | One realistic end-to-end pipeline per use case | small public or synthetic recordings with licenses recorded | ORCD only, submitted from a pinned SHA; never in GitHub CI, on a PR, a label or nightly (H-R54, P2-33) | blocking for release |
| **Env** | `env` | Each locked env builds, imports the worker runtime and round-trips every data type | lock files | GitHub: the model-free release-gate packaging build on every PR (`core-env`, `-m "env and not slow and not model"`), which builds wheels and a venv of the senselab distributions and no backend env. ORCD only: every backend env build, per-lock builds for changed locks, full builds weekly | blocking for that env |
| **Benchmark** | not pytest | Accuracy and speed on public data, tracked over releases | public benchmark subsets and full sets | CPU smoke (<15 min) on PRs touching a task and nightly (not yet in CI); GPU smoke weekly on ORCD; full per release on ORCD | tracked, not pass/fail; regressions beyond a band open an issue |

**Site profile for model, env and GPU runs (P-42).** Senselab packages no site profile, so a run that selects the `model`, `large_model` or `gpu` marker (`-m "... and model"`) refuses to collect unless `SENSELAB_TEST_PROFILE` names a site profile file (a pytest usage error naming the variable); an ad hoc run that does not select those tiers skips such a test instead. ORCD model, backend-env and GPU runs therefore export `SENSELAB_TEST_PROFILE=<the group's site profile>` and optionally `SENSELAB_ENV_ROOT=<scratch>`; the profile is loaded untouched.

Within limits and use cases, sub-markers `gpu`, `network` and `slow` select hardware and runtime.
Both tiers are deselected by default, as are contract and env: the PR command is `-m "(logic or contract) and not model"`.

The sub-marker `model` marks a test that loads weights or needs a backend env. It goes only with `limits`, `usecase` or `env` (`packages/conftest.py`), and no GitHub job selects it (`ci_tiers_test.py`): GitHub CI runs logic, contract and model-free limits, and runs no model, for review or otherwise (P2-33).

## 3. Logic tests: write less, generate more

**Generated contract tests**

For each declared task, backend, env and profile, one generic suite checks:
- Params schema round-trip, unknown key rejected with a suggestion, defaults valid;
- the output type matches the declaration, and the output survives JSON and array serialisation;
- the logical key ([ADR-002](adr/ADR-002-identity-v2.md)) is deterministic and portable: the same
  inputs give the same key on every platform in the CI matrix. The key changes when each logical
  component changes. It does not change when an execution-context field or placement field
  changes (env lock, numerics class, decoder, batch size, device, partition);
- early cutoff (I-5): an upstream change that yields identical output leaves downstream keys
  unchanged;
- the reuse policy: `exact` rejects a context mismatch, `equivalent` with no measurement behaves
  as `exact`, and `tolerant` accepts and labels the result;
- graph documents round-trip and validate; a list wired to an item port without `map` is a type
  error (ADR-001);
- provenance is emitted with the required fields;
- a license record exists, and a missing one raises under the default policy;
- `Absent` and failure are distinguished, and only content-caused `Absent` is read back from the
  cache (I-6);
- `describe()` produces a valid JSON Schema.

A new task gets this suite by being declared. These tests are generated by one parametrised
module over the registry, with ids equal to the task, backend or profile name.

Amended 2026-12-26 (PR #862, on #839): the rule for a task's declared `input_forms` is now "at least two distinct
formed values when the inputs differ". The harness refuses a form only when the generated inputs on a port differ and
the formed values are one, which is the vacuous batch; a form that quantises time may still merge some items.

**Property-based tests** (Hypothesis) for generic signal tasks and core algebra:
- resampling preserves duration and band-limited content;
- gain and channel-order invariances;
- silence yields zero or `Absent` where declared;
- span algebra laws (union and intersection associativity, clipping to extent);
- `TimeMap` composition and inversion;
- identity hashes ignore container format and are stable across numpy versions.

**Bad input at every boundary** (P-34). Each kernel and runtime boundary is exercised with: empty input, the
wrong type, NaN and inf, a negative value, an oversize value, a non-UTF-8 path, a symlink out of the root, a
truncated file, a concurrent writer, and `ESTALE` or `ENOENT` in the middle of the call. Backends add the edge
set in §4.

**Example tests** for decision logic: small tables, one row per behaviour.
- Ids describe the behaviour (`"short_vowel_routes_to_review"`), never a register or round number.
- Real-world anecdotes that found a bug become a behavioural row plus a benchmark case, not a
  pasted transcript.

**The `fake` stack**
- A registered backend stack that returns typed outputs derived from the input identity.
- It has a **declared fault model** that logic tests parametrise over: dependence on batch-mates,
  nondeterminism, failure on a single item, OOM, a crash mid-batch, and latency. Planner and
  executor tests therefore exercise I-3, the fault taxonomy and scheduling fairness
  (`execution.md` §3), not only the happy path.
- It replaces the monkeypatch stacks: logic tests of pipelines, the planner and executors run on
  the fake stack through the same registry users use.
- Model resolution is a seam, not a fixture: tests construct `Resolver(cache_dir=, hub=, cache_root=)` and
  `ResultStore(equivalence=)` with the stand-ins they need. There are no `no_hub` or `fake_env` fixtures.
- Patching senselab internals is forbidden in 2.x tests, except the interruption fault model below.
  - **Faults are injected at the `os` boundary** through the helpers in `syscall_faults_fixture`, so the
    code under test runs unchanged and meets the error at the call real storage fails at.
  - **Interruption fault model (child process only).** Shutdown tests substitute the `to_wire` and
    `_wait_exit` steps, in a spawned child and never in the pytest process, to deliver `SystemExit`,
    `KeyboardInterrupt`, a late exit notification or a concurrent `close()` at that step. The boundaries
    are a declared list, `shutdown_schedule_fixture.BOUNDARIES`.
  - **An AST guard enforces it:** `tests/lint/internal_patches_test.py` sweeps `packages/*/tests` and fails on
    `monkeypatch.set*`/`delattr`, `setattr`/`delattr` or an attribute assignment reached from a `senselab*`
    name, and checks that every `BOUNDARIES` name resolves and that an undeclared one is refused.
- **Every probe bounds itself, whatever the code under test does** (H-R37). A source standing in for an
  endless one is finite: `bounded_probe_fixture.FiniteSource` serves the declared size plus 1 MiB and then
  raises. A probe that writes through code under test runs in a child (`run_bounded`) under
  `RLIMIT_FSIZE`, `RLIMIT_AS` where the platform accepts one (macOS refuses a limit below the current
  mapping) and a timeout. The A-20 probe once wrote 129 GB when run at a commit without the fix; with
  both it is bounded at any commit. Planted symlinks point only into the probe's own scratch directory.

## 4. Limits and use-case tests

**Limits**
- Generated from the declared `Params` ranges and input types, then run on a real backend.
- Each backend runs the generic edge set:
  - empty, one-sample and shorter-than-window input;
  - silence, clipping, DC offset;
  - each supported sample rate and channel layout;
  - long input that forces chunking;
  - each supported device class;
  - each declared stack.
- It also runs boundary values of each `Params` field (min, max, each enum member).
- Assertions are on type, shape, ranges, determinism (same identity gives the same result) and
  agreement across stacks under the run config's thresholds (P2-95; amended 2026-11-10, P3-46). Never on exact model scores.
- **Identity contracts on real backends:**
  - **perturbation (I-1):** perturb every undeclared source (env vars, other profile keys, cache
    roots); the output must not change;
  - **batch invariance (I-3):** batch of 1 against mixed-length batches, compared under the run
    config's thresholds (amended 2026-11-10, P3-46); otherwise the backend must declare itself not batch-invariant;
  - **service attestation (I-8):** restarting a service with a new config changes keys;
  - **cross-context equivalence (P-38):** the limits tier runs each backend in every context of the
    CI and ORCD matrix (platform, device class, precision). Agreement under the run config's thresholds is
    recorded as `equivalence-evidence` and regenerated into the packaged equivalence table (`equivalence@4.0`,
    `runtime/equivalence.py:1-7`); this is the data `equivalent` reuse relies on (amended 2026-11-10, P3-46; the
    tolerance profiles are retired);
  - **verify sampling:** a run with `verify: k` recomputes k% of cross-context hits. Agreements are
    recorded and disagreements are reported against the equivalence class.
- **Version-bump check (contract test):** a change to a task's or backend's implementation at its recorded
  version fails until it is bumped or re-recorded with `--output-unchanged` (ADR-002, ADR-006 amendment 2026-12-13).
- **Format migrations:** every reader has a test that reads the previous major format (ADR-006).
- Non-audio signals use generators (synthetic ECG and accelerometry, for example NeuroKit2's MIT
  simulators) for the same edge set.

**Use cases**
- One per row of `use-cases.md` §1 that 2.0 supports: for example clinical voice screening,
  conversation turn-taking, and a video → audio → text chain.
- Each is a small pipeline over a few recordings with licenses recorded.
- They assert that the pipeline completes, that outputs are schema-valid, that provenance is
  complete, and that plan hashes are stable.
- They double as the 2.x tutorials, so tutorials are tested by construction.

**Parity tests (migration only)**
- `tests/parity/` compares 1.x and 2.x outputs per ported task, under the run config's thresholds
  (`design.md` §6; amended 2026-11-10, P3-46).
- They are deleted, along with the 1.x code, in Phase 5.

## 5. Where and how tests run (P-29)

**Local**
- `uv run --no-sync pytest` runs logic tests in under a few minutes on a laptop, serially, scoped to the
  package changed. `--no-sync` because a plain `uv run` re-syncs the shared venv (P-29).
- `uv run --no-sync pytest -m limits -k <backend>` runs one backend's limits.
- The nightly job is `2x-nightly.yaml` on the default branch (`alpha`), which checks out `2.x`: GitHub runs `schedule` workflows only from the default branch. It calls `2x-tests.yaml@2.x` with `ref: 2.x` (every PR job) and runs `limits and not model`.
- A test that builds a wheel or sdist, creates a venv or installs from an index carries `network`
  beside its tier, so `-m "not network"` runs none of them. The release-gate and packaging ones
  (`packages/senselab-core/tests/release_gate_test.py`) run in the
  `core-env` CI job with `-m "env and not slow"`; the full gate over a real tagged build
  (`slow`) runs on ORCD.

**ORCD**
- GPU limits, use cases and env builds run as submitted jobs from a pinned checkout, on the
  partition named by the test profile.
- They use typed GPUs, preferring H100. Concurrency is bounded by the QOS cap shared across
  agents. Nothing runs on login or remote-control nodes.
- The evidence harness is `benchmarks/exit/orcd/` (route-B S1c). A campaign submits `step-prepare.sh` first and every
  other step with `--dependency=afterok:` on it: the prepare job saves the build of the git dependencies in
  the shared cache (`GROUP_UV_CACHE`, else `$WORK_ROOT/uv-cache`); each job still runs its own `uv sync`, which reads that
  warm cache; concurrent syncs over a cold cache each wait on uv's cache lock and fail at its 300 s timeout. The prepare
  job also expands the site profile's variables and fits each class's time to its partition, so a bad profile fails
  one short job instead of every job of the campaign.
- Per-test bounds (`--timeout`, which replaces the tier budgets of `tier_budgets.json`; a test's own `timeout` mark
  wins): 120 s for model-free tests, 300 s for GPU model tests. A model-free test on a CPU node finishes in seconds,
  and its slowest steps are worker starts and lease waits of a few seconds each, so 120 s ends a hang in two minutes
  instead of the 700 to 900 s tier budgets. The slowest GPU model test measured on an H100 was 163 s (a vLLM
  attestation test, `tier_budgets.json`), under 300 s with the envs built and the model cache warm. Two tests keep
  their own longer marks because each starts a cold vLLM server inside it: `services_gpu_test` and
  `vllm_server_gpu_test` (multiples of their 1800 s start-up timeout). The CPU-node model tiers of `step-5.sh` keep
  the tier budgets, since each of their tests loads a model on the CPU (229.67 s measured, `tier_budgets.json`).
- `pool.no_progress_s` in the job's profile copy is set inside the per-test bound (240 s against 300 s on GPU), so a
  stalled pool fails with `NoProgress` naming its classes before pytest-timeout kills the test without it. The CPU
  model tiers keep 600 s inside their 700 s budget.

**Cadence** (the same table drives `benchmarks.md` §5)

| When | What |
|---|---|
| every PR | `pre-commit`; logic + contract, model-free, on 3.13 (3.11–3.14 on a PR labelled `full-matrix`) from a locked core-only install (`uv sync --locked`), with import contracts and per-distribution sdist-to-wheel builds (`core-only`); the code-version record test (`code_versions_record_test.py`, in `senselab-lean` and pre-commit); the implementer and reviewer models differ (`pr-models`, `scripts/check_pr_models.py`); the model-free release-gate packaging tests (`core-env`); the execution, kernel and lint tests with the `pydra` extra, on 3.13 alone (`core-pydra`); the senselab package's tests from an install without extras (`senselab-lean`); worker logic, env and contract tests on 3.10 (`worker-floor`, the one job that does not install from `uv.lock`: the lock requires Python 3.11 or later, so a locked 3.10 constraints file is a follow). A guard test (`ci_tiers_test.py`) refuses any other unlocked install. Not yet in CI: per-lock env builds, CPU smoke benchmarks (<15 min) when a task is touched |
| label on a PR (`limits`) | model-free limits only, on 3.13 (`core-limits`); never use cases (H-R54) |
| nightly (`schedule`, `workflow_dispatch`; `2x-nightly.yaml` on `alpha`) | every PR job against `2.x` with the 3.11–3.14 matrix, and `limits and not model` on 3.13. No use case and no model test: those are ORCD. Not yet in CI: the scale ladder (`benchmarks/scale`, P-33), CPU smoke benchmarks, and 3.15 and the release-tagged-merge trigger of owner item 54 |
| every pushed SHA on a task or backend change (ORCD) | the model, backend-env and GPU tiers the change touches, and the use cases, submitted from a pinned SHA; the job exports `SENSELAB_TEST_PROFILE=<the group's site profile file>` and, so env trees persist between jobs, `SENSELAB_ENV_ROOT=<scratch>` |
| weekly (ORCD) | GPU smoke benchmarks; core CPU benchmark suite; full env builds; use cases |
| per release (ORCD) | full benchmarks; GPU limits |

**Forbidden in 2.x tests.** Enforced today: patching senselab internals (`tests/lint/internal_patches_test.py`),
a missing or doubled tier marker (`packages/conftest.py`, `tier_hook_test.py`), the CI cadence
(`ci_tiers_test.py`), real participant identifiers (`scripts/check_participant_ids.py`, P-28) and the fixture
budget (`scripts/check_fixture_budget.py`). The rest of the list is not yet enforced by a lint:
- spec, register or round ids in names, files or headers;
- history narratives ("used to", "originally");
- exact model-output floats in logic tests;
- asserting packaged config defaults;
- grepping source text;
- autouse fixtures that assert;
- `getfixturevalue` string parametrisation;
- single-element parametrize;
- unregistered markers;
- network in unmarked tests;
- real identifiers (P-28).

**Policy checks that were AST tests** (layering, revision pinning, network guard) become lint
rules in `scripts/check_*.py` or import-linter config. They are short, with allowlists as data
files, not essays.

## 6. Benchmarks (separate evaluation)

**Structure**
- Benchmarks live in `benchmarks/`, outside pytest, and are senselab pipelines.
- Each benchmark is a dataset adapter for a public dataset, a pipeline under test, and a **metric
  task**. Metrics (WER, DER, EER, F1, MAE, …) are declared, versioned senselab tasks whose
  implementations are checked against the reference harness for that benchmark (for example the
  HF Open ASR normaliser, the pyannote metrics, PhysioNet scorers).
- Results go to a benchmark store with full provenance (model identity, env, stack, hardware,
  plan hash) and are tracked across releases. A regression beyond a measured band opens an issue
  rather than failing CI.
- Every measured number that 1.x asserted in tests becomes a benchmark case with a band.
  Examples: speaker-count ceilings, degradation-suite detections, device parity, ASR WER on AMI,
  classifier level baselines.

**Suites:** smoke and full, on the cadence in section 5.
- Gated or credentialed datasets run only where access is held, and their derived results are
  published only as their terms allow.

The dataset choices per task and modality are in [`benchmarks.md`](benchmarks.md). It records each benchmark's license and access terms, which results may be published, reference scorers, smoke subsets, and cadence.

## Test data

Toy fixtures in the repository versus versioned data pulled from public sources follow
[`docs.md`](docs.md) (data policy). The same manifest and fetch serve use-case tests, benchmarks
and docs.

## Amendments 2026-11-02 (Phase 2 spec pass)

- **Tolerance profiles are keyed by task and backend** (P2-87; §4, cross-context equivalence; ADR-002 amendment
  2026-11-02). A backend serving two tasks has two profiles. The limits tier writes each to its own
  `(task, backend)` profile.
- **Parity of speaker labels is taken under the optimal one-to-one time-overlap mapping** (P2-89; §4, parity tests; P2-41). Diarization labels are arbitrary names, so a permutation of
  them is not a difference. The 2.x and 1.x labels are matched by the assignment that maximises agreement, as in
  DER scoring; a speaker left unmatched on either side is a mismatch. A label-assignment regression that a
  permutation-blind comparison would mask is still caught by the unmatched count.
- **Format migrations** (§3, "every reader has a test that reads the previous major format"): before the first 2.x
  release a major bump has no previous-major reader, and the test is that the retired format is refused with a
  typed error naming the migration statement (ADR-006 amendment, P2-44).

## Amendment 2026-11-09 (owner): time in tests

Owner: "aren't timing tests very brittle since they are dependent on resources they run on".

- A logic or contract test never asserts a wall-time magnitude or a ratio of wall times. Such a figure depends on
  the runner's load, CPU and disk, so the test fails without a code change.
- Logic that depends on time passing (leases going stale, peer waits, presence refresh, retries, dead-holder
  detection, per-request wall attribution) is tested with an injected clock: the code reads time through a clock
  passed in, production passes the real monotonic clock, and the test advances it. Avoiding a brittle test
  overrides the cost of the seam: any test whose outcome depends on real elapsed time gets an injected clock or is
  removed (owner: "brittleness should still override").
- Real durations, throughput and contention are measured only on controlled hardware (the ORCD benchmark and
  ladder runs on typed resources) and are recorded, not used as pass/fail gates.
- A complexity bound is asserted by counting operations at two sizes, not by timing them.
- Existing tests that assert walls or rely on sleeps with slack are converted now, in a dedicated task, not left
  until their area is next touched.

## Amendment 2026-11-10 (Phase 3 spec pass, Task 22a)

- **Agreement is the P2-95 comparisons, in every tier** (P3-46). Where §4 said "measured tolerance", "tolerance
  profile" or "within tolerance" it now says the run config's thresholds: two outputs agree when their hashes are
  equal, or leaf by leaf when each leaf is `exact` or within `numpy.isclose` of a named threshold
  (`runtime/compare.py:1-7`; `runtime/data/comparison.yaml:1-8`). The thresholds are configuration values with written
  derivations and are never fitted from calibration data (ADR-002 amendment 2026-11-02). This supersedes the 2026-11-02
  amendment above that keys tolerance profiles by task and backend: the profiles, `scripts/generate_tolerance.py` and
  `runtime.tolerance` are retired (ADR-002 amendment 2026-11-02), and the parity of speaker labels (P2-89) is the
  `match_labels` rule of the comparison table.
- **Python 3.13 is the default of every PR job but `worker-floor`, which runs 3.10, and of the pinned interpreter** (`.python-version:1`;
  `.github/workflows/2x-tests.yaml:57`, `:74`, `:138`). The 3.11 to 3.14 matrix runs only on the nightly and on a PR
  labelled `full-matrix` (`2x-tests.yaml:74`). This restates §2 and §5 and changes no rule.
- **`core-pydra` carries the execution tests under Route A.** Running a plan needs the `pydra` extra
  (`runtime/execution/run.py:941-942`), so the tests that run plans cannot run in `core-only`, which installs
  `senselab-core` without it (`2x-tests.yaml:88`). `core-pydra (3.13)` installs the extra from `uv.lock` and runs
  `packages/senselab-core/tests/runtime/execution`, `tests/kernel` and `tests/lint` with
  `-m "(logic or contract) and not model"` (`2x-tests.yaml:110-127`). It runs on 3.13 only; the matrix does not cover
  pydra.
- **Site profile for model, env and GPU runs.** Checked against the code: `SENSELAB_TEST_PROFILE` is
  `PROFILE_VARIABLE` in `packages/conftest.py:94`; a model or GPU test is skipped without it
  (`conftest.py:132`). §2 and the cadence row already say so; nothing to add.
