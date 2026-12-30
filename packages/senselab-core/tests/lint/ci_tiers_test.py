"""The CI cadence for the test tiers: what a PR, the `limits` label and the nightly run select; the rest is ORCD."""

import fnmatch
import importlib.util
import json
import math
import re
import shlex
import sys
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml
from _pytest.mark.expression import Expression

REPO = Path(__file__).resolve().parents[4]
WORKFLOW = REPO / ".github" / "workflows" / "2x-tests.yaml"
NIGHTLY_WORKFLOW = REPO / ".github" / "workflows" / "2x-nightly.yaml"
PR_MODELS_WORKFLOW = REPO / ".github" / "workflows" / "2x-pr-models.yaml"
PR_EVENTS_WORKFLOW = REPO / ".github" / "workflows" / "2x-pr-events.yaml"
WORKFLOWS_2X = sorted((REPO / ".github" / "workflows").glob("2x-*.yaml"))
PYPROJECT = REPO / "pyproject.toml"
BUDGETS = REPO / "packages" / "senselab" / "tests" / "data" / "tier_budgets.json"
TIMEOUTS = REPO / "packages" / "senselab" / "tests" / "data" / "ci_job_timeouts.json"
TIERS = ("logic", "contract", "limits", "usecase", "env")
EVERY_PR, ON_LABEL, NIGHTLY = "every_pr", "on_label", "nightly"
LABEL = "limits"


def _commands(run: str) -> list[list[str]]:
    """The shell commands of a ``run`` block, line continuations joined, as argument lists."""
    joined = run.replace("\\\n", " ")
    out = []
    for line in joined.splitlines():
        try:
            out.append(shlex.split(line))
        except ValueError:
            continue
    return out


def _marker(args: list[str]) -> str | None:
    return next((args[i + 1] for i, a in enumerate(args) if a == "-m" and i + 1 < len(args)), None)


def package_selections(workflow: str) -> list[tuple[str, str | None, str]]:
    """``(job, -m expression, job condition)`` for each ``pytest`` command that runs a path under ``packages``."""
    selections = []
    for name, job in yaml.safe_load(workflow).get("jobs", {}).items():
        for step in job.get("steps", []):
            for argv in _commands(step.get("run", "")):
                if not any(Path(a).name == "pytest" for a in argv):
                    continue
                args = argv[1:]
                marker = _marker(args)
                paths = [a for a in args if not a.startswith("-") and a != marker]
                if any(p == "packages" or p.startswith("packages/") for p in paths):
                    selections.append((name, marker, str(job.get("if", ""))))
    return selections


def workspace_members() -> dict[str, tuple[str, frozenset[str]]]:
    """Each workspace distribution: the directory under ``packages`` holding it, and the members it depends on."""
    members = {}
    for pyproject in [PYPROJECT, *sorted((REPO / "packages").glob("*/pyproject.toml"))]:
        document = tomllib.loads(pyproject.read_text())
        sources = document.get("tool", {}).get("uv", {}).get("sources", {})
        needs = frozenset(name for name, source in sources.items() if source.get("workspace"))
        members[document["project"]["name"]] = (f"packages/{document['project']['name']}", needs)
    return members


def _installs(argv: list[str], members: dict[str, tuple[str, frozenset[str]]]) -> set[str]:
    """The workspace members a ``uv sync`` or a wheel ``uv pip install`` installs, their dependencies included."""
    if argv[:2] == ["uv", "sync"]:
        named = {argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--package"}
        chosen = named or set(members)
    elif argv[:3] == ["uv", "pip", "install"]:
        chosen = {Path(a).name.split("-")[0].replace("_", "-") for a in argv if a.endswith(".whl")}
    else:
        return set()
    while missing := {need for name in chosen for need in members[name][1]} - chosen:
        chosen |= missing
    return chosen


def uninstalled_paths(workflow: str) -> list[tuple[str, str]]:
    """``(job, path)`` for each ``pytest`` path under ``packages`` outside every member the job installs."""
    members, found = workspace_members(), []
    for name, job in yaml.safe_load(workflow).get("jobs", {}).items():
        commands = [argv for step in job.get("steps", []) for argv in _commands(step.get("run", ""))]
        installed = set().union(*(_installs(argv, members) for argv in commands))
        roots = [members[member][0] for member in installed]
        for argv in commands:
            at = next((i for i, a in enumerate(argv) if Path(a).name == "pytest"), None)
            if at is None:
                continue
            args = argv[at + 1 :]
            values = {args[i + 1] for i, a in enumerate(args) if a in ("-m", "-p", "-k") and i + 1 < len(args)}
            paths = [a for a in args if a.startswith("packages") and a not in values]
            found += [(name, p) for p in paths if not any(p == r or p.startswith(f"{r}/") for r in roots)]
    return found


def pytest_paths_outside_packages(workflow: str) -> list[tuple[str, str]]:
    """``(job, path)`` for each path a ``pytest`` command in the workflow runs that is not under ``packages``."""
    found = []
    for name, job in yaml.safe_load(workflow).get("jobs", {}).items():
        for step in job.get("steps", []):
            for argv in _commands(step.get("run", "")):
                at = next((i for i, a in enumerate(argv) if Path(a).name == "pytest"), None)
                if at is None or "install" in argv[:at]:
                    continue
                args = argv[at + 1 :]
                values = {args[i + 1] for i, a in enumerate(args) if a in ("-m", "-p", "-k") and i + 1 < len(args)}
                paths = [a for a in args if not a.startswith("-") and a not in values]
                found += [(name, p) for p in paths if p != "packages" and not p.startswith("packages/")]
    return found


class _Names:
    """A marker-expression matcher that is true for the marker names it holds."""

    def __init__(self, *names: str) -> None:
        self.names = frozenset(names)

    def __call__(self, name: str, /, **_: str | int | bool | None) -> bool:
        return name in self.names


def tiers_of(marker: str | None) -> set[str]:
    """The tiers a ``-m`` expression selects; no expression selects them all."""
    if marker is None:
        return set(TIERS)
    expression = Expression.compile(marker)
    return {t for t in TIERS if expression.evaluate(_Names(t))}


def admits_model(marker: str | None) -> bool:
    """Whether a ``-m`` expression selects a test that carries `model` beside any tier."""
    if marker is None:
        return True
    expression = Expression.compile(marker)
    return any(expression.evaluate(_Names(t, "model")) for t in TIERS)


def cadence(workflow: str) -> dict[str, set[str]]:
    """The tiers selected on every PR, on a PR carrying the `limits` label, and nightly.

    A job with no condition, or one that only checks the PR is not a draft, runs on every PR and every night. A job
    whose condition names the schedule runs nightly; one whose condition names the PR's labels runs on that label.
    """
    when: dict[str, set[str]] = {EVERY_PR: set(), ON_LABEL: set(), NIGHTLY: set()}
    for _job, marker, condition in package_selections(workflow):
        tiers = tiers_of(marker)
        gated = False
        if "'schedule'" in condition:
            when[NIGHTLY] |= tiers
            gated = True
        if "labels" in condition and f"'{LABEL}'" in condition:
            when[ON_LABEL] |= tiers
            gated = True
        if not gated:
            for key in when:
                when[key] |= tiers
    return when


def default_tiers(pyproject: str) -> set[str]:
    """The tiers a bare ``pytest`` selects under the ``addopts`` of the pytest configuration."""
    addopts = shlex.split(tomllib.loads(pyproject)["tool"]["pytest"]["ini_options"].get("addopts", ""))
    return tiers_of(_marker(addopts))


def _workflow(*jobs: tuple[str, str]) -> str:
    """A workflow with one job per ``(-m expression, condition)``; an empty condition means no ``if``."""
    out = {}
    for i, (marker, condition) in enumerate(jobs):
        step = {"run": f"pytest packages -m '{marker}'"}
        out[f"job{i}"] = {"steps": [step], **({"if": condition} if condition else {})}
    return yaml.safe_dump({"jobs": out})


NIGHTLY_IF = "github.event_name == 'schedule'"
LABEL_IF = "contains(github.event.pull_request.labels.*.name, 'limits')"


@pytest.mark.logic
def test_a_pull_request_runs_logic_and_contract_and_nothing_slower() -> None:
    """The jobs with no schedule or label condition select logic and contract, and neither limits nor use cases."""
    every_pr = cadence(WORKFLOW.read_text())[EVERY_PR]
    assert {"logic", "contract"} <= every_pr
    assert not {"limits", "usecase"} & every_pr


@pytest.mark.logic
def test_limits_without_a_model_run_on_the_label_and_nightly_and_use_cases_nowhere_in_github() -> None:
    """The `limits` label runs limits; the nightly workflow runs limits too; no GitHub job selects a use case."""
    assert "limits" in cadence(WORKFLOW.read_text())[ON_LABEL]
    nightly = package_selections(NIGHTLY_WORKFLOW.read_text())
    assert nightly and all(tiers_of(marker) == {"limits"} for _job, marker, _if in nightly)
    for path in WORKFLOWS_2X:
        assert "usecase" not in cadence(path.read_text())[NIGHTLY] | cadence(path.read_text())[ON_LABEL]


@pytest.mark.logic
def test_no_github_job_selects_a_test_that_loads_a_model() -> None:
    """Every `pytest` selection in a 2.x workflow excludes `model`: model, backend-env and GPU tests run on ORCD."""
    selections = [
        (path.name, job, marker) for path in WORKFLOWS_2X for job, marker, _if in package_selections(path.read_text())
    ]
    assert selections
    assert [s for s in selections if admits_model(s[2])] == []


@pytest.mark.logic
def test_the_env_tier_runs_on_every_pr() -> None:
    """The release-gate and packaging tests of the `env` tier run on every PR."""
    assert "env" in cadence(WORKFLOW.read_text())[EVERY_PR]


@pytest.mark.logic
def test_the_nightly_workflow_runs_on_a_call_a_dispatch_and_a_full_matrix_branch_push() -> None:
    """The nightly runs when called with a ref, on dispatch and on a `2x/full-matrix/` push; it holds no schedule."""
    nightly = yaml.safe_load(NIGHTLY_WORKFLOW.read_text())
    triggers = nightly.get("on", nightly.get(True))
    assert "schedule" not in triggers and "workflow_dispatch" in triggers
    assert triggers["push"]["branches"] == ["2x/full-matrix/**"]
    assert triggers["workflow_call"]["inputs"]["ref"]["default"] == "2.x"
    called = nightly["jobs"]["pr-jobs"]
    assert called["uses"] == "./.github/workflows/2x-tests.yaml" and "if" not in called
    assert called["with"]["ref"] == "${{ inputs.ref || github.sha }}"
    assert "ref" in _called_inputs()


def _cross_ref(uses: str) -> bool:
    """Whether `uses` names a workflow of this repository at another ref."""
    return uses.startswith("sensein/senselab/")


def _called_inputs() -> dict[str, Any]:
    """The inputs 2x-tests.yaml declares under `workflow_call`."""
    tests = yaml.safe_load(WORKFLOW.read_text())
    return dict((tests.get("on", tests.get(True)))["workflow_call"]["inputs"])


@pytest.mark.logic
def test_every_reusable_workflow_a_job_calls_is_local_and_accepts_what_it_is_passed() -> None:
    """A called workflow is local and declares every input passed; another ref of this repository is refused.

    GitHub validates a referenced workflow when it parses the caller, and actionlint cannot see a remote one.
    """
    for path in sorted((REPO / ".github" / "workflows").glob("*.yaml")):
        for name, job in (yaml.safe_load(path.read_text()).get("jobs") or {}).items():
            uses = job.get("uses")
            if not uses:
                continue
            assert not _cross_ref(uses), f"{path.name}:{name} calls {uses}"
            if uses.startswith("./"):
                callee = yaml.safe_load((REPO / uses[2:]).read_text())
                declared = (callee.get("on", callee.get(True)))["workflow_call"].get("inputs", {})
                assert set(job.get("with", {})) <= set(declared), f"{path.name}:{name} passes inputs {uses} lacks"


@pytest.mark.logic
def test_a_cross_branch_reference_to_a_workflow_of_this_repository_is_found() -> None:
    """The check's own predicate: a `sensein/senselab/...@ref` reference is not local."""
    assert _cross_ref("sensein/senselab/.github/workflows/2x-tests.yaml@2.x")
    assert not _cross_ref("./.github/workflows/2x-tests.yaml")
    assert not _cross_ref("actions/checkout@v5")


@pytest.mark.logic
def test_the_nightly_limits_refs_come_from_the_plan_and_no_job_names_a_branch() -> None:
    """The limits matrix is the plan job's output; a checkout names the input ref or the matrix, no literal."""
    nightly = yaml.safe_load(NIGHTLY_WORKFLOW.read_text())
    assert nightly["jobs"]["limits"]["strategy"]["matrix"]["ref"] == "${{ fromJSON(needs.plan.outputs.refs) }}"
    checkouts = [
        step for job in nightly["jobs"].values() for step in job.get("steps", []) if "checkout" in step.get("uses", "")
    ]
    assert checkouts and all(step["with"]["ref"] in {"${{ inputs.ref }}", "${{ matrix.ref }}"} for step in checkouts)
    assert "2x/phase" not in NIGHTLY_WORKFLOW.read_text()
    tests = yaml.safe_load(WORKFLOW.read_text())
    on = tests.get("on", tests.get(True))
    assert "schedule" not in on and "labeled" not in on["pull_request"]["types"]
    assert on["workflow_call"]["inputs"]["ref"]


@pytest.mark.logic
def test_the_nightly_group_differs_from_the_group_of_the_workflow_it_calls() -> None:
    """A called workflow whose concurrency group equals its caller's is cancelled; the two prefixes must differ."""
    nightly = yaml.safe_load(NIGHTLY_WORKFLOW.read_text())["concurrency"]["group"]
    called = yaml.safe_load(WORKFLOW.read_text())["concurrency"]["group"]
    assert nightly.startswith("nightly-") and not called.startswith("nightly-")


PUSH_IF = "github.event_name == 'push' && startsWith(github.ref, 'refs/heads/2x/')"
SCOPED_IF = "steps.scope.outputs.run == 'true'"
UNLABELED = "inputs.label == ''"
RETARGETED = "github.event.changes.base.ref.from != ''"
ADDED = "github.event.action == 'labeled' && github.event.label.name == '{}'"


def _scope(job: dict[str, Any]) -> dict[str, Any]:
    step: dict[str, Any] = next(step for step in job["steps"] if step.get("id") == "scope")
    return step


@pytest.mark.logic
def test_core_limits_runs_on_the_label_and_on_a_push_to_a_2x_branch_and_asks_the_selector() -> None:
    """The label runs the job on a PR, a push to a `2x/` branch reaches the selector, which gates every later step."""
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["core-limits"]
    assert job["if"] == f"inputs.label == '{LABEL}' || ({UNLABELED} && {LABEL_IF}) || ({PUSH_IF})"
    assert _scope(job)["run"] == 'python3 scripts/limits_scope.py scope >> "$GITHUB_OUTPUT"'
    later = job["steps"][job["steps"].index(_scope(job)) + 1 :]
    assert later and all(step.get("if") in (SCOPED_IF, f"always() && {SCOPED_IF}") for step in later)


@pytest.mark.logic
def test_every_job_tests_only_the_packages_it_installs() -> None:
    """A job's pytest paths lie under the workspace members its sync or wheel install puts in the environment."""
    assert [(path.name, *found) for path in WORKFLOWS_2X for found in uninstalled_paths(path.read_text())] == []


@pytest.mark.logic
def test_a_path_outside_the_installed_packages_is_found() -> None:
    """Syncing one member and running every package's tests is found; a member's dependency and a wheel are not."""
    run = "uv sync --locked --package senselab-core\npytest packages packages/senselab-worker/tests"
    wheel = "uv pip install --no-deps dist/senselab_worker-1.whl\npytest packages/senselab-worker/tests"
    planted = yaml.safe_dump({"jobs": {"core": {"steps": [{"run": run}]}, "floor": {"steps": [{"run": wheel}]}}})
    assert uninstalled_paths(planted) == [("core", "packages")]
    assert {p for p, _ in workspace_members().values()} == {
        f"packages/{d.name}" for d in (REPO / "packages").iterdir() if (d / "tests").is_dir()
    }


@pytest.mark.logic
def test_a_bare_pytest_selects_the_logic_tier_only() -> None:
    """The pytest configuration deselects every tier but logic unless a run names a marker expression."""
    assert default_tiers(PYPROJECT.read_text()) == {"logic"}


@pytest.mark.logic
def test_every_ci_test_run_is_under_packages() -> None:
    """No 2.x CI job runs a test path outside ``packages/``: the 1.x source pool under ``src/`` is not tested here."""
    assert package_selections(WORKFLOW.read_text())
    assert pytest_paths_outside_packages(WORKFLOW.read_text()) == []


@pytest.mark.logic
def test_a_slow_tier_on_every_pr_is_found() -> None:
    """A job with no condition that selects limits is reported as running them on every PR and every night."""
    planted = _workflow(("logic or contract", ""), ("limits", ""))
    assert cadence(planted)[EVERY_PR] == {"logic", "contract", "limits"}
    assert cadence(planted)[NIGHTLY] == {"logic", "contract", "limits"}


@pytest.mark.logic
def test_a_job_gated_on_the_schedule_or_the_label_runs_only_there() -> None:
    """A conditioned job adds its tiers to the nightly or labelled run and not to every PR."""
    when = cadence(_workflow(("logic", ""), ("limits", NIGHTLY_IF), ("usecase", LABEL_IF)))
    assert when[EVERY_PR] == {"logic"}
    assert when[NIGHTLY] == {"logic", "limits"}
    assert when[ON_LABEL] == {"logic", "usecase"}
    both = cadence(_workflow(("limits", f"{NIGHTLY_IF} || {LABEL_IF}")))
    assert both[NIGHTLY] == both[ON_LABEL] == {"limits"} and both[EVERY_PR] == set()


@pytest.mark.logic
def test_a_draft_check_alone_does_not_gate_a_job() -> None:
    """A condition that only checks the PR is not a draft leaves the job on every PR."""
    planted = _workflow(("logic", "github.event.pull_request.draft == false"))
    assert cadence(planted)[EVERY_PR] == {"logic"}


@pytest.mark.logic
def test_marker_expressions_are_evaluated_not_matched_by_text() -> None:
    """``not network``, ``and`` and parentheses decide the selection."""
    assert tiers_of("(logic or env) and not env") == {"logic"}
    assert tiers_of("logic and contract") == set()
    assert tiers_of("not logic") == {"contract", "limits", "usecase", "env"}


@pytest.mark.logic
@pytest.mark.parametrize(
    ("addopts", "expected"),
    [
        ('"--strict-markers -m logic"', {"logic"}),
        ("\"-m 'logic or contract'\"", {"logic", "contract"}),
        ('"--strict-markers"', set(TIERS)),
    ],
    ids=["logic", "logic-and-contract", "no-marker"],
)
def test_the_default_selection_is_read_from_addopts(addopts: str, expected: set[str]) -> None:
    """The default tiers are those of the ``-m`` in ``addopts``; with none, every tier."""
    assert default_tiers(f"[tool.pytest.ini_options]\naddopts = {addopts}\n") == expected


@pytest.mark.logic
def test_jobs_outside_packages_and_unmarked_runs_are_handled() -> None:
    """A job on ``src/tests`` selects nothing here; a ``packages`` run with no ``-m`` selects everything."""
    other = yaml.safe_dump({"jobs": {"a": {"steps": [{"run": "uv run pytest src/tests -m logic"}]}}})
    assert package_selections(other) == []
    bare = yaml.safe_dump({"jobs": {"a": {"steps": [{"run": "uv run pytest \\\n  packages/senselab-core"}]}}})
    assert cadence(bare)[EVERY_PR] == set(TIERS)


@pytest.mark.logic
def test_a_job_on_src_tests_is_found() -> None:
    """A planted ``pytest src/tests`` job, with its markers and plugin flags, is reported by its path alone."""
    planted = yaml.safe_dump(
        {"jobs": {"a": {"steps": [{"run": "uv run pytest src/tests -m logic -p no:cacheprovider packages"}]}}}
    )
    assert pytest_paths_outside_packages(planted) == [("a", "src/tests")]


def unlocked_installs(workflow: str) -> list[tuple[str, str]]:
    """``(job, command)`` for each resolving install in a job.

    That is a ``pip install`` that passes neither ``--no-deps`` (it adds only what it names) nor ``--require-hashes``
    (it installs only what the hashed lock names), a ``pip sync`` without ``--require-hashes``, and a ``uv sync``
    without ``--locked`` or ``--frozen``.
    """
    found = []
    for name, job in yaml.safe_load(workflow).get("jobs", {}).items():
        for step in job.get("steps", []):
            for argv in _commands(step.get("run", "")):
                text = " ".join(argv)
                if "pip" in argv and "install" in argv:
                    if "--no-deps" not in argv and "--require-hashes" not in argv:
                        found.append((name, text))
                elif "pip" in argv and "sync" in argv:
                    if "--require-hashes" not in argv:
                        found.append((name, text))
                elif (
                    "uv" in argv
                    and "sync" in argv
                    and "pip" not in argv
                    and "--locked" not in argv
                    and "--frozen" not in argv
                ):
                    found.append((name, text))
    return found


RESOLVES = {("2x-build.yaml", "installed")}
"""The job that installs the built wheels as a user does, with the dependencies their metadata resolves to that day."""


@pytest.mark.logic
def test_every_2x_job_installs_from_the_lock() -> None:
    """No 2.x job but `RESOLVES` resolves dependencies at install time: each installs from a lock."""
    assert WORKFLOWS_2X
    found = {(path.name, job) for path in WORKFLOWS_2X for job, _command in unlocked_installs(path.read_text())}
    assert found == RESOLVES


@pytest.mark.logic
def test_a_pip_install_and_an_unlocked_sync_are_found() -> None:
    """Planted resolving installs are reported; ``uv sync --locked``, ``--no-deps`` and ``--require-hashes`` are not."""
    planted = yaml.safe_dump(
        {
            "jobs": {
                "a": {"steps": [{"run": "uv venv .x\nuv pip install -p .x ./packages/senselab-core"}]},
                "b": {"steps": [{"run": "python -m pip install pytest"}]},
                "c": {"steps": [{"run": "uv sync --all-extras"}]},
                "d": {"steps": [{"run": "uv sync --locked --package senselab-core --group test"}]},
                "e": {"steps": [{"run": "uv pip install --no-deps dist/w.whl"}]},
                "f": {"steps": [{"run": "uv pip install --require-hashes -r lock.txt"}]},
                "g": {"steps": [{"run": "uv pip sync --require-hashes lock.txt"}]},
                "h": {"steps": [{"run": "uv pip sync lock.txt"}]},
            }
        }
    )
    assert [job for job, _ in unlocked_installs(planted)] == ["a", "b", "c", "h"]


@pytest.mark.logic
def test_a_selection_that_can_pick_a_model_test_is_found() -> None:
    """A tier expression admits `model` tests unless it says `not model`."""
    assert admits_model("logic or contract") and admits_model(None)
    assert not admits_model("(logic or contract) and not model")
    assert not admits_model("limits and not model")


def expected_timeout_minutes(job: str, workflow: str, budgets: dict[str, float], timeouts: dict[str, Any]) -> int:
    """The `timeout-minutes` of `job`: its slowest selected tier's budget plus its loaded measured run, over a floor."""
    bound = max(
        (budgets[t] for name, marker, _if in package_selections(workflow) if name == job for t in tiers_of(marker)),
        default=0.0,
    )
    measured = float(timeouts["measured_s"][job])
    return max(int(timeouts["floor_minutes"]), math.ceil((bound + float(timeouts["load_factor"]) * measured) / 60))


@pytest.mark.logic
def test_every_job_of_the_test_workflow_ends_at_a_timeout_derived_from_its_tier_bound() -> None:
    """Each job sets `timeout-minutes`, so a hang costs minutes and not GitHub's six hours; its value is derived."""
    workflow = WORKFLOW.read_text()
    budgets = {t: float(row["budget_s"]) for t, row in json.loads(BUDGETS.read_text())["tiers"].items()}
    timeouts = json.loads(TIMEOUTS.read_text())
    jobs = yaml.safe_load(workflow)["jobs"]
    assert set(timeouts["measured_s"]) == set(jobs)
    assert {name: job.get("timeout-minutes") for name, job in jobs.items()} == {
        name: expected_timeout_minutes(name, workflow, budgets, timeouts) for name in jobs
    }


@pytest.mark.logic
def test_a_job_without_a_timeout_or_with_a_short_one_is_found() -> None:
    """The derivation reads the slowest tier a job selects: a limits job gets its budget, a job with none the floor."""
    planted = _workflow(("limits", ""), ("logic", ""))
    budgets, timeouts = {"limits": 700.0, "logic": 900.0}, {"measured_s": {}, "floor_minutes": 5, "load_factor": 2}
    assert expected_timeout_minutes("job0", planted, budgets, {**timeouts, "measured_s": {"job0": 30}}) == 13
    assert expected_timeout_minutes("job1", planted, budgets, {**timeouts, "measured_s": {"job1": 30}}) == 16
    assert expected_timeout_minutes("job2", planted, budgets, {**timeouts, "measured_s": {"job2": 1}}) == 5


CORE_SHARDS = ["lint", "other", "execution-1", "execution-2"]
LEAN_SHARDS = ["media", "pipelines", "other"]
SHARD_IF = re.compile(r"^matrix\.shard == '([a-z0-9-]+)'$")
TEST_FILES = ("*_test.py", "test_*.py")
"""The file patterns pytest collects in this repository."""


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_load_script("limits_scope")
ci_scope = _load_script("ci_scope")


def _test_files(roots: list[str]) -> list[str]:
    """Every test file under `roots`, relative to the repository, sorted."""
    return sorted(
        {
            p.relative_to(REPO).as_posix()
            for root in roots
            for pattern in TEST_FILES
            for p in (REPO / root).rglob(pattern)
        }
    )


def _collected(args: list[str]) -> list[str]:
    """The test files a ``pytest`` argument list collects: its paths and shell globs, less ``--ignore`` and globs."""
    values = {args[i + 1] for i, a in enumerate(args) if a in ("-m", "-p", "-k") and i + 1 < len(args)}
    found: list[str] = []
    for arg in (a for a in args if a.startswith("packages") and a not in values):
        for match in REPO.glob(arg):
            rel = match.relative_to(REPO).as_posix()
            found += [rel] if match.is_file() else _test_files([rel])
    ignored = [a.split("=", 1)[1] for a in args if a.startswith("--ignore=")]
    globs = [a.split("=", 1)[1] for a in args if a.startswith("--ignore-glob=")]
    return [
        f
        for f in found
        if not any(f.startswith(f"{i}/") for i in ignored) and not any(fnmatch.fnmatch(f, g) for g in globs)
    ]


def _shard_runs(workflow: str, job: str = "core") -> dict[str, list[tuple[dict[str, Any], list[str]]]]:
    """``(step, pytest arguments)`` for each ``matrix.shard`` step of `job`, by shard."""
    runs: dict[str, list[tuple[dict[str, Any], list[str]]]] = {}
    for step in yaml.safe_load(workflow)["jobs"][job]["steps"]:
        match = SHARD_IF.match(str(step.get("if", "")))
        for argv in _commands(step.get("run", "")) if match else []:
            at = next((i for i, a in enumerate(argv) if Path(a).name == "pytest"), None)
            if match and at is not None:
                runs.setdefault(match.group(1), []).append((step, argv[at + 1 :]))
    return runs


def shard_files(workflow: str, job: str = "core") -> dict[str, list[str]]:
    """The test files each ``matrix.shard`` step of `job` collects, by shard."""
    return {
        shard: [f for _s, args in runs for f in _collected(args)] for shard, runs in _shard_runs(workflow, job).items()
    }


def shard_selections(workflow: str, job: str = "core") -> set[tuple[str, ...]]:
    """The distinct selections of the shards: each pytest command less its paths and ignores, with its step's env."""
    return {
        (
            *(a for a in args if not a.startswith(("packages", "--ignore=", "--ignore-glob="))),
            json.dumps(step.get("env", {}), sort_keys=True),
        )
        for runs in _shard_runs(workflow, job).values()
        for step, args in runs
    }


def partition_faults(shards: dict[str, list[str]], every: list[str]) -> tuple[list[str], list[str]]:
    """The files no shard collects, and those more than one does."""
    counts: dict[str, int] = {}
    for files in shards.values():
        for f in files:
            counts[f] = counts.get(f, 0) + 1
    return sorted(set(every) - set(counts)), sorted(f for f, n in counts.items() if n > 1)


@pytest.mark.logic
def test_the_core_shards_collect_every_core_and_worker_test_exactly_once_with_one_selection() -> None:
    """The union of the shards is the core and worker tests, no file runs twice, and every shard selects alike."""
    shards = shard_files(WORKFLOW.read_text())
    assert list(shards) == CORE_SHARDS and all(shards.values())
    every = _test_files(["packages/senselab-core", "packages/senselab-worker"])
    assert partition_faults(shards, every) == ([], [])
    assert len(shard_selections(WORKFLOW.read_text())) == 1


@pytest.mark.logic
def test_the_lean_shards_collect_every_senselab_test_exactly_once_with_one_selection() -> None:
    """The union of the shards the matrix names is the senselab tests; no file runs twice; every shard selects alike."""
    workflow = WORKFLOW.read_text()
    job = yaml.safe_load(workflow)["jobs"]["senselab-lean"]
    shards = shard_files(workflow, "senselab-lean")
    assert list(shards) == job["strategy"]["matrix"]["shard"] == LEAN_SHARDS and all(shards.values())
    assert partition_faults(shards, _test_files(["packages/senselab/tests"])) == ([], [])
    assert len(shard_selections(workflow, "senselab-lean")) == 1
    assert [s["if"] for s in job["steps"] if "lint-imports" in s.get("run", "")] == ["matrix.shard == 'other'"]


@pytest.mark.logic
def test_a_shard_gap_an_overlap_and_a_narrowed_selection_are_found() -> None:
    """A planted split that drops a directory, runs one twice and narrows one shard's ``-m`` and env is reported."""
    lint, runtime = "packages/senselab-core/tests/lint", "packages/senselab-core/tests/runtime"
    steps = [
        {"if": "matrix.shard == 'a'", "run": f"pytest {lint} {runtime}/execution/[a-c]*_test.py -m logic"},
        {
            "if": "matrix.shard == 'b'",
            "env": {"X": "1"},
            "run": f"pytest {runtime} '--ignore-glob={runtime}/execution/[a-b]*_test.py' -m 'logic and not slow'",
        },
    ]
    planted = yaml.safe_dump({"jobs": {"core": {"steps": steps}}})
    missing, twice = partition_faults(shard_files(planted), _test_files(["packages/senselab-core"]))
    assert missing and all(not f.startswith((lint, runtime)) for f in missing)
    assert twice and all(re.search(r"/execution/c[^/]*_test\.py$", f) for f in twice)
    assert len(shard_selections(planted)) == 2


@pytest.mark.logic
def test_a_test_prefixed_file_is_counted() -> None:
    """``test_*.py`` files are collected by pytest, so the partition counts them as well as ``*_test.py``."""
    assert set(TEST_FILES) == {"*_test.py", "test_*.py"}


@pytest.mark.logic
def test_a_senselab_only_change_runs_the_lint_and_other_shards() -> None:
    """The scope skips only the execution shards, which hold exactly the tests under ci_scope's `EXECUTION`."""
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    all_shards = json.dumps(CORE_SHARDS, separators=(",", ":"))
    kept = json.dumps(["lint", "other"], separators=(",", ":"))
    expected = f"${{{{ needs.detect.outputs.core == 'true' && fromJSON('{all_shards}') || fromJSON('{kept}') }}}}"
    assert jobs["core"]["strategy"]["matrix"]["shard"] == expected
    assert jobs["detect"]["outputs"]["core"] == "${{ steps.scope.outputs.core }}"
    assert _scope(jobs["detect"])["run"] == 'python3 scripts/ci_scope.py >> "$GITHUB_OUTPUT"'
    shards = shard_files(WORKFLOW.read_text())
    assert shards["lint"] == _test_files([ci_scope.LINT])
    assert sorted(shards["execution-1"] + shards["execution-2"]) == _test_files([ci_scope.EXECUTION])


@pytest.mark.logic
def test_the_core_required_check_passes_only_when_detect_and_every_scheduled_shard_pass() -> None:
    """One check name to require: it runs whatever happened before it and fails unless detect and core succeeded."""
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["core-required"]
    assert job["needs"] == ["detect", "core"]
    assert str(job["if"]).startswith("always() && ")
    (step,) = job["steps"]
    assert step["env"] == {"DETECT": "${{ needs.detect.result }}", "CORE": "${{ needs.core.result }}"}
    assert step["run"] == 'test "$DETECT" = success && test "$CORE" = success'


@pytest.mark.logic
def test_label_tiers_and_retargets_run_in_their_own_workflow_under_their_own_check_names() -> None:
    """2x-tests runs on code events only; 2x-pr-events calls it per label or retarget, so no check name repeats."""
    tests = yaml.safe_load(WORKFLOW.read_text())
    assert not {"labeled", "edited"} & set(tests.get("on", tests.get(True))["pull_request"]["types"])
    events = yaml.safe_load(PR_EVENTS_WORKFLOW.read_text())
    assert events.get("on", events.get(True))["pull_request"]["types"] == ["labeled", "edited"]
    jobs = events["jobs"]
    assert {n: (j["uses"], j.get("with", {})) for n, j in jobs.items()} == {
        "full-matrix": ("./.github/workflows/2x-tests.yaml", {"label": "full-matrix"}),
        "limits": ("./.github/workflows/2x-tests.yaml", {"label": "limits"}),
        "retarget": ("./.github/workflows/2x-tests.yaml", {}),
    }
    not_draft = "github.event.pull_request.draft != true"
    for label in ("full-matrix", "limits"):
        assert jobs[label]["if"] == f"{not_draft} && {ADDED.format(label)}"
    assert jobs["retarget"]["if"] == f"{not_draft} && github.event.action == 'edited' && {RETARGETED}"


@pytest.mark.logic
def test_a_label_call_runs_only_the_tier_its_label_adds() -> None:
    """Called with `label`, 2x-tests runs detect, the matrix on the Pythons the label adds, or limits; nothing else."""
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    assert jobs["core"]["if"] == jobs["senselab-lean"]["if"] == "inputs.label != 'limits'"
    assert (
        jobs["core-required"]["if"] == "always() && github.event.pull_request.draft != true && inputs.label != 'limits'"
    )
    for name in ("pre-commit", "core-env", "worker-floor"):
        assert UNLABELED in str(jobs[name]["if"]), name
    extra = 'fromJSON(\'["3.11","3.12","3.14","3.15"]\')'
    for name in ("core", "senselab-lean"):
        matrix = str(jobs[name]["strategy"]["matrix"]["python-version"])
        assert matrix.startswith(f"${{{{ inputs.label == 'full-matrix' && {extra} || "), name


def _group(event: str, sha: str, **run: str | int | None) -> str:
    """The concurrency group GitHub gives a run of 2x-tests.yaml; its ``&&`` and ``||`` are Python's ``and``/``or``."""
    pull_request = SimpleNamespace(number=run.get("number"), head=SimpleNamespace(sha=run.get("head")))
    names = {
        "github": SimpleNamespace(
            workflow=run.get("workflow", "2x-tests"),
            event_name=event,
            sha=sha,
            run_id=run.get("run_id"),
            event=SimpleNamespace(pull_request=pull_request),
        ),
        "inputs": SimpleNamespace(label=run.get("label", "")),
    }
    group = yaml.safe_load(WORKFLOW.read_text())["concurrency"]["group"]
    return re.sub(
        r"\$\{\{(.*?)\}\}",
        lambda m: str(eval(m[1].replace("&&", " and ").replace("||", " or ").strip(), {"__builtins__": {}}, names)),
        group,
    )


@pytest.mark.logic
def test_a_push_to_a_pull_request_cancels_the_runs_of_its_older_heads() -> None:
    """Two heads of one pull request share a group, which cancels; two pull requests do not."""
    assert yaml.safe_load(WORKFLOW.read_text())["concurrency"]["cancel-in-progress"] is True
    older = _group("pull_request", "merge1", number=7, head="a", run_id=1)
    assert older == _group("pull_request", "merge2", number=7, head="b", run_id=2)
    assert older != _group("pull_request", "merge1", number=8, head="a")


@pytest.mark.logic
def test_no_other_run_shares_a_group_with_a_pull_request_or_with_another() -> None:
    """Label calls, publish and nightly calls, dispatches and merges each keep a group of their own."""
    events: dict[str, str | int] = {"workflow": "2x-pr-events", "number": 7, "head": "a"}
    groups = [
        _group("pull_request", "merge", number=7, head="a"),
        _group("pull_request", "merge", label="limits", **events),
        _group("pull_request", "merge", label="full-matrix", **events),
        _group("push", "a"),
        _group("push", "b"),
        _group("push", "a", workflow="2x-publish"),
        _group("schedule", "a", workflow="2x-nightly-schedule"),
        _group("workflow_dispatch", "a", run_id=1),
        _group("workflow_dispatch", "a", run_id=2),
    ]
    assert len(set(groups)) == len(groups)


@pytest.mark.logic
def test_the_pr_body_check_reruns_on_an_edit_and_the_tests_do_not() -> None:
    """Editing the PR body re-runs `2x-pr-models.yaml`; 2x-tests ignores `edited` and holds no body check."""
    tests = yaml.safe_load(WORKFLOW.read_text())
    assert "edited" not in tests.get("on", tests.get(True))["pull_request"]["types"]
    assert not [n for n, j in tests["jobs"].items() for s in j["steps"] if "check_pr_models" in s.get("run", "")]
    models = yaml.safe_load(PR_MODELS_WORKFLOW.read_text())
    on = models.get("on", models.get(True))
    assert {"edited", "synchronize", "opened"} <= set(on["pull_request"]["types"]) and set(on) == {"pull_request"}
    assert models["concurrency"]["group"] == "${{ github.workflow }}-${{ github.event.pull_request.number }}"
    (job,) = models["jobs"].values()
    assert [s["env"]["PR_BODY"] for s in job["steps"] if "check_pr_models" in s.get("run", "")] == [
        "${{ github.event.pull_request.body }}"
    ]


@pytest.mark.logic
def test_every_test_command_records_durations_and_every_test_job_keeps_its_junit() -> None:
    """Each ``pytest`` under ``packages`` writes ``--durations`` and a JUnit file its job uploads, even on failure."""
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    tested = {name for name, _marker, _if in package_selections(WORKFLOW.read_text())}
    assert tested
    for name in tested:
        commands = [argv for step in jobs[name]["steps"] for argv in _commands(step.get("run", ""))]
        runs = [argv for argv in commands if any(Path(a).name == "pytest" for a in argv)]
        assert all("--durations=50" in argv and "--junitxml=junit.xml" in argv for argv in runs), name
        uploads = [s for s in jobs[name]["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact@")]
        kept = [s["if"].split(" && ")[0] for s in uploads if s["with"]["path"] == "junit.xml"]
        assert kept == ["always()"], name


@pytest.mark.logic
def test_the_licenses_are_checked_whatever_the_release_gate_tests_gave() -> None:
    """The license steps of `core-env` run after a failed test too, so one failure does not hide the other."""
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["core-env"]["steps"]
    at = next(i for i, s in enumerate(steps) if "release_gate_test.py" in s.get("run", ""))
    after = [s for s in steps[at + 1 :] if ".licenses" in str(s) or "check_licenses.py" in s.get("run", "")]
    assert len(after) == 2 and all(s["if"] == "!cancelled()" for s in after)


@pytest.mark.logic
def test_a_task_branch_is_tested_through_its_pull_request_and_not_by_the_push_as_well() -> None:
    """A push starts the tests of the integration and phase branches alone; a pull request's commit runs once."""
    on = yaml.safe_load(WORKFLOW.read_text())
    on = on.get("on", on.get(True))
    pushed = [b for b in on["push"]["branches"] if not b.startswith("!")]
    assert pushed == ["2.x", "senselab-2x-api", "2x/phase-[0-9]+"]
    assert "2x/**" in on["pull_request"]["branches"] and "workflow_dispatch" in on
    assert set(on["pull_request"]["types"]) == {"opened", "synchronize", "reopened", "ready_for_review"}
