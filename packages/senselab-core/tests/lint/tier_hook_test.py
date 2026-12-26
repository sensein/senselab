"""``packages/conftest.py`` fails collection for a test with no tier marker or with two."""

from collections.abc import Callable
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[3] / "conftest.py"
MARKERS = "[pytest]\nmarkers =\n    logic\n    contract\n    limits\n    usecase\n    env\n    network\n    model\n"


@pytest.fixture(autouse=True)
def lock(pytester: pytest.Pytester) -> None:
    """Put a `uv.lock` beside each `packages/` the hook is copied into, as a checkout has one."""
    for root in (pytester.path, pytester.path.parent):
        (root / "uv.lock").touch()


@pytest.fixture
def project(pytester: pytest.Pytester, budgets_file: Path) -> Callable[[str], None]:
    """Return a function that sets up a project holding the hook, its budgets and a test module of the given body."""

    def make(body: str) -> None:
        pytester.makeini(MARKERS)
        pytester.makeconftest(HOOK.read_text())
        budgets = pytester.path / budgets_file.relative_to(HOOK.parent)
        budgets.parent.mkdir(parents=True, exist_ok=True)
        budgets.write_text(budgets_file.read_text())
        pytester.makepyfile(test_sample=body)

    return make


@pytest.mark.logic
def test_untiered_test_fails_collection(pytester: pytest.Pytester, project: Callable[[str], None]) -> None:
    """A test with no tier marker is a usage error naming its node id; nothing runs."""
    project("import pytest\n\ndef test_bare():\n    pass\n\n@pytest.mark.network\ndef test_net():\n    pass\n")
    result = pytester.runpytest()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    err = result.stderr.str()
    assert "test_sample.py::test_bare" in err and "test_sample.py::test_net" in err


@pytest.mark.logic
def test_two_tiers_fail_collection(pytester: pytest.Pytester, project: Callable[[str], None]) -> None:
    """A test with two tier markers, on the function or split between class and function, fails collection."""
    project(
        "import pytest\n\n"
        "@pytest.mark.logic\n@pytest.mark.env\ndef test_two():\n    pass\n\n"
        "@pytest.mark.contract\nclass TestSplit:\n    @pytest.mark.limits\n    def test_split(self):\n        pass\n",
    )
    result = pytester.runpytest()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    err = result.stderr.str()
    assert "test_sample.py::test_two" in err and "TestSplit::test_split" in err


@pytest.mark.logic
def test_exactly_one_tier_collects_and_runs(pytester: pytest.Pytester, project: Callable[[str], None]) -> None:
    """One tier marker, alone or with a non-tier marker, collects and passes."""
    project(
        "import pytest\n\n@pytest.mark.logic\ndef test_a():\n    pass\n\n"
        "@pytest.mark.env\n@pytest.mark.network\ndef test_b():\n    pass\n",
    )
    result = pytester.runpytest()
    assert result.ret == pytest.ExitCode.OK
    result.assert_outcomes(passed=2)


@pytest.mark.logic
def test_hook_applies_only_under_packages(pytester: pytest.Pytester) -> None:
    """A test outside the directory holding the hook is not checked."""
    pytester.makeini(MARKERS)
    pytester.mkdir("packages")
    (pytester.path / "packages" / "conftest.py").write_text(HOOK.read_text())
    pytester.makepyfile(test_outside="def test_bare():\n    pass\n")
    assert pytester.runpytest().ret == pytest.ExitCode.OK


@pytest.mark.logic
def test_model_goes_only_with_a_tier_that_runs_on_orcd(
    pytester: pytest.Pytester, project: Callable[[str], None]
) -> None:
    """`model` beside logic or contract fails collection; beside limits, usecase or env it collects."""
    project(
        "import pytest\n\n@pytest.mark.logic\n@pytest.mark.model\ndef test_l():\n    pass\n\n"
        "@pytest.mark.contract\n@pytest.mark.model\ndef test_c():\n    pass\n",
    )
    result = pytester.runpytest()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "test_sample.py::test_l" in result.stderr.str() and "test_sample.py::test_c" in result.stderr.str()
    project("import pytest\n\n@pytest.mark.env\n@pytest.mark.model\ndef test_e():\n    pass\n")
    assert pytester.runpytest().ret == pytest.ExitCode.OK


@pytest.mark.logic
def test_each_test_gets_its_tiers_budget_unless_it_sets_its_own(
    pytester: pytest.Pytester, project: Callable[[str], None], tier_budget_s: dict[str, float]
) -> None:
    """A test is marked `timeout(<its tier's budget_s>)`; a test with its own `timeout` mark keeps it."""
    project(
        "import pytest\n\n@pytest.mark.logic\ndef test_a(request):\n"
        "    assert request.node.get_closest_marker('timeout').args == (BUDGET,)\n\n"
        "@pytest.mark.logic\n@pytest.mark.timeout(5)\ndef test_b(request):\n"
        "    assert request.node.get_closest_marker('timeout').args == (5,)\n",
    )
    (pytester.path / "test_sample.py").write_text(
        f"BUDGET = {tier_budget_s['logic']}\n" + (pytester.path / "test_sample.py").read_text()
    )
    pytester.runpytest().assert_outcomes(passed=2)


@pytest.mark.logic
def test_a_command_line_timeout_replaces_every_tier_budget_but_not_a_tests_own_mark(
    pytester: pytest.Pytester, project: Callable[[str], None]
) -> None:
    """`--timeout=N` marks each test without its own `timeout` mark `timeout(N)`, whatever its tier's budget."""
    project(
        "import pytest\n\n@pytest.mark.contract\ndef test_a(request):\n"
        "    assert request.node.get_closest_marker('timeout').args == (120.0,)\n\n"
        "@pytest.mark.logic\n@pytest.mark.timeout(5)\ndef test_b(request):\n"
        "    assert request.node.get_closest_marker('timeout').args == (5,)\n",
    )
    pytester.runpytest("--timeout=120", "-m", "logic or contract").assert_outcomes(passed=2)


@pytest.mark.logic
def test_a_vllm_server_test_is_bounded_by_its_starts_under_the_test_profile(
    pytester: pytest.Pytester, project: Callable[[str], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`vllm_server(starts=n)` marks `timeout(n * (vllm.startup_s + envs.server_start_margin_s))`, over `--timeout`."""
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - the hook's own lazy import

    profile_file = HOOK.parent / "senselab-core/tests/data/profiles/cluster.yaml"
    monkeypatch.setenv("SENSELAB_TEST_PROFILE", str(profile_file))
    profile = ExecutionProfile.load(profile_file)
    bound = 2 * (profile.vllm.startup_s + profile.envs.server_start_margin_s)
    project(
        f"import pytest\n\n@pytest.mark.logic\n@pytest.mark.vllm_server(starts=2)\ndef test_a(request):\n"
        f"    assert request.node.get_closest_marker('timeout').args == ({float(bound)!r},)\n"
    )
    (pytester.path / "pytest.ini").write_text(MARKERS + "    vllm_server\n")
    pytester.runpytest("--timeout=120").assert_outcomes(passed=1)
