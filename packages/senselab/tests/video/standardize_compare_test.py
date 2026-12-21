"""The comparison of two CPU jobs' digests: equal on different CPU models passes, anything else fails and says why."""

import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

SCRIPT = Path(__file__).parents[4] / "benchmarks" / "exit" / "standardize_compare.py"
_spec = importlib.util.spec_from_file_location("standardize_compare", SCRIPT)
assert _spec and _spec.loader
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)


def _doc(cpu: str, **digests: str) -> dict[str, dict[str, object]]:
    return {"libx264": {"cpu": cpu, "digests": digests}}


def test_equal_digests_on_two_cpu_models_pass() -> None:
    """Every clip's digest equal in both files, on different CPU models."""
    verdict = compare.compare([_doc("A", cfr25="x", vfr="y"), _doc("B", cfr25="x", vfr="y")])
    assert verdict["pass"] and verdict["clips"] == ["cfr25", "vfr"] and verdict["differing"] == []


@pytest.mark.parametrize(
    ("second", "reason"),
    [
        (_doc("B", cfr25="x", vfr="z"), "digests differ for ['vfr']"),
        (_doc("A", cfr25="x", vfr="y"), "one CPU model"),
        (_doc("B", cfr25="x"), "not in every file: ['vfr']"),
    ],
)
def test_a_different_digest_one_cpu_model_or_a_missing_clip_fails(
    second: dict[str, dict[str, object]], reason: str
) -> None:
    """Each way the evidence falls short is named."""
    verdict = compare.compare([_doc("A", cfr25="x", vfr="y"), second])
    assert not verdict["pass"] and reason in " ".join(verdict["failed"])


def test_the_command_prints_the_verdict_and_exits_by_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Exit 0 for a pass and 1 for a fail, one JSON line each."""
    for name, doc in (("a", _doc("A", c="x")), ("b", _doc("B", c="x")), ("c", _doc("C", c="y"))):
        (tmp_path / f"{name}.json").write_text(json.dumps(doc))
    assert compare.main([str(tmp_path / "a.json"), str(tmp_path / "b.json")]) == 0
    assert json.loads(capsys.readouterr().out)["pass"] is True
    assert compare.main([str(tmp_path / "a.json"), str(tmp_path / "c.json")]) == 1
    assert json.loads(capsys.readouterr().out)["pass"] is False
