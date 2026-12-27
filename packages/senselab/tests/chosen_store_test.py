"""A store chosen with `sl.use` holds everything a plan, a run and a call write about their data."""

import contextlib
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from api_test import (  # noqa: F401 - `fake_stack` is the fixture of the fake stack
    TOY_CATALOGUE,
    _echo_namespace,
    _this_interpreter,
    fake_stack,
)
from senselab_core import cli
from senselab_core.kernel.dataset import Dataset
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution.events import runs_root
from senselab_core.runtime.execution.run import Run
from senselab_core.runtime.execution.warm import PoolSession, close_default_sessions
from senselab_core.runtime.planner import NoRun
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

MARK = "zebramark"

pytestmark = [pytest.mark.contract, pytest.mark.usefixtures("fake_stack")]


@pytest.fixture
def chosen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A chosen folder; the cache, the temporary folder and the home folder are empty ones beside it."""
    for name, variable in {"cache": "SENSELAB_CACHE", "temporary": "TMPDIR", "home": "HOME"}.items():
        (tmp_path / name).mkdir()
        monkeypatch.setenv(variable, str(tmp_path / name))
    monkeypatch.setattr(tempfile, "tempdir", None)
    yield tmp_path / "chosen"
    close_default_sessions()


def _records() -> Dataset:
    return sl.Dataset.from_records([{"id": f"r{i}", "inputs": {"payload": {"v": f"{MARK}{i}"}}} for i in range(2)])


def _holding(folder: Path) -> set[str]:
    """Return the names of the folders in `folder` that hold a file with the marked text."""
    files = (f for f in folder.rglob("*") if f.is_file() and not f.is_symlink())
    return {f.relative_to(folder).parts[0] for f in files if MARK.encode() in f.read_bytes()}


def _ended(run: Run) -> list[str]:
    return [e.kind for e in run.events(own=True) if e.kind in ("finished", "cache_hit")]


@pytest.mark.parametrize("pooled", [False, True])
def test_the_text_of_an_input_is_written_in_the_chosen_folder_alone(chosen: Path, pooled: bool) -> None:
    """A call, `.map`, `Plan.run` and `resume` on marked text leave it nowhere else, with a pool and without one."""
    echo = _echo_namespace()["Echo"](salt="s")
    with contextlib.ExitStack() as stack:
        pool = None
        if pooled:
            pool = PoolSession(ExecutionProfile.load(), chosen / "pool", chosen / "results")
            stack.callback(pool.close)
        stack.enter_context(sl.use(pool=pool) if pooled else sl.use(store=chosen))
        echo({"v": f"{MARK} of a call"})
        echo.map(_records())
        planned = sl.plan(_echo_namespace()["Echo"](salt="other"), _records())
        assert planned.run().wait(60).done
        assert not sl.resume(planned).failures
        close_default_sessions()
    assert _holding(chosen.parent) == {"chosen"}


def test_plan_run_uses_the_chosen_store(chosen: Path) -> None:
    """A plan made with a chosen store runs in it, also after the `with` block; a store given to `run` wins."""
    with sl.use(store=chosen):
        planned = sl.plan(_echo_namespace()["Echo"](salt="s"), _records())
    run, other = planned.run(), chosen.with_name("other")
    assert run.wait(60).done and run.run_dir.parent == runs_root(chosen)
    assert Path(run.store().path) == chosen
    given = planned.run(store=other)
    assert given.wait(60).done and given.run_dir.parent == runs_root(other) and Path(given.store().path) == other


def test_explain_counts_against_the_store_the_run_uses(chosen: Path) -> None:
    """`explain` says every job is computed before `.map` and served after it, and the runs do just that."""
    use_packaged(Packaged(TOY_CATALOGUE, _this_interpreter, lock_records=mit_lock_records, env_read=_this_interpreter))
    echo = _echo_namespace()["Echo"](salt="s")
    with sl.use(store=chosen):
        planned = sl.plan(echo, _records())
        before = str(planned.explain())
        first = echo.map(_records()).run
        after = str(planned.explain())
        again = planned.run()
        assert again.wait(60).done
    assert "0 servable, 2 computed" in before and "2 servable, 0 computed" in after
    assert first is not None and _ended(first) == ["finished"] * 2 and _ended(again) == ["cache_hit"] * 2


def test_resume_looks_in_the_chosen_store_and_names_the_folder(chosen: Path) -> None:
    """A run in a chosen store is resumed there; elsewhere `resume` refuses it, naming the folder it looked in."""
    with sl.use(store=chosen):
        planned = sl.plan(_echo_namespace()["Echo"](salt="s"), _records())
        ran = sl.run(_echo_namespace()["Echo"](salt="s"), _records())
        assert sl.resume(planned).outputs("value") == ran.outputs("value")
    with pytest.raises(NoRun, match=str(runs_root())):
        sl.resume(planned)


def test_the_command_line_runs_a_run_in_the_store_it_is_in(chosen: Path) -> None:
    """`run` on the folder of a run in a chosen store runs it there again; nothing goes to the cache."""
    with sl.use(store=chosen):
        planned = sl.plan(_echo_namespace()["Echo"](salt="s"), _records())
        run = planned.run()
        assert run.wait(60).done
    again = cli.run_plan(run.run_dir, ExecutionProfile.load()).run()
    assert again.wait(60).done and again.run_dir == run.run_dir and Path(again.store().path) == chosen
    assert not runs_root().exists()
