"""A store chosen with `sl.use` holds everything a plan, a run and a call write about their data."""

import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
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
from senselab_core.runtime.execution.portable import StoreIdentityMismatch
from senselab_core.runtime.execution.run import MANIFEST_FILE, RESULTS_DIR, Run, results_root
from senselab_core.runtime.execution.warm import PoolSession, close_default_sessions
from senselab_core.runtime.planner import NoRun
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.waits import until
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


CHECK = """
import os, sys
from pathlib import Path
from senselab_core.runtime.execution.portable import open_store
from senselab_core.runtime.execution.run import results_root
from senselab_core.runtime.execution.warm import check_storage_roots
from senselab_core.runtime.profiles import ExecutionProfile

store = Path(sys.argv[1]) if sys.argv[1] else None

def die(event, args):
    if event == "os.mkdir" and os.path.basename(os.fsdecode(args[0])).startswith(".pydra-pool-probe-"):
        os._exit(9)

if sys.argv[2] == "killed":
    sys.addaudithook(die)
print("ready", flush=True)
sys.stdin.readline()
check_storage_roots(ExecutionProfile.load(), store, store)
open_store(store or results_root(), store or results_root())
"""
"""The check of a new store that every plan makes, and its first use. A killed one ends as it makes its probe folder."""


def _checking(store: Path | str, how: str) -> subprocess.Popen[str]:
    command = [sys.executable, "-c", CHECK, str(store), how]
    pipe = subprocess.PIPE
    return subprocess.Popen(command, stdin=pipe, stdout=pipe, stderr=pipe, text=True, env=dict(os.environ))


def _records() -> Dataset:
    return sl.Dataset.from_records([{"id": f"r{i}", "inputs": {"payload": {"v": f"{MARK}{i}"}}} for i in range(2)])


def _holding(folder: Path) -> set[str]:
    """Return the names of the folders in `folder` that hold a file with the marked text."""
    files = (f for f in folder.rglob("*") if f.is_file() and not f.is_symlink())
    return {f.relative_to(folder).parts[0] for f in files if MARK.encode() in f.read_bytes()}


def _delete(folder: Path) -> None:
    """Delete `folder`, in which the idle workers of this process may still write."""

    def gone() -> bool:
        shutil.rmtree(folder, ignore_errors=True)
        return not folder.exists()

    until(gone, f"{folder} stays", poll_s=0.05)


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


@pytest.mark.parametrize("cache", [False, True])
def test_a_process_killed_while_it_checks_a_new_store_leaves_it_usable(chosen: Path, cache: bool) -> None:
    """A store, chosen or the cache's, is laid out before anything else is made in it, so the next run takes it."""
    killed = _checking("" if cache else chosen, "killed")
    killed.communicate("go\n", timeout=60)
    assert killed.returncode == 9
    ((results_root() if cache else chosen) / ".pydra-pool-probe-left").mkdir()
    with sl.use(store=None if cache else chosen):
        assert not _echo_namespace()["Echo"](salt="s").map(_records()).failures


@pytest.mark.parametrize("cache", [False, True])
def test_processes_that_start_together_on_a_new_store_all_get_it(chosen: Path, cache: bool) -> None:
    """Four processes, each ready before any of them begins, check one new store, chosen or the cache's."""
    several = [_checking("" if cache else chosen, "alive") for _ in range(4)]
    for process in several:
        assert process.stdout is not None and process.stdout.readline() == "ready\n"
    for process in several:
        assert process.stdin is not None
        process.stdin.write("go\n")
        process.stdin.flush()
    errors = [process.communicate(timeout=60)[1] for process in several]
    assert [p.returncode for p in several] == [0] * 4, errors


def test_a_store_deleted_between_two_calls_is_made_anew(chosen: Path) -> None:
    """The next call in the same process, and a run of a plan made before, work in the new folder."""
    echo = _echo_namespace()["Echo"](salt="s")
    with sl.use(store=chosen):
        planned = sl.plan(echo, _records())
        first = echo({"v": MARK})
        _delete(chosen)
        assert echo({"v": MARK}).outputs == first.outputs
        _delete(chosen)
        assert planned.run().wait(60).done
        assert not echo.map(_records()).failures


@pytest.mark.parametrize("pooled", [False, True])
def test_a_plan_made_for_another_store_warns_when_it_is_run(
    chosen: Path, pooled: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """The warning names the folder the plan keeps, the chosen one and the ways on; a store given to `run` has none."""
    planned = sl.plan(_echo_namespace()["Echo"](salt="s"), _records())
    with contextlib.ExitStack() as stack:
        pool = None
        if pooled:
            pool = PoolSession(ExecutionProfile.load(), chosen.with_name("pool"), chosen)
            stack.callback(pool.close)
        stack.enter_context(sl.use(pool=pool) if pooled else sl.use(store=chosen))
        caplog.clear()
        assert planned.run().wait(60).done
        [said] = [r.getMessage() for r in caplog.records if "sl.use" in r.getMessage()]
        assert str(chosen) in said and str(runs_root().parent.parent) in said and "store=" in said
        caplog.clear()
        assert planned.run(store=chosen.with_name("given")).wait(60).done
    assert planned.run().wait(60).done
    assert not [r for r in caplog.records if "sl.use" in r.getMessage()]


def test_a_store_given_to_a_run_wins_without_a_warning(chosen: Path, caplog: pytest.LogCaptureFixture) -> None:
    """`sl.run(store=...)` inside `sl.use` of another store writes there and warns of nothing."""
    given = chosen.with_name("given")
    with sl.use(store=chosen):
        ran = sl.run(_echo_namespace()["Echo"](salt="s"), _records(), store=given)
    assert ran.run is not None and ran.run.run_dir.parent == runs_root(given)
    assert not [r for r in caplog.records if "sl.use" in r.getMessage()]


def test_a_store_given_as_a_relative_path_stays_the_same_folder(chosen: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A call after a change of the working directory writes in the folder that was chosen."""
    monkeypatch.chdir(chosen.parent)
    with sl.use(store=Path(chosen.name)):
        monkeypatch.chdir(chosen.parent / "home")
        _echo_namespace()["Echo"](salt="s")({"v": MARK})
    assert _holding(chosen.parent) == {"chosen"}


def _named_in(run: Run, store: Path) -> None:
    """Name `store` in the manifest of `run`, as an attempt in it does."""
    manifest = run.run_dir / MANIFEST_FILE
    manifest.write_text(json.dumps({**json.loads(manifest.read_text("utf-8")), "store": str(store)}), "utf-8")


def _of_another_senselab(store: Path, moved: Path) -> None:
    """Move `store` to `moved` and name another identity in its header, as another senselab wrote it."""
    store.rename(moved)
    header = moved / "pydra-store.json"
    document = json.loads(header.read_text("utf-8"))
    document["identity"]["name"] = "senselab-identity@1"
    header.chmod(0o644)
    header.write_text(json.dumps(document), "utf-8")


@pytest.mark.parametrize("other", [RESULTS_DIR, f"{RESULTS_DIR}-1", f"{RESULTS_DIR}-999"])
def test_results_of_another_senselab_in_the_cache_stop_nothing(
    chosen: Path, caplog: pytest.LogCaptureFixture, other: str
) -> None:
    """Each has a folder: one line names the other one, which stays as it is, and a run in it resumes in ours."""
    echo = _echo_namespace()["Echo"](salt="s")
    planned = sl.plan(echo, _records())
    before = planned.run()
    assert before.wait(60).done
    old = chosen.parent / "cache" / other
    close_default_sessions()
    _of_another_senselab(results_root(), old)
    _named_in(before, old)
    held = sorted(old.rglob("*"))
    caplog.set_level(logging.WARNING, "senselab")
    with pytest.raises(StoreIdentityMismatch, match=r"sl\.resume.* if no version of senselab uses it"):
        list(Run(before.run_dir).results())

    assert not sl.resume(planned.hash).failures
    assert not echo.map(_records()).failures
    [said] = [r.getMessage() for r in caplog.records if str(old) in r.getMessage()]
    assert "can be removed if none uses them" in said and str(results_root()) in said
    assert sorted(old.rglob("*")) == held and results_root().is_dir() and results_root() != old


def test_a_run_whose_removed_folder_was_the_caches_resumes_in_ours(chosen: Path) -> None:
    """The folder a line called removable is gone: a resume of its run writes to ours, and does not make it again."""
    echo = _echo_namespace()["Echo"](salt="s")
    planned = sl.plan(echo, _records())
    before = planned.run()
    assert before.wait(60).done
    old = chosen.parent / "cache" / RESULTS_DIR
    _named_in(before, old)

    assert not sl.resume(planned.hash).failures
    assert not old.exists() and Path(Run(before.run_dir).store().path) == results_root()


@pytest.mark.parametrize("name", ["results-study", "results-8-pilot", "results8", "my-results-8"])
def test_a_folder_the_user_chose_beside_ours_keeps_its_runs(
    chosen: Path, caplog: pytest.LogCaptureFixture, name: str
) -> None:
    """No line calls it removable, and its runs go on in it, by `resume` and by `senselab run`."""
    mine = (chosen.parent / "cache" / RESULTS_DIR).with_name(name)
    with sl.use(store=mine):
        planned = sl.plan(_echo_namespace()["Echo"](salt="s"), _records())
    before = planned.run()
    assert before.wait(60).done
    caplog.set_level(logging.WARNING, "senselab")

    assert Path(cli.run_plan(before.run_dir, ExecutionProfile.load()).store or "") == mine
    assert results_root() != mine and not [r for r in caplog.records if str(mine) in r.getMessage()]
    with sl.use(store=mine):
        assert not sl.resume(planned.hash).failures
    assert Path(Run(before.run_dir).store().path) == mine and not results_root().exists()


def test_a_chosen_store_of_another_senselab_is_refused(chosen: Path) -> None:
    """The folder is the user's: it is neither used nor left for another one."""
    echo = _echo_namespace()["Echo"](salt="s")
    with sl.use(store=chosen):
        echo({"v": MARK})
        close_default_sessions()
        _of_another_senselab(chosen, chosen.parent / "old")
        with sl.use(store=chosen.parent / "old"), pytest.raises(StoreIdentityMismatch, match="choose another folder"):
            echo({"v": MARK})
