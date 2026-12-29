"""A process that calls and runs tasks and then ends leaves nothing in the temporary folder."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract

USE = """
import os
from pathlib import Path
from pool_stack_fixture import packaged, planned, registry, scoring
from senselab_core.runtime.call import TaskCall
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.run import start
from senselab_core.testing.pools import POOL_PROFILE

if __name__ == "__main__":
    task = scoring("nothing_left_test.score")
    context = packaged(registry(task, worker="backends.folder_backend_fixture"), Path(os.environ["SENSELAB_CACHE"]))
    context.__enter__()
    call(TaskCall.model_validate({"task": task.name, "inputs": {"text": "a"}}), profile=POOL_PROFILE)
    placed, values = planned(task, POOL_PROFILE, ["b", "c"])
    run = start(placed, values=values)
    assert run.wait(60).done
    print([event.kind for event in run.events(own=True)])
"""
"""A call and a run whose workers keep a temporary folder with their model; the process ends with both still warm."""


def test_a_process_that_calls_and_runs_leaves_nothing_in_the_temporary_folder(tmp_path: Path) -> None:
    """The folder of a warm worker goes with the worker, and the worker with the process."""
    temporary, kept, script = tmp_path / "t", tmp_path / "kept", tmp_path / "use.py"
    temporary.mkdir()
    script.write_text(USE)
    here = Path(__file__).parent
    paths = [str(here), str(here.parent), *(p for p in sys.path if p)]
    env = {
        **os.environ,
        "TMPDIR": str(temporary),
        "SENSELAB_CACHE": str(tmp_path / "cache"),
        "SENSELAB_TEST_KEPT": str(kept),
        "PYTHONPATH": os.pathsep.join(paths),
    }
    ran = subprocess.run(
        [sys.executable, str(script)], env=env, check=False, capture_output=True, text=True, timeout=120
    )
    assert ran.returncode == 0 and "finished" in ran.stdout, ran.stderr
    folders = kept.read_text().split()
    assert folders and all(Path(f).parent == temporary for f in folders)
    assert sorted(p.name for p in temporary.iterdir()) == []
