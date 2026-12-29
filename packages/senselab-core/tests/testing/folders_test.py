"""The test helpers delete the folders they make: each process its own, when it ends."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

HELPERS = {
    "interpreter": "from senselab_core.testing.interpreter import source_tree_python as make",
    "video": "from senselab_core.testing.synth_video import scratch_directory as make",
    "values": "from senselab_core.testing.values import _wav_dir as make",
}


def _run(script: str, folder: Path) -> str:
    """Return what `script` prints, run by a process of its own whose temporary folder is `folder`."""
    folder.mkdir()
    env = {**os.environ, "TMPDIR": str(folder), "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    command = [sys.executable, "-c", textwrap.dedent(script)]
    return subprocess.run(command, env=env, check=True, capture_output=True, text=True, timeout=120).stdout


@pytest.mark.parametrize("helper", HELPERS)
def test_a_process_leaves_nothing_in_the_temporary_folder(helper: str, tmp_path: Path) -> None:
    """The folder is there while the process runs and is gone when it has ended."""
    folder = tmp_path / "t"
    made = _run(f"{HELPERS[helper]}\nfrom pathlib import Path\nprint(make(), Path(make()).exists())", folder)
    assert str(folder) in made and made.endswith(" True\n")
    assert list(folder.iterdir()) == []


@pytest.mark.parametrize("method", ["fork", "spawn"])
@pytest.mark.parametrize("helper", HELPERS)
def test_a_child_deletes_its_own_folder_and_never_its_parents(helper: str, method: str, tmp_path: Path) -> None:
    """A child that ends leaves the folder its parent made; one it made itself goes with it."""
    script = f"""
        import multiprocessing, os, sys
        from pathlib import Path
        {HELPERS[helper]}

        def child(again):
            if again:
                clear = getattr(make, "cache_clear", None) or sys.modules[make.__module__]._interpreter.cache_clear
                clear()
            assert Path(make()).exists()

        if __name__ == "__main__":
            context = multiprocessing.get_context("{method}")
            made = Path(make())
            for again in (False, True):
                process = context.Process(target=child, args=(again,))
                process.start()
                process.join()
                assert process.exitcode == 0
                assert made.exists()
            if "{method}" == "fork":
                if (pid := os.fork()) == 0:
                    sys.exit(0)
                os.waitpid(pid, 0)
                assert made.exists()
            print(len(os.listdir(os.environ["TMPDIR"])))
    """
    path = tmp_path / "script.py"
    path.write_text(textwrap.dedent(script))
    left = _run(f"import runpy; runpy.run_path({str(path)!r}, run_name='__main__')", tmp_path / "t")
    assert left == "1\n"
    assert list((tmp_path / "t").iterdir()) == []
