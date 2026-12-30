"""Run an installed senselab: the quick start, the description of every task, and a task in an environment of its own.

Usage, with the Python that has the wheels::

    python -I scripts/check_installed.py

It needs uv on the ``PATH`` and the network, and no model. It exits 1 when a package comes from outside that Python, and
fails with the error of the first call that does.
"""

import importlib
import importlib.metadata
import runpy
import sys
from pathlib import Path

DISTRIBUTIONS = ("senselab", "senselab-core", "senselab-worker")
QUICK_START = Path(__file__).resolve().parents[1] / "docs_site" / "quickstart.py"


def outside(prefix: Path) -> list[str]:
    """The packages of senselab that this Python imports from outside `prefix`, each with its file."""
    files = {name: importlib.import_module(name.replace("-", "_")).__file__ for name in DISTRIBUTIONS}
    return [f"{name}: {file}" for name, file in files.items() if not Path(str(file)).is_relative_to(prefix)]


def main() -> int:
    """Run the checks and print what each saw; return 1 when a package is not the installed one."""
    found = outside(Path(sys.prefix))
    if found:
        print("not installed in this Python:", *found, sep="\n", file=sys.stderr)
        return 1
    print({name: importlib.metadata.version(name) for name in DISTRIBUTIONS})

    page = runpy.run_path(str(QUICK_START), run_name="__main__")  # its recording is deleted with it

    import senselab as sl

    described = [sl.describe(task["name"]) for task in sl.tasks()]
    print(f"{len(described)} tasks described")

    result = sl.audio.voice_features(page["tone"], features=("mean_f0_hertz",))  # Praat, in its own environment
    print(result.outputs["features"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
