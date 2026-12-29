"""Subprocess worker runtime: stdlib and numpy only.

The package's own import loads nothing, so `python -m senselab_worker.launch` reaches the launcher's fd claim
before any module that may open a file.
"""

import functools
import sys

if sys.platform == "win32":
    raise ImportError(
        "senselab 2.x runs on Linux and macOS, not on native Windows. On Windows, install it in WSL 2: "
        "https://github.com/sensein/senselab/blob/2x/phase-4/docs_site/install.md#platforms-and-gpus"
    )

WIRE_VERSION = 3


@functools.lru_cache(maxsize=1)
def runtime_identity() -> str:
    """Return `identity_digest("worker-runtime@1", files)` over this worker runtime's source.

    `files` is `[[relpath, file_digest("file@1", path)], ...]` over the package's `*.py` files, each named by its
    POSIX path relative to the package root and sorted by it.
    """
    from pathlib import Path  # noqa: PLC0415 - the package's own import loads nothing

    from senselab_worker.digest import file_digest, identity_digest  # noqa: PLC0415 - as above

    root = Path(__file__).parent
    files = sorted((p.relative_to(root).as_posix(), p) for p in root.rglob("*.py"))
    return identity_digest("worker-runtime@1", [[rel, file_digest("file@1", path)] for rel, path in files])
