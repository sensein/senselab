"""Temporary folders of the test helpers, each deleted when the process that made it ends."""

import shutil
import tempfile
from multiprocessing.util import Finalize
from pathlib import Path


def process_folder(prefix: str) -> Path:
    """Return a new temporary folder, deleted when this process ends; a process forked from it leaves it."""
    path = Path(tempfile.mkdtemp(prefix=prefix))
    Finalize(None, shutil.rmtree, args=(path,), kwargs={"ignore_errors": True}, exitpriority=0)
    return path
