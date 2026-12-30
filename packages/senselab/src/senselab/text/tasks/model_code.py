"""Loads a model whose repository holds the code that runs it, at a commit whose code was read; imports no torch."""

import importlib.util
import os
import sys
import tempfile
from collections.abc import Collection, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

SDPA = {"text_config": "sdpa", "vision_config": "sdpa"}
"""PyTorch's own attention, so that a model's code fetches no compiled kernel from the hub."""
_JIT_CACHES = ("DG_JIT_CACHE_DIR", "TRITON_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE")


def refuse_unread(model: Mapping[str, Any], read: Mapping[str, Collection[str]]) -> None:
    """Check that the code of `model` was read at its commit: `read` holds the commits by model id.

    Raises:
        ValueError: it was not.
    """
    if model["identity"] not in read.get(str(model["id"]), ()):
        raise ValueError(
            f"the code of {model['id']} at {model['identity']} has not been reviewed: it may skip or cut what it is "
            "asked unseen. Use a commit of REVIEWED_COMMITS, or read the new code and add its commit"
        )


def imported(model: Mapping[str, Any], entry: str) -> tuple[ModuleType, str]:
    """Download the snapshot at the commit of `model` and return its module `entry`, imported, and the snapshot's path.

    The kernels the model's libraries compile, and Python's bytecode, go to a directory of this process, so nothing
    is written into the snapshot and nothing already compiled there is run.

    Raises:
        ValueError: the repository has no `entry`.
    """
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - loads when the model is built

    snapshot = snapshot_download(str(model["id"]), revision=str(model["identity"]))
    scratch = tempfile.mkdtemp(prefix="senselab-model-code-")
    sys.pycache_prefix = scratch
    for name in _JIT_CACHES:
        os.environ.setdefault(name, str(Path(scratch, name.lower())))
    os.environ["USE_HUB_KERNELS"] = "NO"
    # Last on the path: a file of the repository never stands for a module of Python or of an installed package.
    sys.path.append(snapshot)
    file = Path(snapshot, f"{entry}.py")
    spec = importlib.util.spec_from_file_location(entry, file)
    if spec is None or spec.loader is None or not file.is_file():
        raise ValueError(f"{model['id']} has no {entry}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[entry] = module
    spec.loader.exec_module(module)
    return module, snapshot
