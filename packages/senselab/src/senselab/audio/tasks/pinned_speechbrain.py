"""A SpeechBrain model built from the snapshot of a pinned hub commit; imports are stdlib."""

import importlib
import os
import tempfile
from collections.abc import Mapping
from typing import Any

from senselab_worker.precision import check_module


def unpinned_paths(paths: Mapping[str, str], snapshot: str) -> dict[str, str]:
    """Return the checkpoint paths of `paths` that are not a file of the directory `snapshot`.

    A path passes when it lies under `snapshot`, or when it resolves to the same file as an entry of `snapshot`: a
    Hugging Face snapshot file links into `blobs/`, which may itself link into a hub-wide store.
    """
    root = snapshot.rstrip("/") + "/"
    pinned = {os.path.realpath(os.path.join(top, name)) for top, _, names in os.walk(snapshot) for name in names}
    return {
        name: path
        for name, path in paths.items()
        if not (str(path).startswith(root) or os.path.realpath(str(path)) in pinned)
    }


def load_pinned(  # noqa: PLR0913 - the class, the pinned model, the device and the hyperparameter naming the snapshot
    module: str, name: str, model: Mapping[str, Any], device: str, dtype: str, snapshot_key: str | None = None
) -> tuple[Any, tempfile.TemporaryDirectory[str]]:
    """Return the `name` class of `module` built from the snapshot at the pinned commit of `model`, and its scratch dir.

    `model` holds `id` and `identity`, a 40-hex commit; the snapshot is downloaded at that commit and the class is
    built from that local copy onto `device`, its parameters in `dtype` and run without autocast. The hyperparameter
    `snapshot_key`, when given, is set to the snapshot, for a hyperparameters file that names its checkpoints' source.
    The scratch directory holds the links the library makes and must outlive the model.

    Raises:
        RuntimeError: when a checkpoint path of the model lies outside the snapshot.
        PrecisionMismatch: the model is not in `dtype`.
    """
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - loads when the model is built

    snapshot = snapshot_download(str(model["id"]), revision=str(model["identity"]))
    scratch = tempfile.TemporaryDirectory(prefix="speechbrain-")
    built = getattr(importlib.import_module(module), name).from_hparams(
        source=snapshot,
        savedir=scratch.name,
        run_opts={"device": device, "precision": "fp32"},
        **({} if snapshot_key is None else {"overrides": {snapshot_key: snapshot}}),
    )
    stray = unpinned_paths(built.hparams.pretrainer.paths, snapshot)
    if stray:
        raise RuntimeError(f"checkpoints load from outside the pinned snapshot {snapshot}: {stray}")
    check_module(built, dtype, str(model["id"]))
    return built, scratch
