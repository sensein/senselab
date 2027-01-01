"""Shared worker logic of the `clearvoice` backends of `audio.enhance` and `audio.separate`.

The model is loaded from the snapshot of the pinned commit in `init["model"]`, given to ClearVoice as a local
folder: its upstream configs name the checkpoint as `checkpoints/<MODEL>`, so a link of that name to the snapshot
is made in a scratch directory and the process runs from it. ClearVoice's own downloader is replaced with one that
raises, so no weight is ever fetched by name at run time.

`load_for` and `handle_for` take the upstream task and model name of one backend; the thin worker modules of the
two tasks call them. Imports are stdlib, numpy and `senselab_worker`; `torch`, `huggingface_hub` and `clearvoice`
load when a real model is built. Both models RMS-normalise their input inside ClearVoice (1.x `utils/clearvoice.py`):
the single-output enhancement applies the inverse scalar to its output, the multi-source separation does not, and
that asymmetry is kept.
"""

import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.precision import check_precision

from senselab.audio.tasks.enhancement.common import audio_like, residual_of
from senselab.item_faults import NOT_REQUESTED, init_model, mono_samples

EXPECTED_RATE = 16_000
CLEARVOICE_VERSION = "0.1.2"
"""The `clearvoice` distribution the patches below are written against (1.x `utils/clearvoice.py`)."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class StubModel:
    """The fake stack's model: a deterministic, length-preserving stand-in for one decode.

    Enhancement halves the input; separation gives the input and its reversal as the two sources. The inverse RMS
    scalar is 1.0, so the single-output rule applies it unchanged.
    """

    def __init__(self, *, separation: bool) -> None:
        """Whether this stub gives one enhanced source or two separated ones."""
        self.separation = separation

    def decode(self, samples: numpy.ndarray) -> tuple[numpy.ndarray, float]:
        """Return `(sources, scalar)`: sources of shape `(sources, samples.size)`, and the inverse scalar."""
        if self.separation:
            return numpy.stack([samples, samples[::-1]]).astype(numpy.float32), 1.0
        return (0.5 * samples)[None, :].astype(numpy.float32), 1.0


class ClearVoiceModel:
    """ClearVoice at the pinned commit of its checkpoint, on one device, in float32."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str, task: str, name: str) -> None:
        """Build the model from the snapshot at the model's commit, linked as `checkpoints/<name>`.

        Raises:
            RuntimeError: when a requested CUDA device is not available, or the installed `clearvoice`
                version differs from `CLEARVOICE_VERSION`.
            ValueError: when `dtype` is not `float32`, or the model id does not end in `name`.
        """
        if dtype != "float32":
            raise ValueError(f"clearvoice runs in float32, got dtype {dtype!r}")
        if str(model["id"]).rsplit("/", 1)[-1] != name:
            raise ValueError(f"clearvoice {task} loads {name}, got {model['id']!r}")
        import torch  # noqa: PLC0415 - loads when the model is built
        from huggingface_hub import snapshot_download  # noqa: PLC0415 - as above

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"device {device!r} was requested but torch.cuda.is_available() is False")
        from importlib.metadata import version as dist_version  # noqa: PLC0415 - as above

        installed = dist_version("clearvoice")
        if installed != CLEARVOICE_VERSION:
            raise RuntimeError(f"clearvoice {installed} is installed, not {CLEARVOICE_VERSION} as patched here")
        snapshot = snapshot_download(str(model["id"]), revision=str(model["identity"]))
        self._scratch = tempfile.TemporaryDirectory(prefix="senselab-clearvoice-")
        root = Path(self._scratch.name)
        (root / "checkpoints").mkdir(parents=True, exist_ok=True)
        link = root / "checkpoints" / name
        if not link.exists():
            os.symlink(snapshot, link, target_is_directory=True)
        os.chdir(root)
        import clearvoice.networks as cvnet  # noqa: PLC0415 - as above
        from clearvoice import ClearVoice  # noqa: PLC0415 - as above
        from clearvoice.dataloader.dataloader import audio_norm  # noqa: PLC0415 - as above

        def _blocked_download(self: Any, name_: str) -> Any:  # noqa: ANN401 - the patched signature
            raise RuntimeError(
                f"clearvoice reached SpeechModel.download_model for {name_}, which means the staged "
                f"checkpoint {snapshot} has no 'last_best_checkpoint'; refusing to download by name"
            )

        cvnet.SpeechModel.download_model = _blocked_download

        def _patched_init(self_: Any, a: Any) -> None:  # noqa: ANN401 - the patched signature
            self_.use_cuda = 0 if device.startswith("cpu") else 1
            self_.args = a
            self_.model = None
            self_.name = None
            self_.data = {}
            self_.print = False
            self_.device = torch.device(device)

        cvnet.SpeechModel.__init__ = _patched_init
        self._net = ClearVoice(task=task, model_names=[name]).models[0]
        check_precision([torch.get_default_dtype()], dtype, name)
        self._audio_norm = audio_norm
        self._device = device

    def decode(self, samples: numpy.ndarray) -> tuple[numpy.ndarray, float]:
        """Return `(sources, scalar)` of `samples`: the model's output, and the inverse RMS scalar.

        The single-output branch applies the scalar, as upstream's `process` does; a list of sources does not.
        """
        import torch  # noqa: PLC0415 - loads when the model is built

        waveform, scalar = self._audio_norm(samples.astype(numpy.float32))
        self._net.data = {
            "audio": [numpy.reshape(waveform.astype(numpy.float32), [1, waveform.shape[0]])],
            "audio_len": int(waveform.shape[0]),
        }
        with torch.no_grad():
            decoded = self._net.decode()
        if isinstance(decoded, list):
            sources = [numpy.asarray(source[0, :], dtype=numpy.float32) for source in decoded]
        else:
            sources = [numpy.asarray(decoded[0, :], dtype=numpy.float32) * numpy.float32(scalar)]
        return numpy.stack(sources), float(scalar)


@dataclass(frozen=True)
class State:
    """A loaded ClearVoice backend: the model, a stub or a `ClearVoiceModel`."""

    model: Any  # noqa: ANN401 - a StubModel or a ClearVoiceModel


def load_for(init: dict[str, Any], *, task: str, name: str, who: str) -> State:
    """Return the worker's state from `init` for the upstream `task` and model `name`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, who)
    if model is None:
        return State(StubModel(separation=task == "speech_separation"))
    return State(ClearVoiceModel(model, str(init.get("device", "cpu")), str(init["dtype"]), task, name))


def _check_backend_params(given: Mapping[str, Any], who: str) -> None:
    """Refuse a backend param this backend does not declare.

    Raises:
        ValueError: when `given` is not empty.
    """
    if given:
        raise ValueError(f"unknown backend params {sorted(given)}; known: [] for {who}")


@dataclass(frozen=True)
class Kind:
    """One ClearVoice backend: its upstream `task`, model `name`, and the `who` named in its faults."""

    task: str
    name: str
    who: str


def handle_for(
    state: State,
    items: list[dict[str, Any]],
    params: dict[str, Any],
    kind: Kind,
) -> list[dict[str, Any]]:
    """Return one result per item for `kind`, or its typed fault.

    Enhancement gives `enhanced`, and `residual` when the task param `with_residual` is true, else `Absent`
    (`not-requested`). Separation gives `separated`: one `Audio`, two channels, in the model's order. A model
    output of another length, or a source count other than the model's, is a fault for that item.

    Raises:
        ValueError: on a backend param, or a `with_residual` that is not a bool.
    """
    _check_backend_params(params.get("backend_params", {}), kind.who)
    with_residual = params.get("with_residual", False)
    if not isinstance(with_residual, bool):
        raise ValueError(f"with_residual is a bool, got {with_residual!r}")
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            results.append(_one(state, item, faults, kind, with_residual))
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results


def _one(
    state: State,
    item: dict[str, Any],
    faults: Any,  # noqa: ANN401 - FakeFaults
    kind: Kind,
    with_residual: bool,
) -> dict[str, Any]:
    """Return the outputs of one item, or raise its fault."""
    samples, _ = mono_samples(item, faults, EXPECTED_RATE, kind.who, None)
    sources, _scalar = state.model.decode(samples)
    if sources.ndim != 2 or sources.shape[1] != samples.size:  # noqa: PLR2004 - (sources, samples)
        raise ValueError(f"the model returned shape {tuple(sources.shape)}, not (sources, {samples.size})")
    wire = item["inputs"]["audio"]
    if kind.task == "speech_separation":
        if sources.shape[0] != 2:  # noqa: PLR2004 - two voices
            raise ValueError(f"the model returned {sources.shape[0]} sources, not the two it was trained on")
        return {"outputs": {"separated": audio_like(wire, sources)}}
    if sources.shape[0] != 1:  # noqa: PLR2004 - one source
        raise ValueError(f"the model returned {sources.shape[0]} sources, not the one enhancement gives")
    enhanced = sources[0]
    return {
        "outputs": {
            "enhanced": audio_like(wire, enhanced[None, :]),
            "residual": (audio_like(wire, residual_of(samples, enhanced)[None, :]) if with_residual else NOT_REQUESTED),
        }
    }
