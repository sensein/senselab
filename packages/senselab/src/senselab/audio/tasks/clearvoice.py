"""Shared worker logic of the `clearvoice` backends of `audio.enhance` and `audio.separate`.

The model is loaded from the snapshot of the pinned commit in `init["model"]`: ClearVoice's configs name a
checkpoint as `checkpoints/<MODEL>`, so a link of that name to the snapshot is made in a scratch directory, and the
model is built from there. ClearVoice's downloader is replaced with one that raises.

`load_for` and `handle_for` take the upstream task and model name of one backend; the worker modules of the two
tasks call them. Imports are stdlib, numpy and `senselab_worker`; `torch`, `huggingface_hub` and `clearvoice` load
when a real model is built.
"""

import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.precision import check_module

from senselab.audio.tasks.enhancement.common import audio_like, residual_of
from senselab.item_faults import NOT_REQUESTED, init_model, mono_samples

EXPECTED_RATE = 16_000
CLEARVOICE_VERSION = "0.1.2"
"""The `clearvoice` distribution this module runs."""
STRIDE_SHARE = 0.75
"""The step between ClearVoice's decoding windows, as a share of the window (`clearvoice/utils/decode.py`)."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class StubModel:
    """A deterministic, length-preserving stand-in for the model.

    Enhancement halves the input; separation gives the input and its reversal as the two sources.
    """

    def __init__(self, *, separation: bool) -> None:
        """Whether this stub gives one enhanced source or two separated ones."""
        self.separation = separation

    def decode(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the sources, of shape `(sources, samples.size)`."""
        if self.separation:
            return numpy.stack([samples, samples[::-1]]).astype(numpy.float32)
        return (0.5 * samples)[None, :].astype(numpy.float32)


def _rms(samples: numpy.ndarray) -> float:
    return float(numpy.sqrt(numpy.mean(numpy.square(samples, dtype=numpy.float64)))) if samples.size else 0.0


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
        import clearvoice.networks as cvnet  # noqa: PLC0415 - as above
        from clearvoice import ClearVoice  # noqa: PLC0415 - as above
        from clearvoice.dataloader.dataloader import audio_norm  # noqa: PLC0415 - as above

        def _blocked_download(self: Any, name_: str) -> Any:  # noqa: ANN401 - the replaced signature
            raise RuntimeError(f"the snapshot {snapshot} of {name_} has no 'last_best_checkpoint'")

        def _init_on_device(self_: Any, a: Any) -> None:  # noqa: ANN401 - the replaced signature
            a.use_cuda = 0 if device.startswith("cpu") else 1
            self_.use_cuda = a.use_cuda
            self_.args = a
            self_.model = None
            self_.name = None
            self_.data = {}
            self_.print = False
            self_.device = torch.device(device)

        cvnet.SpeechModel.download_model = _blocked_download
        cvnet.SpeechModel.__init__ = _init_on_device
        start = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="senselab-clearvoice-") as root:
            (Path(root) / "checkpoints").mkdir()
            os.symlink(snapshot, Path(root) / "checkpoints" / name, target_is_directory=True)
            os.chdir(root)
            try:
                self._net = ClearVoice(task=task, model_names=[name]).models[0]
            finally:
                os.chdir(start)
        check_module(self._net.model, dtype, name)
        self._audio_norm = audio_norm
        self._separation = task == "speech_separation"

    def decode(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the model's sources of `samples`, of shape `(sources, length)`, at the input's level.

        The model reads a level-normalized copy. An enhanced source is scaled back by the inverse of that
        normalization; each separated voice is scaled to the RMS level of `samples`. Zeros are appended to the
        model's input, and cut from its output, where ClearVoice would otherwise return fewer samples or leave the
        last of them zero.
        """
        import torch  # noqa: PLC0415 - loads when the model is built

        waveform, scalar = self._audio_norm(samples.astype(numpy.float32))
        args = self._net.args
        window = int(args.sampling_rate * args.decode_window)
        in_windows = samples.size > args.sampling_rate * args.one_time_decode_length
        tail = 0 if self._separation and not in_windows else (window - int(window * STRIDE_SHARE)) // 2
        padded = numpy.concatenate([waveform.astype(numpy.float32), numpy.zeros(tail, dtype=numpy.float32)])
        self._net.data = {"audio": [padded[None, :]], "audio_len": int(samples.size)}
        with torch.no_grad():
            decoded = self._net.decode()
        if not isinstance(decoded, list):
            return numpy.asarray(decoded[:1, :], dtype=numpy.float32) * numpy.float32(scalar)
        level = _rms(samples)
        sources = []
        for source in decoded:
            voice = numpy.asarray(source[0, :], dtype=numpy.float32)
            own = _rms(voice)
            sources.append(voice * numpy.float32(level / own) if own > 0 else voice)
        return numpy.stack(sources)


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
    sources = state.model.decode(samples)
    if sources.ndim != 2 or sources.shape[1] != samples.size:  # noqa: PLR2004 - (sources, samples)
        raise ValueError(f"the model returned shape {tuple(sources.shape)}, not (sources, {samples.size})")
    if not numpy.isfinite(sources).all():
        raise ContentFault(f"{kind.who} returned values that are not numbers; a recording of only zeros gives this")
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
