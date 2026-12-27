"""Worker of backend `maai` of `audio.turn_taking`: MaAI's streaming voice-activity projection of two speakers.

`load` takes the pinned projection model in `init["model"]` (or `"stub": True` for the stub model) and stages every
file the backend may read; `handle` answers one `intervals@3.0` wire form per item, a row per 100 ms frame, or one
typed fault. Imports are stdlib, numpy and `senselab_worker`; `huggingface_hub`, `torch` and `maai` load when the
model is built.
"""

import contextlib
import hashlib
import multiprocessing
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, get_args

import numpy
from senselab_worker.fake import FakeFaults, injected
from senselab_worker.faults import ContentFault, InfrastructureFault
from senselab_worker.precision import PrecisionMismatch, check_module
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.classify.common import scores_wire
from senselab.item_faults import init_companion, init_model, raise_injected, wire_audio
from senselab.languages import assumed_english
from senselab.stand_ins import stand_in

WORKER_MODULE = "senselab.audio.tasks.turn_taking.maai"
MODEL_ID = "maai-kyoto/vap_en_kyoto"
Checkpoint = Literal["multi-condition", "standard"]
DEFAULT_CHECKPOINT: Checkpoint = "multi-condition"
VAP_FILES: dict[Checkpoint, str] = {
    "multi-condition": "vap_mc_state_dict_en_kyoto_10hz_20000msec.pt",
    "standard": "vap_state_dict_en_kyoto_10hz_20000msec.pt",
}
"""The files of `MODEL_ID`: `multi-condition` was trained with noise and gain changes added, `standard` without."""
BACKCHANNEL_MODEL = "backchannel"
"""The companion that predicts the backchannels."""
BACKCHANNEL_FILE = "vap-bc_state_dict_en_10hz_20000msec.pt"
ENCODER = "encoder"
"""The companion under every checkpoint: the Libri-light CPC audio encoder, a file at a URL."""
EXPECTED_RATE = 16_000
FRAME_RATE = 10
"""The frames per second the checkpoints were trained at."""
CONTEXT_S: Final = 20  # invariant: the attention span the checkpoints were trained with
"""The seconds of audio before a frame the checkpoints attend to."""
FRAME_SAMPLES = EXPECTED_RATE // FRAME_RATE
FRAME_NS = NS_PER_S // FRAME_RATE
MIN_INPUT_NS = FRAME_NS
SPEAKERS = 2  # invariant: a dyad, one speaker per channel
VAP_MEASURES = ("p_now", "p_future", "vad")
BACKCHANNEL_MEASURE = "p_bc"
VAP_MODE, BACKCHANNEL_MODE = "vap", "bc"
"""MaAI's names of the two models' modes."""
PASSES = 1 + SPEAKERS
"""The passes over a recording: the projection, and the backchannels of each speaker."""
_INIT_KEYS = frozenset({"stub", "model", "companions", "device", "dtype", "array_dir"})
_UNUSED_IMPORTS = ("pyaudio", "pygame")
"""What `maai.input` imports for microphones and playback; the env leaves them out."""


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(url: str, target: Path) -> None:
    """Write what `url` serves to `target` with the hub's HTTP client: its trust roots, proxy and download timeout."""
    from huggingface_hub import constants, get_session  # noqa: PLC0415 - loads when a file is fetched

    timeout = constants.HF_HUB_DOWNLOAD_TIMEOUT
    with get_session().stream("GET", url, timeout=timeout) as reply, target.open("wb") as file:
        reply.raise_for_status()
        for block in reply.iter_bytes():
            file.write(block)


def stage_url(url: str, sha256: str, cache: Path, get: Callable[[str, Path], None], offline: bool) -> Path:
    """Return the file of digest `sha256` kept in `cache`, fetched from `url` with `get` unless it is there.

    A file appears in `cache` whole and verified, so processes staging it at once each find a good one.

    Raises:
        FileNotFoundError: the file is not kept and `offline`.
        ValueError: `url` serves another content.
    """
    kept = cache / f"{sha256}{Path(url).suffix}"
    if kept.is_file() and _digest(kept) == sha256:
        return kept
    if offline:
        raise FileNotFoundError(f"{url} is not staged in {cache.name}/ of the hub cache; load the model once online")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        fetched = Path(scratch) / kept.name
        get(url, fetched)
        found = _digest(fetched)
        if found != sha256:
            raise ValueError(f"{url} has sha256 {found}, not the pinned {sha256}")
        os.replace(fetched, kept)
    return kept


class StubModel:
    """The fake stack's model: probabilities seeded by the digest of the samples."""

    def frames(self, samples: numpy.ndarray, backchannel: bool, checkpoint: Checkpoint) -> numpy.ndarray:  # noqa: ARG002
        """Return a row per frame of `samples` `(2, n)`: the measures of both speakers, in `columns` order."""
        seed = int.from_bytes(hashlib.sha256(samples.tobytes()).digest()[:8], "big")
        first = numpy.random.default_rng(seed).random((samples.shape[1] // FRAME_SAMPLES, len(VAP_MEASURES) + 1))
        both = numpy.stack([first, 1.0 - first], axis=2).reshape(first.shape[0], -1)
        return both if backchannel else both[:, : SPEAKERS * len(VAP_MEASURES)]


def staged(
    model: Mapping[str, Any], backchannel: Mapping[str, str], encoder: Mapping[str, str]
) -> tuple[dict[str, str], str]:
    """Stage every checkpoint at its pinned commit and the encoder by its digest, then close the hub.

    Returns:
        The path of each checkpoint, by its `Checkpoint` or `BACKCHANNEL_FILE`, and the encoder's.
    """
    from huggingface_hub import constants, hf_hub_download  # noqa: PLC0415 - loads when the model is built

    files: dict[str, str] = {
        name: hf_hub_download(str(model["id"]), file, revision=str(model["identity"]))
        for name, file in VAP_FILES.items()
    }
    files[BACKCHANNEL_FILE] = hf_hub_download(backchannel["id"], BACKCHANNEL_FILE, revision=backchannel["identity"])
    cache = Path(constants.HF_HOME) / "senselab"
    kept = stage_url(encoder["id"], encoder["identity"], cache, download, offline=constants.HF_HUB_OFFLINE)
    constants.HF_HUB_OFFLINE = True
    return files, str(kept)


class Pass(NamedTuple):
    """One run of MaAI's `mode` model of `checkpoint` over `samples` `(2, n)`."""

    mode: str
    checkpoint: str
    samples: numpy.ndarray


class Models:
    """MaAI's models of staged files on one device, each built when first used."""

    def __init__(self, files: Mapping[str, str], encoder: str, device: str, dtype: str) -> None:
        """Hold the paths `staged` returned; build nothing."""
        self._files, self._encoder, self._device, self._dtype = dict(files), encoder, device, dtype
        self._built: dict[str, Any] = {}

    def unbuilt(self) -> "Models":
        """Return the same models with none built."""
        return Models(self._files, self._encoder, self._device, self._dtype)

    def build(self, mode: str, checkpoint: str) -> Any:  # noqa: ANN401 - a `maai.model.Maai`
        """Return MaAI's `mode` model of the staged `checkpoint`, built on the first call.

        Raises:
            PrecisionMismatch: the model is not in the declared dtype.
        """
        if checkpoint not in self._built:
            for name in _UNUSED_IMPORTS:
                stand_in(name)
            from maai.input import Base  # noqa: PLC0415 - loads when the model is built
            from maai.model import Maai  # noqa: PLC0415 - as above

            built = Maai(
                mode=mode,
                lang="en",
                audio_ch1=Base(),
                audio_ch2=Base(),
                frame_rate=FRAME_RATE,
                context_len_sec=CONTEXT_S,
                device=self._device,
                cpc_model=self._encoder,
                local_model=self._files.get(checkpoint),
            )
            check_module(built.vap, self._dtype, checkpoint)
            self._built[checkpoint] = built
        return self._built[checkpoint]

    def run(self, given: Pass) -> numpy.ndarray:
        """Return a row per frame of `given`: `VAP_MEASURES` of both channels, or the second's backchannels.

        Raises:
            ValueError: the model gave another number of results than the audio has frames.
        """
        model = self.build(given.mode, given.checkpoint)
        if given.mode == VAP_MODE:
            return _streamed(model, given.samples, lambda out: [v for m in VAP_MEASURES for v in out[m]])
        return _streamed(model, given.samples, lambda out: [out[BACKCHANNEL_MEASURE]])


def _serve(models: Models, pipe: Connection) -> None:
    """Answer each numbered `Pass` read from `pipe` with its number and its rows or error, until the other end closes.

    Passes run on one thread.
    """
    import torch  # noqa: PLC0415 - loads in the helper process

    torch.set_num_threads(1)
    while True:
        try:
            number, given = pipe.recv()
        except EOFError:
            return
        try:
            answer: numpy.ndarray | Exception = models.run(given)
        except Exception as exc:  # noqa: BLE001 - the worker raises it for the item
            answer = exc
        pipe.send((number, answer))


@contextlib.contextmanager
def _helping() -> Iterator[None]:
    """Raise what a lost process or its pipe raises as an `InfrastructureFault`."""
    try:
        yield
    except (EOFError, OSError) as exc:
        raise InfrastructureFault(
            f"a process of MaAI's passes could not start, or ended before its result: {exc!r}"
        ) from exc


class Helper:
    """A process that runs passes beside the worker's, one at a time. It starts with a pass and ends with the worker.

    After any exception of `send` or `answer`, or a pass sent and not answered, `close` it before the next pass.
    """

    def __init__(self, models: Models) -> None:
        """Start nothing; `models` is what the process will build."""
        self._models = models.unbuilt()
        self._held: tuple[Connection, BaseProcess] | None = None
        self._sent = 0

    def _start(self) -> tuple[Connection, BaseProcess]:
        context = multiprocessing.get_context("spawn")
        ours, theirs = context.Pipe()
        try:
            process = context.Process(target=_serve, args=(self._models, theirs), daemon=True)
            process.start()
        except BaseException:
            ours.close()
            raise
        finally:
            theirs.close()
        return ours, process

    def send(self, given: Pass) -> None:
        """Start `given`, whose result `answer` returns.

        Raises:
            InfrastructureFault: the process could not start, or has ended.
        """
        with _helping():
            if self._held is None:
                self._held = self._start()
            self._sent += 1
            self._held[0].send((self._sent, given))

    def answer(self) -> numpy.ndarray:
        """Return the rows of the pass sent last.

        Raises:
            RuntimeError: no pass was sent.
            InfrastructureFault: the process ended, or gave the result of another pass.
            Exception: as the pass.
        """
        if self._held is None:
            raise RuntimeError("no pass was sent")
        with _helping():
            number, found = self._held[0].recv()
        if number != self._sent:
            raise InfrastructureFault(f"a process of MaAI's passes gave the result of another pass, {number}")
        if isinstance(found, Exception):
            raise found
        rows: numpy.ndarray = found
        return rows

    def close(self) -> None:
        """End the process, whatever it is doing; the next pass starts another."""
        held, self._held = self._held, None
        if held is not None:
            pipe, process = held
            pipe.close()
            process.kill()
            process.join()


class Projector:
    """MaAI's projection and backchannel passes over a recording, up to `at_once` of them together."""

    def __init__(self, models: Models, at_once: int) -> None:
        """Run passes with `models` in this process and in `at_once - 1` others, each with models of its own."""
        self._models = models
        self._helpers = [Helper(models) for _ in range(at_once - 1)]

    def warm(self) -> None:
        """Build the default models where their passes run, by projecting a frame of silence.

        Raises:
            Exception: as a model's build.
        """
        silence = numpy.zeros((SPEAKERS, FRAME_SAMPLES), dtype=numpy.float32)
        self.frames(silence, bool(self._helpers), DEFAULT_CHECKPOINT)

    def frames(self, samples: numpy.ndarray, backchannel: bool, checkpoint: Checkpoint) -> numpy.ndarray:
        """Return a row per frame of `samples` `(2, n)`: the measures of both speakers, in `columns` order.

        The backchannel model predicts its second channel's speaker while the first speaks, so it reads the pair in
        both orders.

        No helper keeps a pass or a result of a call that raised.

        Raises:
            ValueError: a model gave another number of results than the audio has frames.
            InfrastructureFault: a helper process could not start or ended.
        """
        passes = [Pass(VAP_MODE, checkpoint, samples)]
        if backchannel:
            passes += [Pass(BACKCHANNEL_MODE, BACKCHANNEL_FILE, pair) for pair in (samples[::-1], samples)]
        away = dict(zip(range(1, len(passes)), self._helpers, strict=False))
        try:
            for k, helper in away.items():
                helper.send(passes[k])
            rows = {k: self._models.run(given) for k, given in enumerate(passes) if k not in away}
            rows |= {k: helper.answer() for k, helper in away.items()}
        except BaseException:
            for helper in self._helpers:
                helper.close()
            raise
        return numpy.concatenate([rows[k] for k in range(len(passes))], axis=1)


def _streamed(model: Any, samples: numpy.ndarray, read: Callable[[dict[str, Any]], list[float]]) -> numpy.ndarray:  # noqa: ANN401 - a `maai.model.Maai`
    """Return `read` of `model`'s result for each frame of `samples` `(2, n)`, streamed from a fresh state."""
    count = samples.shape[1] // FRAME_SAMPLES
    results = model.result_dict_queue
    model.reset_runtime_state()
    while not results.empty():
        results.get()
    rows: list[list[float]] = []
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        for k in range(count):
            x1, x2 = samples[:, k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES]
            model.process(x1, x2)
            while not results.empty():
                rows.append(read(results.get()))
    if len(rows) != count:
        raise ValueError(f"the model returned {len(rows)} frames for {count} of audio")
    return numpy.array(rows, dtype=numpy.float64)


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or a projector."""

    model: Any  # noqa: ANN401 - a StubModel or a Projector


def _at_once(device: str) -> int:
    """Return how many passes run together, and on the CPU leave torch one thread for each.

    On the CPU, one per thread torch would use: the process's CPUs, or `OMP_NUM_THREADS`. On a GPU one, because a
    request's device peak is read in the worker's process alone.
    """
    if device != "cpu":
        return 1
    import torch  # noqa: PLC0415 - loads when the model is built

    threads = int(torch.get_num_threads())
    torch.set_num_threads(1)
    return min(threads, PASSES)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), the companions
    `BACKCHANNEL_MODEL` and `ENCODER`, `device` and `dtype`, or `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model or companion that is not pinned, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "maai")
    if model is None:
        return State(StubModel())
    device = str(init.get("device", "cpu"))
    companions = [init_companion(init, role, "maai") for role in (BACKCHANNEL_MODEL, ENCODER)]
    projector = Projector(Models(*staged(model, *companions), device, str(init["dtype"])), _at_once(device))
    projector.warm()
    return State(projector)


def _dyad(item: dict[str, Any], faults: FakeFaults) -> tuple[numpy.ndarray, tuple[str, ...], str]:
    """Return the item's `(2, n)` contiguous float32 samples, its channels' names and its clock id.

    Raises:
        ContentFault: the audio is not two channels at `EXPECTED_RATE`, or holds no frame.
    """
    raise_injected(item["id"], faults)
    wire = item["inputs"]["audio"]
    samples, rate, clock_id = wire_audio(wire)
    names = tuple(str(c["name"]) for c in wire["groups"]["audio"]["channels"])
    if len(names) != SPEAKERS:
        raise ContentFault(
            f"maai takes one speaker per channel, two in all, got {len(names)} channels; "
            "signal.mask_by_label makes them of a mix and its turns"
        )
    if rate != EXPECTED_RATE:
        raise ContentFault(f"maai takes {EXPECTED_RATE} Hz audio, got {rate} Hz; resample it first")
    if samples.shape[1] < FRAME_SAMPLES:
        raise ContentFault(f"maai needs at least {FRAME_SAMPLES} samples of audio, got {samples.shape[1]}")
    return numpy.ascontiguousarray(samples, dtype=numpy.float32), names, clock_id


def _frames_of(
    state: State, item: dict[str, Any], faults: FakeFaults, backchannel: bool, checkpoint: Checkpoint
) -> dict[str, Any]:
    """Return the `{"outputs": {"frames": <intervals@3.0 wire form>}}` of `item`, or its typed fault.

    A note says that the audio, which names no language, was taken for English.

    Raises:
        PrecisionMismatch: as `Models.build`.
    """
    try:
        samples, names, clock_id = _dyad(item, faults)
        measures = (*VAP_MEASURES, BACKCHANNEL_MEASURE) if backchannel else VAP_MEASURES
        values = state.model.frames(samples, backchannel, checkpoint)
        if not numpy.isfinite(values).all():
            raise ValueError("the model returned a value that is not finite")
        starts = [k * FRAME_NS for k in range(len(values))]
        ends = [start + FRAME_NS for start in starts]
        columns = [f"{m}.{speaker}" for m in measures for speaker in names]
        frames = scores_wire(starts, ends, values, columns, clock_id, FRAME_NS)
        return {"outputs": {"frames": frames}, "notes": [assumed_english("maai")]}
    except PrecisionMismatch:
        raise
    except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
        return {"error": exc}


def _checkpoint(given: Mapping[str, Any]) -> Checkpoint:
    """Return the `checkpoint` of the backend params.

    Raises:
        ValueError: on another param, or a checkpoint the model does not have.
    """
    unknown = sorted(set(given) - {"checkpoint"})
    if unknown:
        raise ValueError(f"unknown backend params {unknown}; known: ['checkpoint']")
    for known in get_args(Checkpoint):
        if given.get("checkpoint", DEFAULT_CHECKPOINT) == known:
            return known  # type: ignore[no-any-return]
    raise ValueError(f"unknown checkpoint {given['checkpoint']!r}; known: {list(get_args(Checkpoint))}")


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"frames": <intervals@3.0 wire form>}}` per item, or its typed fault.

    `params` holds the task's `backchannel` and `backend_params` (`checkpoint`).

    Raises:
        ValueError: on an unknown backend param or checkpoint.
    """
    checkpoint = _checkpoint(params.get("backend_params", {}))
    faults, backchannel = injected(params), bool(params.get("backchannel", True))
    return [_frames_of(state, item, faults, backchannel, checkpoint) for item in items]
