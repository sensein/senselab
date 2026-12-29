"""The contract suite every declared task and backend gets by being declared (testing.md §3).

`contract_cases(registry)` returns `(id, case)` pairs; a case is a no-argument callable that raises
`AssertionError` (or the validation error it provokes) when the declaration breaks the contract.
Ids are `<task>::<case>` and `<backend>::<case>`; a backend name declared under several tasks is
written `<task>/<backend>`.

Task cases: `params_round_trip` and `params_reject_unknown`. Backend cases, each building call identities
with `key_builder` (default `call_identity_of`): `key_deterministic`; `key_changes_with_<field>` for every
`CallIdentity` field, except that a batch formation or chunk grid the backend does not declare output-affecting gets
`key_ignores_<field>`; `key_ignores_<field>` for every other `Placement` field and every
`ExecutionContext` field (none is a `CallIdentity` field); `key_independent_of_hash_seed`; and
`content_fault_isolated`, which runs the backend's worker on its load stub. That case sends each input in its wire form;
a host backend (`Env.host()`) also gets `reads_the_values_of_a_call`, which gives its worker the values themselves, as a
call does. Each param of the task or the backend whose
default is a `DeclaredParams` adds `block_<param>_given`.

`backend_license` derives the backend's code license from `lock_records(backend)` and checks every package record
and the result against the license table; it is skipped when no `lock_records` is given.

`key_independent_of_hash_seed` builds the base call's key in two interpreters started with
`PYTHONHASHSEED=1` and `PYTHONHASHSEED=2`. Each imports the params models and the key builder by
`__module__` and `__qualname__`, so they must be defined at module level.
"""

import contextlib
import functools
import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Final, TypeVar

import numpy
from pydantic import BaseModel, ValidationError
from senselab_worker.digest import identity_digest, npy_digest
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import FaultClass, UnsupportedInput
from senselab_worker.files import OUTPUT_DIR_KEY
from senselab_worker.units import NS_PER_S

from senselab_core.kernel._base import Frozen, thawed
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import (
    OUTPUT_AFFECTING,
    PROBE_KEY,
    WHOLE_KEY,
    BackendSpec,
    DeclaredParams,
    Registry,
    TaskParams,
    TaskSpec,
    backend_label,
    blocks,
    kernel_types,
    list_item,
)
from senselab_core.kernel.identity import Attestation, CallIdentity, ExecutionContext, ModelRef, ResolvedModel
from senselab_core.kernel.results import (
    Embedding,
    EmbeddingRows,
    Events,
    Intervals,
    TextSpans,
    Transcript,
    TranscriptNode,
    Trials,
)
from senselab_core.kernel.signals import ChannelInfo, IrregularGroup, PlainText, Recording, RegularRecording
from senselab_core.kernel.time import Span, TimeAnchor
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.blobs import video_ports
from senselab_core.runtime.compare import RunConfigFile, Thresholds, compare, holds_content
from senselab_core.runtime.host_worker import HostWorker
from senselab_core.runtime.keys import Call, Placement, call_identity_of, request_components
from senselab_core.runtime.licenses import LockRecords, backend_license, check_license
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.worker_client import WorkerClient
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.synth_video import AVI_FPS, VIDEO_ALIGN, contract_frames, contract_outputs, contract_video

Case = Callable[[], None]
P = TypeVar("P", bound=BaseModel)
KeyBuilder = Callable[[Call, Placement], CallIdentity]
"""`call_identity_of`'s call shape."""

HASH_SEEDS: tuple[str, str] = ("1", "2")
"""The `PYTHONHASHSEED` values `key_independent_of_hash_seed` builds a key under."""

HASH_SEED_TIMEOUT_S: Final = 120  # invariant: a test-harness bound on one child interpreter
"""How long one `key_independent_of_hash_seed` interpreter may take to import and build a key."""

BASE_MODEL = ResolvedModel(ref=ModelRef.parse("contract/model@main"), identity="0" * 40)
"""The pinned model every key case's base call carries."""

VARIED_MODEL = ResolvedModel(ref=ModelRef.parse("contract/model@main"), identity="1" * 40)
"""The pinned model `key_changes_with_model` puts in place of `BASE_MODEL`."""

VARIED_COMPANION = Companion(role="contract", model=f"contract/companion@{'1' * 40}")
"""The companion `key_changes_with_companion_models` puts in place of the backend's own."""

BASE_SERVICE = Attestation(
    engine_version="0", served_model="contract/model", model_identity="0" * 40, config_digest="c"
)
"""The service attestation every key case of a server backend starts from."""
VARIED_SERVICE = BASE_SERVICE.model_copy(update={"config_digest": "d"})
"""The attestation `key_changes_with_service` puts in place of `BASE_SERVICE`."""

KEY_FORMAT_FIELDS: frozenset[str] = frozenset({"schema_version"})
"""Key fields fixed by the key format rather than by a call; their case varies the key directly."""

PLACEMENT_ONLY: tuple[str, ...] = tuple(
    f.name for f in fields(Placement) if f.name not in {"backend", "backend_params"} | OUTPUT_AFFECTING
)
"""`Placement` fields that never reach a key."""

WORKER_TIMEOUT_S: Final = 60  # invariant: a test-harness bound on a stub worker
"""How long `content_fault_isolated` gives a worker to load its stub, and then to answer one request."""


AUDIO_RATE = 16_000
"""The sampling rate of the contract audio."""

AUDIO_FRAMES = 1_600
"""The length of the contract audio, 100 ms: above the declared minimum of every audio backend."""


NOISE_LAG_SAMPLES = 100
"""The most samples one contract series of `_noise` lags another: under `signal.synchronize`'s probe range."""


def _tone(item: str, port: str, frames: int) -> numpy.ndarray:
    """Return `frames` samples of a tone, its phase set by the item and port."""
    phase = int(identity_digest("contract-probe@1", [item, port])[:8], 16) % 1000
    return numpy.sin(2.0 * numpy.pi * (numpy.arange(frames) + phase) / 40.0).astype(numpy.float32)


def _noise(item: str, port: str, frames: int) -> numpy.ndarray:
    """Return `frames` samples of white noise, started up to `NOISE_LAG_SAMPLES` samples late.

    Series of it differ only by that lag, and noise matches itself at one lag only, so a pair is synchronisable.
    """
    lag = _digits(item, port) % NOISE_LAG_SAMPLES
    samples = numpy.random.default_rng(0).standard_normal(frames + NOISE_LAG_SAMPLES)
    return samples.astype(numpy.float32)[lag : lag + frames]


def _group(samples: numpy.ndarray) -> dict[str, Any]:
    """Return the wire form of a one-channel regular group of `samples` at `AUDIO_RATE`."""
    return {
        "format": "regular-group@3.0",
        "channels": [{"name": "ch0", "type": "audio", "units": "FS", "placement": None, "reference": None}],
        "sampling_rate": float(AUDIO_RATE),
        "data": numpy.asarray(samples, dtype=numpy.float32)[None, :],
        "source": None,
        "source_stamp": None,
        "decoded": None,
    }


def _regular_series(item: str, port: str, frames: int = AUDIO_RATE) -> dict[str, Any]:
    """Return the wire form of a one-channel regular group of `frames` samples of `_noise`, in g: a second at 16 kHz."""
    group = _group(_noise(item, port, frames))
    return {**group, "channels": [{**group["channels"][0], "name": "x", "type": "accel", "units": "g"}]}


def _audio(item: str, port: str, frames: int = AUDIO_FRAMES) -> dict[str, Any]:
    """Return the wire form of mono audio of `frames` samples of `_tone`, anchored on its identity."""
    return _audio_of(_tone(item, port, frames))


def _audio_of(samples: numpy.ndarray) -> dict[str, Any]:
    """Return the wire form of mono audio of `samples` at `AUDIO_RATE`, anchored on its identity."""
    group = {k: v for k, v in _group(samples).items() if k != "format"}
    data = group["data"]
    fields = {"npy": npy_digest("npy@1", data), "sampling_rate": float(AUDIO_RATE), "channels": group["channels"]}
    identity = "content:" + identity_digest("audio@4", fields)
    return {
        "format": "audio@3.0",
        "groups": {"audio": group},
        "anchor": {"clock_id": identity, "absolute_start_ns": None},
        "identity": identity,
    }


def _text(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of a short text naming a person and a phone number, its digits set by the item and port."""
    digits = int(identity_digest("contract-probe@1", [item, port])[:4], 16) % 10_000  # invariant: four phone digits
    return PlainText(content=f"Maria Lopez called {port} from 617-555-{digits:04d} about item {item}.").model_dump()


def _video(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of a synthetic video whose length and pattern are set by the item and port."""
    return contract_video(item, port, _digits(item, port))


_DIGIT_VALUES = 16**4  # `_digits` is four hex digits: 0 .. _DIGIT_VALUES - 1


def _digits(item: str, port: str) -> int:
    return int(identity_digest("contract-probe@1", [item, port])[:4], 16)


def video_frames(item: str, port: str) -> int:
    """Return the frame count of the contract video of `item` on `port`."""
    return contract_frames(_digits(item, port))


def _recording_audio(inputs: dict[str, Any], types: Mapping[str, str], item: str) -> dict[str, Any]:
    """Return `inputs` with each audio beside a video replaced by a tone as long as the longest video: one recording."""
    videos = [p for p, t in types.items() if t == "Video"]
    if not videos:
        return inputs
    frames = -(-max(video_frames(item, p) for p in videos) * AUDIO_RATE // AVI_FPS)
    return {p: _audio(item, p, frames) if types[p] == "Audio" else v for p, v in inputs.items()}


CONTRACT_SPAN_NS = 1_000_000_000  # invariant: the generated intervals and events lie within one second
CONTRACT_TIMES_NS = (100_000_000, 900_000_000)  # invariant: where an item sets a boundary, inside the span
CONTRACT_STEP_NS = 1  # invariant: a nanosecond grid holds any time a contract value carries
TRANSCRIPT_PORT = "transcript"
"""The port whose contract transcript has the text the contract `TextSpans` are over; others add a digit of the port."""


def _probe_text(item: str) -> str:
    return f"{item}: call Ada Lovelace on 555 0100"


def _transcript(item: str, port: str, frames: int = AUDIO_FRAMES) -> dict[str, Any]:
    """Return the wire form of a one-segment transcript of timed words that fill `frames` of audio.

    On port `TRANSCRIPT_PORT` its text is the one `_text_spans` are over; on another its last word is set by the port.
    """
    text = _probe_text(item) if port == TRANSCRIPT_PORT else f"{_probe_text(item)} {_digits(item, port) % 7}"
    words = text.split()
    total = frames * NS_PER_S // AUDIO_RATE
    each = total // len(words)
    clock = "contract-clock"
    nodes = tuple(
        TranscriptNode(text=w, span=Span(start_ns=i * each, end_ns=(i + 1) * each, clock_id=clock))
        for i, w in enumerate(words)
    )
    whole = Span(start_ns=0, end_ns=each * len(words), clock_id=clock)
    segment = TranscriptNode(text=text, span=whole, children=nodes)
    return wire_form(
        Transcript(
            segments=(segment,), extent=Span(start_ns=0, end_ns=total, clock_id=clock), time_step_ns=CONTRACT_STEP_NS
        )
    )


def _spread_time(item: str, port: str) -> int:
    """Return a time inside `CONTRACT_TIMES_NS`, spread over all of it by the item and port."""
    low, high = CONTRACT_TIMES_NS
    return low + _digits(item, port) * ((high - low) // _DIGIT_VALUES)


def _intervals(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of two speaker turns with one value column, their boundary set by the item and port."""
    cut = _spread_time(item, port)
    return wire_form(
        Intervals(
            start_ns=[0, cut],
            end_ns=[cut, CONTRACT_SPAN_NS],
            label=numpy.array(["spk0", "spk1"]),
            clock_id="contract-clock",
            time_step_ns=CONTRACT_STEP_NS,
            value_names=("probe",),
            value_units=("1",),
            values=numpy.array([[0.0], [1.0]]) + _digits(item, port) % 7,
        )
    )


def _events(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of two labelled instants, the first set by the item and port."""
    first = _spread_time(item, port)
    return wire_form(
        Events(
            time_ns=numpy.array([first, CONTRACT_SPAN_NS], dtype=numpy.int64),
            label=numpy.array(["spk0", "spk1"]),
            value=None,
            clock_id="contract-clock",
            time_step_ns=CONTRACT_STEP_NS,
        )
    )


def _recording(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of a recording of one irregular accelerometer channel: 200 samples 5 to 15 ms apart."""
    rng = numpy.random.default_rng(_digits(item, port))
    times = numpy.cumsum(rng.integers(5_000_000, 15_000_000, 200)).astype(numpy.int64)
    channel = ChannelInfo(name="x", type="accel", units="g")
    group = IrregularGroup(channels=(channel,), timestamps_ns=times, data=_tone(item, port, 200)[None, :])
    return wire_form(
        Recording(groups={"motion": group}, anchor=TimeAnchor(clock_id="contract-clock", absolute_start_ns=None))
    )


def _trials(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of four trials, two of each kind, over three-dimensional embeddings."""
    rng = numpy.random.default_rng(_digits(item, port))
    first = rng.standard_normal((4, 3)) + 1.0
    return wire_form(
        Trials(
            first=first,
            second=first + 0.1 * rng.standard_normal((4, 3)) * numpy.array([[1], [5], [1], [5]]),
            same=numpy.array([True, False, True, False]),
            space="contract-space",
        )
    )


def _text_spans(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of two spans over the item's text, each scored as `call` and `phone`.

    The second span has a third label, set by the port.
    """
    text = PlainText(content=_probe_text(item))
    label = "name" if _digits(item, port) % 2 else "person"
    return wire_form(
        TextSpans.over(
            text,
            start=[0, 0, 3, 3, 3],
            end=[1, 1, 9, 9, 9],
            label=numpy.array(["call", "phone", "call", "phone", label]),
            score=[0.25, 0.75, 0.5, 0.25, 0.25],
        )
    )


def _embedding(item: str, port: str) -> dict[str, Any]:
    """Return the wire form of an eight-dimensional embedding in `contract-space`, set by the item and port."""
    rng = numpy.random.default_rng(_digits(item, port))
    return wire_form(Embedding(vector=rng.standard_normal(8).astype(numpy.float32) + 1.0, space="contract-space"))


def _embedded(item: str, port: str) -> list[object]:
    """Return the wire forms of two embeddings as rows, with a third row missing, and of one more, a direction each."""
    one, *others = (_embedding(item, f"{port}{i}") for i in range(3))
    vectors = numpy.array([*(e["vector"] for e in others), numpy.full(8, numpy.nan)], dtype=numpy.float32)
    return [wire_form(EmbeddingRows(vectors=vectors, missing=(None, None, "too-short"), space=one["space"])), one]


def _timed(item: str, port: str) -> list[object]:
    """Return the wire forms of two results of times, one per turn of `_intervals`."""
    return [_intervals(item, f"{port}0"), _intervals(item, f"{port}1")]


WIRE_INPUTS: Mapping[str, Callable[[str, str], object]] = {
    "json": lambda item, port: f"{item}:{port}",
    "RegularSeries": _regular_series,
    "RegularRecording": lambda item, port: wire_form(
        RegularRecording.from_group(from_wire_form(_regular_series(item, port)))  # type: ignore[arg-type]
    ),
    "Sequenced": _regular_series,
    "Recording": _recording,
    "Audio": _audio,
    "Video": _video,
    "Text": _text,
    "Transcript": _transcript,
    "Intervals": _intervals,
    "Events": _events,
    "Embedding": _embedding,
    "list[Embedding]": lambda item, port: [_embedding(item, f"{port}{i}") for i in range(3)],
    "EmbeddingRows": lambda item, port: wire_form(  # one for each row of `_intervals`
        EmbeddingRows(vectors=numpy.array([[_digits(item, port), 1.0], [2.0, 1.0]]), missing=(None, None), space="s")
    ),
    "list[Embedded]": _embedded,
    "list[Timed]": _timed,
    "list[Intervals]": _timed,
    "list[Transcript]": lambda item, port: [_transcript(item, f"{port}{i}") for i in range(3)],
    "Trials": _trials,
    "TextSpans": _text_spans,
}
"""Per input port type, the wire value `content_fault_isolated` sends for an item id and port."""


def _kernel(value: object) -> object:
    """Return the kernel value of a wire form, any other value as it is."""
    return from_wire_form(value) if isinstance(value, Mapping) and "format" in value else value


def _wire(value: object) -> object:
    """Return the wire form of a kernel value, any other value as it is."""
    return wire_form(value) if isinstance(value, Frozen) else value


class InputFormError(TypeError):
    """A task's input form (`TaskSpec.input_forms`) returns other than one value of its port's type for one input."""


def _formed(task: TaskSpec, port: str, kind: str, value: Any) -> Any:  # noqa: ANN401 - a wire form or a list of them
    """Return the wire `value` of `port`, of type `kind`, in the form `task` declares for it (`TaskSpec.input_forms`).

    An element of a list port that accepts absences (`TaskSpec.absent`) may be `Absent`.

    Raises:
        InputFormError: the form's value is not of type `kind`, or two calls on `value` differ.
    """
    if port not in task.input_forms:
        return value
    form = task.input_forms[port]
    module, _, function = form.partition(":")
    make = getattr(importlib.import_module(module), function)
    element = list_item(kind)
    decoded = [_kernel(v) for v in value] if element else _kernel(value)
    made = [make(decoded) for _ in range(2)]
    expected: tuple[type, ...] = (kernel_types().get(element or kind, type(decoded)),)
    if element and task.absent.get(port) == "accept":
        expected = (*expected, Absent)
    found = made[0] if element else [made[0]]
    where = f"{task.name}: input form {form} of port {port!r}"
    if not isinstance(found, list) or not all(isinstance(v, expected) for v in found):
        raise InputFormError(f"{where} returned {type(made[0]).__name__}, not {kind}")
    wired = [[_wire(v) for v in m] if element else _wire(m) for m in made]
    if _comparable(wired[0]) != _comparable(wired[1]):
        raise InputFormError(f"{where} returned two values for one input; a form is deterministic")
    return wired[0]


SERIES_TYPES = ("RegularSeries", "Sequenced")
"""The port types a series of samples may be wired into: the audio and accelerometry cases of `_like_keeps_class`."""

FAULTED_ITEM = "b"
"""The item `content_fault_isolated` makes the stub model fail, through the request's `_fault` param."""


BASE_CONTEXT: Mapping[str, Any] = {
    "env_lock": "env-lock",
    "platform": "linux-x86_64",
    "wheel_set": "wheel-set",
    "numerics": {"class": "fp32"},
    "decoder": None,
    "driver": {"cuda": "12.8"},
    "host": "host",
    "protocol": "protocol",
    "model_source": "hf",
    "env_license": {
        "expression": "MIT",
        "commercial_use": "yes",
        "copyleft": "none",
        "attribution": True,
        "gated": False,
        "source": "env lock",
        "verified": {"date": "2026-11-02", "how": "pep639"},
    },
}
"""An execution context whose fields the context cases vary one at a time."""


def contract_cases(
    registry: Registry,
    *,
    key_builder: KeyBuilder = call_identity_of,
    hash_seed_timeout_s: float = HASH_SEED_TIMEOUT_S,
    lock_records: LockRecords | None = None,
) -> list[tuple[str, Case]]:
    """Return the contract cases of every task and backend in `registry`, with their ids.

    Each `key_independent_of_hash_seed` interpreter may take `hash_seed_timeout_s` seconds.
    """
    cases: list[tuple[str, Case]] = []
    for task in registry.tasks():
        cases += [(f"{task.name}::{case}", functools.partial(fn, task)) for case, fn in _task_cases(task)]
        for backend in registry.backends(task.name):
            label = backend_label(registry, backend)
            cases += [
                (f"{label}::{case}", functools.partial(fn, task, backend))
                for case, fn in _backend_cases(backend, key_builder, hash_seed_timeout_s, lock_records)
            ]
            cases += [
                (f"{label}::block_{name}_given", functools.partial(_block_given, key_builder, name, task, backend))
                for name in (*blocks(task.params), *blocks(backend.params))
            ]
    return cases


Start = Callable[[TaskSpec, BackendSpec], AbstractContextManager[Any]]
"""Starts a worker of a backend for a task and stops it on exit: what `batch_invariance_cases` runs requests on."""

NOT_REQUESTED: Final = "not-requested"
"""The `Absent` cause of an output the call's params chose not to compute (`absent_causes.yaml`)."""
ABSENT_FORMAT: Final = Absent.model_fields["format"].default
"""The format tag of an `Absent` wire form."""
LENGTH_CYCLE: Final = 4  # invariant: item i's audio is (1 + i % 4) contract lengths, so every batch mixes lengths
"""How many audio lengths the items of a batch-invariance case cycle through."""


def probed_sizes(profile: ExecutionProfile) -> tuple[int, ...]:
    """Return the batch sizes pydra's probe tries under `profile`: each power of two from 2 to its `quantum_items`."""
    return tuple(2**k for k in range(1, profile.pool.quantum_items.bit_length()))


def batch_invariance_cases(
    registry: Registry,
    *,
    sizes: Sequence[int],
    start: Start,
    thresholds: Thresholds | None = None,
    speech: numpy.ndarray | None = None,
) -> list[tuple[str, Case]]:
    """Return `test_batch_invariant_<backend>` for every backend in `registry`, with its case.

    A backend that declares no batch invariance is never batched, so its case is skipped. Otherwise the case
    starts the backend's worker with `start` (`started_by` a `RealWorkers` runs it on its env and model),
    runs `max(sizes)` items alone and then in batches of each of `sizes` (`probed_sizes`), each request carrying the
    backend's default params as a pool call sends them (`backend_params`; its evidence records their
    `catalogue.backend_params_digest`). Every item must succeed alone and fill an output port, and every port must
    hold content (`compare.holds_content`) on all but the backend's `empty_outputs_allowed` items, a port every item
    answers `Absent` of cause `not-requested` being satisfied; its batched outputs must agree with them under
    `thresholds` (the packaged run
    config's when None) by `compare`. An audio input is a prefix of `speech` (mono samples at `AUDIO_RATE`), the
    items' lengths cycling through `LENGTH_CYCLE` fractions of it; without `speech`, a tone of that many
    `AUDIO_FRAMES`.
    """
    return [
        (
            f"test_batch_invariant_{backend_label(registry, backend)}",
            functools.partial(_batch_invariant, task, backend, tuple(sizes), start, thresholds, speech),
        )
        for task in registry.tasks()
        for backend in registry.backends(task.name)
    ]


def started_by(workers: Callable[[str, str], Any]) -> Start:
    """Return the `Start` of `workers(task, backend)` (`RealWorkers`), which stops each worker at its next start."""

    @contextlib.contextmanager
    def start(task: TaskSpec, backend: BackendSpec) -> Iterator[Any]:
        yield workers(task.name, backend.name)

    return start


def run_first(
    task: TaskSpec,
    backend: BackendSpec,
    worker: Any,  # noqa: ANN401 - as `Start`
    speech: numpy.ndarray | None = None,
) -> dict[str, Any]:
    """Return what `worker`, a started worker of `backend`, answers for the first item of its batch-invariance case."""
    [result] = worker.run(_batch_items(task, 1, speech, backend.min_frame_px, backend), probe_request(task, backend))
    found: dict[str, Any] = result
    return found


def _batch_items(
    task: TaskSpec,
    count: int,
    speech: numpy.ndarray | None,
    min_frame_px: int | None = None,
    backend: BackendSpec | None = None,
) -> list[dict[str, Any]]:
    types = task.inputs if backend is None else backend.inputs_for(task)
    missing = sorted(set(types.values()) - set(WIRE_INPUTS))
    assert not missing, f"input port types {missing} of {task.name!r} have no contract input; add them to WIRE_INPUTS"

    def value(i: int, port: str, kind: str) -> object:
        frames = 0 if speech is None else speech.size * (1 + i % LENGTH_CYCLE) // LENGTH_CYCLE
        if kind == "Audio" and speech is not None:
            return _audio_of(speech[:frames])
        if kind == "Transcript" and speech is not None and "Audio" in types.values():
            return _transcript(f"i{i}", port, frames)
        if kind == "Audio":
            return _audio(f"i{i}", port, AUDIO_FRAMES * (1 + i % LENGTH_CYCLE))
        if kind == "Video" and min_frame_px is not None:
            return contract_video(f"i{i}", port, _digits(f"i{i}", port), -(-min_frame_px // VIDEO_ALIGN) * VIDEO_ALIGN)
        return WIRE_INPUTS[kind](f"i{i}", port)

    generated = {
        f"i{i}": _recording_audio({port: value(i, port, kind) for port, kind in types.items()}, types, f"i{i}")
        for i in range(count)
    }
    return _formed_items(task, types, generated)


def _not_requested(value: object) -> bool:
    """Whether wire form `value` is an `Absent` of cause `NOT_REQUESTED`: an output the params chose not to compute."""
    return isinstance(value, Mapping) and value.get("format") == ABSENT_FORMAT and value.get("cause") == NOT_REQUESTED


def _check_filled(outputs: Sequence[Mapping[str, Any]], allowed: int) -> None:
    """Check that each item fills a port, and that every port is filled on all but `allowed` of the items' `outputs`.

    A port that every item answers `NOT_REQUESTED` is satisfied; any other `Absent` is empty.

    Raises:
        AssertionError: naming the item that fills no port, or the port and how many items left it empty.
    """
    for port in sorted({port for one in outputs for port in one}):
        if all(_not_requested(one.get(port)) for one in outputs):
            continue
        empty = sum(1 for one in outputs if not holds_content(one.get(port)))
        assert empty <= allowed, (
            f"port {port!r} is empty for {empty} of {len(outputs)} items alone; the backend allows {allowed}"
        )
    for i, one in enumerate(outputs):
        assert any(holds_content(value) for value in one.values()), f"item i{i} fills no output port alone"


def _batch_invariant(  # noqa: PLR0913 - the task and backend, then the case's settings
    task: TaskSpec,
    backend: BackendSpec,
    sizes: tuple[int, ...],
    start: Start,
    thresholds: Thresholds | None,
    speech: numpy.ndarray | None,
) -> None:
    if not backend.batch_invariant:
        raise unittest.SkipTest(f"{backend.name!r} declares no batch invariance, so it is never batched")
    items = _batch_items(task, max(sizes), speech, backend.min_frame_px, backend)
    params = probe_request(task, backend)
    bounds = thresholds if thresholds is not None else RunConfigFile.load().thresholds
    with start(task, backend) as worker:
        alone = [worker.run([item], params)[0] for item in items]
        for item, one in zip(items, alone, strict=True):
            assert "outputs" in one, f"item {item['id']} failed alone: {one.get('error')}"
        _check_filled([one["outputs"] for one in alone], backend.empty_outputs_allowed)
        for size in sizes:
            batched = [r for i in range(0, len(items), size) for r in worker.run(items[i : i + size], params)]
            for item, one, many in zip(items, alone, batched, strict=True):
                where = f"item {item['id']} in a batch of {size}"
                assert "outputs" in many, f"{where} failed: {many.get('error')}"
                found = compare(one["outputs"], many["outputs"], bounds)
                assert found.agree, f"{where} differs from its result alone at {found.paths}"


SLICE_PROBES: Mapping[str, Any] = {"dataset.fitted.peaks.{profile}": {"prominence": 0.0}}
"""The sample value of each declared profile slice, by its declared name, that contract requests carry."""


def probe_params(task: TaskSpec) -> TaskParams:
    """Return the task's params built from defaults, a field that declares a `PROBE_KEY` sample taking it.

    Raises:
        AssertionError: if a required field declares no sample.
    """
    probes: dict[str, Any] = {}
    for name, field in task.params.model_fields.items():
        try:
            probes[name] = task.params.contract_sample(name)
        except KeyError:
            assert not field.is_required(), f"required param {name!r} of {task.name!r} declares no {PROBE_KEY!r} sample"
    return task.params.model_validate(probes)


def probe_request(task: TaskSpec, backend: BackendSpec | None = None) -> dict[str, Any]:
    """Return the params of a contract request: `probe_params`, and `slices` with each declared slice's sample.

    A declared slice with no entry in `SLICE_PROBES` is sent no value. A task with a video output is sent the
    directory its worker writes into (`OUTPUT_DIR_KEY`). With a `backend`, the request carries its default params as a
    pool call sends them (`backend_params`).
    """
    params = probe_params(task).model_dump(mode="json")
    names = zip(task.profile_slices, task.resolved_slices(params), strict=True)
    slices = {name: SLICE_PROBES[declared] for declared, name in names if declared in SLICE_PROBES}
    outputs = {OUTPUT_DIR_KEY: str(contract_outputs())} if video_ports(task) else {}
    backend_params = {} if backend is None else {"backend_params": backend.params().model_dump(mode="json")}
    return {**params, **({"slices": slices} if slices else {}), **outputs, **backend_params}


def _task_cases(task: TaskSpec) -> list[tuple[str, Callable[[TaskSpec], None]]]:
    return [("params_round_trip", _params_round_trip), ("params_reject_unknown", _params_reject_unknown)]


def _backend_cases(
    backend: BackendSpec, build: KeyBuilder, hash_seed_timeout_s: float, lock_records: LockRecords | None
) -> list[tuple[str, Callable[[TaskSpec, BackendSpec], None]]]:
    cases: list[tuple[str, Callable[[TaskSpec, BackendSpec], None]]] = [
        ("key_deterministic", functools.partial(_key_deterministic, build)),
        ("output_affecting_produced", _output_affecting_produced),
    ]
    for f in CallIdentity.model_fields:
        if f in OUTPUT_AFFECTING and f not in backend.output_affecting:
            cases.append((f"key_ignores_{f}", functools.partial(_key_ignores_placement, build, f)))
        else:
            cases.append((f"key_changes_with_{f}", functools.partial(_key_changes_with, build, f)))
    cases += [(f"key_ignores_{f}", functools.partial(_key_ignores_placement, build, f)) for f in PLACEMENT_ONLY]
    cases += [
        (f"key_ignores_{f}", functools.partial(_key_ignores_context, build, f)) for f in ExecutionContext.model_fields
    ]
    cases.append(
        ("key_independent_of_hash_seed", functools.partial(_key_independent_of_hash_seed, build, hash_seed_timeout_s))
    )
    cases.append(("content_fault_isolated", _content_fault_isolated))
    if backend.env.kind == "host":
        cases.append(("reads_the_values_of_a_call", _reads_the_values_of_a_call))
    cases.append(("like_keeps_class", _like_keeps_class))
    if backend.min_input_ns is not None:
        cases.append(("input_below_declared_minimum_is_content_fault", _input_below_minimum))
    cases.append(("backend_license", functools.partial(_backend_license, lock_records)))
    return cases


def _output_affecting_produced(task: TaskSpec, backend: BackendSpec) -> None:
    produced: dict[str, object] = dict(request_components(backend))
    missing = [c for c in backend.output_affecting if produced[c] is None]
    assert not missing, f"{backend.name!r} declares {missing} output-affecting, and no request produces a value for it"
    assert backend.batch_invariant or "batch_formation" in backend.output_affecting, (
        f"{backend.name!r} is not batch-invariant and does not declare batch_formation output-affecting"
    )


def _backend_license(lock_records: LockRecords | None, task: TaskSpec, backend: BackendSpec) -> None:
    if lock_records is None:
        raise unittest.SkipTest("no lock records supplied; nothing to derive a license from")
    records = lock_records(backend)
    for name, record in records.items():
        if record is not None:
            check_license(record)
    derived = backend_license(backend, records)
    assert check_license(derived) == derived, "the derived license does not match its expression"


def _params_round_trip(task: TaskSpec) -> None:
    params = probe_params(task)
    assert task.params.model_validate_json(params.model_dump_json()) == params, "params do not survive JSON"
    assert task.params.model_validate(params.model_dump()) == params, "params do not survive a dict"
    assert task.params.model_json_schema()["type"] == "object"


def _params_reject_unknown(task: TaskSpec) -> None:
    known = list(task.params.model_fields)
    probe = f"{known[0]}_" if known else "unknown_param"
    try:
        task.params.model_validate({**probe_params(task).model_dump(), probe: 0})
    except ValidationError as e:
        message = str(e)
    else:
        raise AssertionError(f"{task.params.__name__} accepted the unknown key {probe!r}")
    assert probe in message, f"the error does not name the unknown key {probe!r}: {message}"
    if known:
        assert "did you mean" in message and repr(known[0]) in message, f"no suggestion of {known[0]!r}: {message}"


def base_call(task: TaskSpec, backend: BackendSpec) -> tuple[Call, Placement]:
    """Return the call and placement every key case starts from: default params, `BASE_MODEL`, every component set.

    A server backend's call carries `BASE_SERVICE`.
    """
    call = Call(
        task=task,
        params=probe_params(task),
        inputs={port: "content:" + identity_digest("contract-probe@1", ["input", port]) for port in task.inputs},
        model=BASE_MODEL,
        service=None if backend.server is None else BASE_SERVICE,
    )
    placement = Placement(
        backend=backend,
        backend_params=backend.params(),
        device=backend.devices[0],
        batch_formation="contract-batches",
        chunk_grid="contract-grid",
    )
    return call, placement


BASE = ExecutionContext.model_validate(BASE_CONTEXT)
"""`BASE_CONTEXT` as an execution context."""


def _key_deterministic(build: KeyBuilder, task: TaskSpec, backend: BackendSpec) -> None:
    call, placement = base_call(task, backend)
    key = build(call, placement)
    assert build(*base_call(task, backend)).digest() == key.digest(), "the same call gave two keys"
    again = build(
        replace(
            call,
            params=task.params.model_validate_json(call.params.model_dump_json()),
            inputs=dict(reversed(list(call.inputs.items()))),
        ),
        replace(
            placement, backend_params=backend.params.model_validate_json(placement.backend_params.model_dump_json())
        ),
    )
    assert again.digest() == key.digest(), "input order or a params JSON round trip changed the key"


def _perturbed(field: str, value: object) -> object:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, str):
        return value + "~"
    if value is None:
        return "perturbed"
    if isinstance(value, Mapping):
        return {**value, "~": "perturbed"}
    raise TypeError(f"no perturbation for field {field!r} holding {type(value).__name__}; extend _perturbed")


def _varied_params(model: type[P], params: P) -> P:
    dumped = params.model_dump(mode="json")
    for name, value in dumped.items():
        try:
            varied = model.model_validate({**dumped, name: _perturbed(name, value)})
        except (ValidationError, TypeError):
            continue
        if varied != params:
            return varied
    raise unittest.SkipTest(f"no field of {model.__name__} can be varied generically; nothing to vary")


def _leaves(block: Mapping[str, Any], *path: str) -> Iterator[tuple[tuple[str, ...], object]]:
    """Yield the path and value of each member of `block` that is no mapping, at any depth."""
    for name, value in block.items():
        if isinstance(value, Mapping):
            yield from _leaves(value, *path, name)
        else:
            yield (*path, name), value


def _others(value: object) -> list[object]:
    """Return values of the kind of `value` other than it, one of which most constraints allow."""
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, (int, float)):
        return [value + 1, value / 2] if value else [value + 1]
    return [value + "~"] if isinstance(value, str) else []


def _block_given(build: KeyBuilder, name: str, task: TaskSpec, backend: BackendSpec) -> None:
    """Check the block `name` of `task`'s or `backend`'s params (`_check_block`)."""
    call, placement = base_call(task, backend)
    if name in blocks(task.params):
        _check_block(name, call.params, lambda p: build(replace(call, params=p), placement).digest())
    if name in blocks(backend.params):
        _check_block(
            name, placement.backend_params, lambda p: build(call, replace(placement, backend_params=p)).digest()
        )


def _check_block(name: str, params: P, key_of: Callable[[P], str]) -> None:
    """Check that the block `name` given whole or left out is one key, that a changed value is another, and its errors.

    A value left out of a filled block, an optional one too, is the packaged one. A block declared whole refuses a
    missing part, and an optional one left out is the member's own default.
    """
    model, default = type(params), blocks(type(params))[name]
    others = params.model_dump(mode="json", exclude={name})
    whole = default.model_dump(mode="json")
    is_whole = WHOLE_KEY in model.model_json_schema()["properties"][name]

    def given(block: Mapping[str, Any]) -> P:
        return model.model_validate({**others, name: block})

    key = key_of(model.model_validate(others))
    assert key_of(given(whole)) == key, f"{name} given whole is another key"
    varied = set[str]()
    for path, value in _leaves(whole):
        at = ".".join((name, *path))
        rest = _with(whole, path)
        if is_whole:
            _check_part_of_whole(given, rest, path, at, default)
        else:
            assert key_of(given(_with({}, path, value))) == key, f"naming the default of {at} is another key"
            assert key_of(given(rest)) == key, f"{at} left out is not the packaged value"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            _refused(functools.partial(given, _with(whole, path, True)), at, "got True")
        for other in _others(value):
            try:
                changed = given(_with(whole, path, other))
            except ValidationError:
                continue
            varied.add(at)
            assert key_of(changed) != key, f"changing {at} did not change the key"
    assert varied, f"no value of {name} can be varied generically"
    unknown = f"{next(iter(type(default).model_fields))}_"
    _refused(functools.partial(given, {**whole, unknown: 0}), name, f"unknown param {unknown!r}; did you mean")


def _check_part_of_whole(
    given: Callable[[Mapping[str, Any]], BaseModel],
    rest: Mapping[str, Any],
    path: tuple[str, ...],
    at: str,
    default: DeclaredParams,
) -> None:
    """Check what a whole block makes of the member `path` left out of it, when it is a part of the block itself."""
    if len(path) > 1:
        return
    (part,), name = path, at.partition(".")[0]
    field = type(default).model_fields[part]
    if field.is_required():
        _refused(functools.partial(given, rest), name, f"whole or not at all; missing: {[part]}")
    else:
        found = getattr(getattr(given(rest), name), part)
        assert found == field.get_default(call_default_factory=True), f"{at} left out is not its own default"


_LEFT_OUT: Final = object()


def _with(block: Mapping[str, Any], path: tuple[str, ...], value: object = _LEFT_OUT) -> dict[str, Any]:
    """Return `block` with the member at `path` set to `value`, or left out."""
    head, *tail = path
    if tail:
        return {**block, head: _with(block.get(head, {}), tuple(tail), value)}
    rest = {k: v for k, v in block.items() if k != head}
    return rest if value is _LEFT_OUT else {**rest, head: value}


def _refused(build: Callable[[], object], at: str, message: str) -> None:
    """Check that `build` is refused at the param path `at` with `message`."""
    try:
        build()
    except ValidationError as err:
        errors = [(".".join(map(str, e["loc"])), e["msg"]) for e in err.errors()]
        assert any(loc == at and message in said for loc, said in errors), f"{at}: expected {message!r}, got {errors}"
    else:
        raise AssertionError(f"{at} was accepted; expected {message!r}")


def _varied_call(field: str, call: Call, placement: Placement) -> tuple[Call, Placement]:  # noqa: PLR0911 - one return per key field
    """Return the call and placement with the one declaration or argument behind key field `field` changed."""
    task, backend = call.task, placement.backend
    if field in ("task", "task_version"):
        attr = "name" if field == "task" else "version"
        changed = task.model_copy(update={attr: getattr(task, attr) + "~"})
        return replace(call, task=changed), replace(
            placement, backend=backend.model_copy(update={"task": changed.name})
        )
    if field in ("backend", "backend_version"):
        attr = "name" if field == "backend" else "version"
        return call, replace(placement, backend=backend.model_copy(update={attr: getattr(backend, attr) + "~"}))
    if field == "companion_models":
        return call, replace(placement, backend=backend.model_copy(update={"companions": (VARIED_COMPANION,)}))
    if field == "params":
        return replace(call, params=_varied_params(task.params, call.params)), placement
    if field == "backend_params":
        return call, replace(placement, backend_params=_varied_params(backend.params, placement.backend_params))
    varied_call: dict[str, Any] = {
        "model": VARIED_MODEL,
        "profile_slices": {"profile": "profile:" + identity_digest("contract-probe@1", ["slice"])},
        "service": VARIED_SERVICE,
    }
    if field in varied_call:
        if field == "service" and call.service is None:
            raise unittest.SkipTest(f"{backend.name!r} is not a server backend; no service to vary")
        return replace(call, **{field: varied_call[field]}), placement
    if field in OUTPUT_AFFECTING:
        return call, _placed(placement, field, f"{getattr(placement, field)}~")
    raise AssertionError(f"CallIdentity.{field} has no contract variation: add it to _varied_call or KEY_FORMAT_FIELDS")


def _placed(placement: Placement, field: str, value: object) -> Placement:
    changes: dict[str, Any] = {field: value}
    return replace(placement, **changes)


def _key_changes_with(build: KeyBuilder, field: str, task: TaskSpec, backend: BackendSpec) -> None:
    call, placement = base_call(task, backend)
    key = build(call, placement)
    if field in KEY_FORMAT_FIELDS:
        dumped = key.model_dump()
        changed = CallIdentity.model_validate({**dumped, field: _perturbed(field, dumped[field])})
    else:
        changed = build(*_varied_call(field, call, placement))
    assert changed.digest() != key.digest(), f"varying the {field} of a call left its key unchanged"


def _key_ignores_placement(build: KeyBuilder, field: str, task: TaskSpec, backend: BackendSpec) -> None:
    call, placement = base_call(task, backend)
    varied = _placed(placement, field, _perturbed(field, getattr(placement, field)))
    assert build(call, varied).digest() == build(call, placement).digest(), f"the placement's {field} reached the key"


def _key_ignores_context(build: KeyBuilder, field: str, task: TaskSpec, backend: BackendSpec) -> None:  # noqa: ARG001 - a backend case's signature
    assert field not in CallIdentity.model_fields, f"context field {field!r} is also a call identity field"


_SEED_PROBE = """
import importlib, json, sys
spec = json.loads(sys.stdin.read())
sys.path[:] = spec["path"]
from senselab_core.kernel.declare import BackendSpec, TaskSpec
from senselab_core.testing.contracts import base_call, import_qualified
task = TaskSpec(**spec["task"], params=import_qualified(*spec["params"]))
backend = BackendSpec(**spec["backend"], params=import_qualified(*spec["backend_params"]))
print(import_qualified(*spec["builder"])(*base_call(task, backend)).digest())
"""


def import_qualified(module: str, qualname: str) -> Any:  # noqa: ANN401
    """Return the object named `qualname` in `module`, importing the module."""
    obj: Any = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _qualified(obj: Any, what: str) -> list[str]:  # noqa: ANN401
    module, qualname = getattr(obj, "__module__", None), getattr(obj, "__qualname__", None)
    if not module or not qualname or "<" in qualname:
        raise AssertionError(f"the {what} {obj!r} is not importable by name; define it at module level")
    return [module, qualname]


def _key_independent_of_hash_seed(build: KeyBuilder, timeout: float, task: TaskSpec, backend: BackendSpec) -> None:
    spec = {
        "path": sys.path,
        "task": task.model_dump(mode="json", exclude={"params"}),
        "params": _qualified(task.params, "params model"),
        "backend": backend.model_dump(mode="json", exclude={"params"}),
        "backend_params": _qualified(backend.params, "backend params model"),
        "builder": _qualified(build, "key builder"),
    }
    digests = {}
    for seed in HASH_SEEDS:
        try:
            proc = _run_seed_probe(spec, seed, timeout)
        except subprocess.TimeoutExpired as err:
            raise AssertionError(f"building the key under PYTHONHASHSEED={seed} took over {timeout} s") from err
        assert proc.returncode == 0, f"building the key under PYTHONHASHSEED={seed} failed:\n{proc.stderr}"
        digests[seed] = proc.stdout.strip()
    assert len(set(digests.values())) == 1, f"the key depends on the hash seed: {digests}"


def _run_seed_probe(spec: dict[str, Any], seed: str, timeout: float) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        [sys.executable, "-c", _SEED_PROBE],
        input=json.dumps(spec),
        env={**os.environ, "PYTHONHASHSEED": seed},
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def _on_clock(value: object, clock: str) -> object:
    """Return `value` with every `clock_id` in it, however deep, naming `clock`."""
    if isinstance(value, dict):
        return {k: clock if k == "clock_id" and isinstance(v, str) else _on_clock(v, clock) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_on_clock(v, clock) for v in value]
    return value


def _on_one_clock(inputs: dict[str, Any]) -> dict[str, Any]:
    """Return `inputs` with each unanchored one on the clock of the one anchored recording among them, if any."""
    anchored = [v["anchor"]["clock_id"] for v in inputs.values() if isinstance(v, dict) and "anchor" in v]
    if len(anchored) != 1:
        return inputs
    return {p: v if isinstance(v, dict) and "anchor" in v else _on_clock(v, anchored[0]) for p, v in inputs.items()}


def contract_items(
    task: TaskSpec, ids: Sequence[str] = ("a", "b", "c"), backend: BackendSpec | None = None
) -> list[dict[str, Any]]:
    """Return one contract item per id of `ids`, holding a wire value for each input port of `task`.

    A port is of the type `backend` reads it as (`BackendSpec.inputs_for`). An item with one anchored recording has
    every other input on the recording's clock, as inputs of one recording are; an audio beside a video lasts as long
    as the video (`_recording_audio`). Each input is then in the form its port declares (`TaskSpec.input_forms`).
    """
    types = task.inputs if backend is None else backend.inputs_for(task)
    missing = sorted(set(types.values()) - set(WIRE_INPUTS))
    assert not missing, f"input port types {missing} of {task.name!r} have no contract input; add them to WIRE_INPUTS"
    generated = [_recording_audio({port: WIRE_INPUTS[t](i, port) for port, t in types.items()}, types, i) for i in ids]
    return _formed_items(task, types, dict(zip(ids, generated, strict=True)))


def _formed_items(
    task: TaskSpec, types: Mapping[str, str], generated: Mapping[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return an item per id of `generated` with each input in its declared form, on one clock (`_on_one_clock`).

    Raises:
        InputFormError: as `_formed`, or a form collapses items whose generated values differ to one value.
    """
    formed = {i: {p: _formed(task, p, types[p], v) for p, v in inputs.items()} for i, inputs in generated.items()}
    for port in sorted(task.input_forms.keys() & types.keys()):
        before = {_fingerprint(inputs[port]) for inputs in generated.values()}
        after = {_fingerprint(inputs[port]) for inputs in formed.values()}
        if len(before) > 1 and len(after) == 1:
            raise InputFormError(
                f"{task.name}: input form {task.input_forms[port]} of port {port!r} made {len(before)} distinct "
                f"inputs {len(after)} values; a form keeps items apart"
            )
    return [{"id": i, "inputs": _on_one_clock(inputs)} for i, inputs in formed.items()]


def _fingerprint(value: object) -> str:
    """Return a string equal for two wire values exactly when they compare equal (`_comparable`)."""
    return json.dumps(_comparable(value), sort_keys=True, default=repr)


def _content_fault_isolated(task: TaskSpec, backend: BackendSpec) -> None:
    """Run the backend's worker on its load stub; a content fault on one item leaves its batch-mates unchanged."""
    items = contract_items(task, backend=backend)
    params = probe_request(task, backend)
    with tempfile.TemporaryDirectory(prefix="senselab-contract-") as scratch:
        with stub_worker(backend, Path(scratch)) as w:
            clean = w.run(items, params)
            faulted = w.run(items, {**params, FAULT_KEY: {"fail_items": [FAULTED_ITEM]}})
        assert not any(Path(scratch).iterdir()), "the worker's array directory was left behind"
    assert all("outputs" in r for r in clean), f"a fault-free run failed: {clean}"
    assert faulted[1].get("error", {}).get("fault") is FaultClass.CONTENT, f"item b did not fail as content: {faulted}"
    assert _comparable((faulted[0], faulted[2])) == _comparable((clean[0], clean[2])), (
        "a content fault on b changed its batch-mates"
    )


def _reads_the_values_of_a_call(task: TaskSpec, backend: BackendSpec) -> None:
    """Run the host backend in this process on its load stub, on the values a call gives it, not on their wire form."""

    def given(value: object) -> object:
        return [_kernel(v) for v in value] if isinstance(value, list) else _kernel(value)

    wired = contract_items(task, backend=backend)
    items = [{**item, "inputs": {p: given(v) for p, v in item["inputs"].items()}} for item in wired]
    worker = HostWorker(backend.worker, init=thawed(backend.load_stub), size_of=lambda _: 0)
    try:
        failed = [r["error"] for r in worker.run(items, probe_request(task, backend)) if "error" in r]
    finally:
        worker.close()
    assert not failed, (
        f"{backend.name!r} cannot read the values a call gives it, objects of {dict(backend.inputs_for(task))}: "
        f"{failed[0]['type']}: {failed[0]['message']}"
    )


def _retargeted(value: object, clock: str) -> object:
    """Return a wire form that names a clock (`clock_id`) naming `clock`, any other value as it is."""
    return {**value, "clock_id": clock} if isinstance(value, dict) and "clock_id" in value else value


def _like_keeps_class(task: TaskSpec, backend: BackendSpec) -> None:
    """Run the backend on audio and on accelerometry: each output `like` a series is of its input's class.

    A class the task names as one it does not take (`UnsupportedInput`) is skipped; any other fault is a failure, and
    the task must take at least one class. The accelerometry source is 1 kHz, above twice any probe cutoff; it and the
    audio are sent as they are, every other input in its declared form.
    """
    from senselab_core.testing.synth import accelerometry  # noqa: PLC0415 - synth imports the runtime

    types = backend.inputs_for(task)
    ports = {out: port for out, port in task.like.items() if types[port] in SERIES_TYPES}
    if not ports:
        raise unittest.SkipTest(f"{task.name!r} has no output like a RegularSeries")
    sources = {"audio": _audio("a", "series", AUDIO_RATE), "accelerometry": wire_form(accelerometry(1.0, 1000.0))}
    params = probe_request(task, backend)
    with tempfile.TemporaryDirectory(prefix="senselab-contract-") as scratch, stub_worker(backend, Path(scratch)) as w:
        for out_port, in_port in ports.items():
            kept = []
            for name, source in sources.items():
                kind = type(from_wire_form(source))
                clock = from_wire_form(source).anchor.clock_id  # type: ignore[attr-defined]
                inputs = {p: _retargeted(_formed(task, p, t, WIRE_INPUTS[t]("a", p)), clock) for p, t in types.items()}
                [result] = w.run([{"id": "a", "inputs": {**inputs, in_port: source}}], params)
                if "outputs" not in result:
                    assert result["error"]["type"] == UnsupportedInput.__name__, f"{name}: {result}"
                    continue
                form = result["outputs"][out_port]
                forms = form if isinstance(form, list) else [form]
                assert forms and all(type(from_wire_form(f)) is kind for f in forms), f"{name} did not keep its class"
                kept.append(name)
            assert kept, f"{task.name!r} takes neither audio nor accelerometry"


def _input_below_minimum(task: TaskSpec, backend: BackendSpec) -> None:
    """Run the backend's worker on its load stub: audio one sample under `min_input_ns` is a content fault.

    Audio of exactly `min_input_ns` is accepted.
    """
    assert backend.min_input_ns is not None
    types = backend.inputs_for(task)
    ports = [p for p, t in types.items() if t == "Audio"]
    assert ports, f"{backend.name!r} declares min_input_ns but {task.name!r} takes no Audio input"
    minimum = -(-backend.min_input_ns * AUDIO_RATE // NS_PER_S)
    assert minimum > 1, f"min_input_ns {backend.min_input_ns} is under two samples at {AUDIO_RATE} Hz"

    def item(frames: int) -> dict[str, Any]:
        made = {p: _audio("a", p, frames) if p in ports else WIRE_INPUTS[t]("a", p) for p, t in types.items()}
        return {"id": "a", "inputs": {p: _formed(task, p, types[p], v) for p, v in made.items()}}

    params = probe_request(task, backend)
    with tempfile.TemporaryDirectory(prefix="senselab-contract-") as scratch, stub_worker(backend, Path(scratch)) as w:
        [short] = w.run([item(minimum - 1)], params)
        [enough] = w.run([item(minimum)], params)
    assert short.get("error", {}).get("fault") is FaultClass.CONTENT, f"{minimum - 1} samples were not refused: {short}"
    assert "outputs" in enough, f"{minimum} samples, the declared minimum, were refused: {enough}"


def _comparable(value: object) -> object:
    """Return `value` with each array replaced by its `npy_digest`, so results holding arrays compare with `==`."""
    if isinstance(value, numpy.ndarray):
        return npy_digest("npy@1", value)
    if isinstance(value, Mapping):
        return {k: _comparable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_comparable(v) for v in value]
    return value


@contextlib.contextmanager
def stub_worker(backend: BackendSpec, scratch: Path) -> Iterator[WorkerClient]:
    """Yield the backend's worker, loaded once on its stub with arrays under `scratch`; stop it on exit."""
    from senselab_core.runtime.execution.providers import open_backend_worker  # noqa: PLC0415 - pydra, on use

    with open_backend_worker(
        source_tree_python(),
        backend,
        {},
        init=thawed(backend.load_stub),
        array_parent=scratch,
        load_timeout=WORKER_TIMEOUT_S,
        request_timeout=WORKER_TIMEOUT_S,
    ) as worker:
        yield worker
