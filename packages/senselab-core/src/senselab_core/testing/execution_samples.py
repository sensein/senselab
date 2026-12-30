"""Samples of the job engine's documents and records, for the value contracts."""

from collections.abc import Callable

from senselab_worker.faults import ContentFault

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.identity import Attestation, EnvLock, ModelIdentity, gather_identity
from senselab_core.kernel.placement import NodePlacement
from senselab_core.kernel.time import ClockFrame, TimeAnchor
from senselab_core.runtime.execution.events import Event, LoopEnd, PlacementRecord, PoolHold
from senselab_core.runtime.execution.executor import (
    AbsentRead,
    Carried,
    CutFile,
    DecodedStream,
    ElementRef,
    EncodeMode,
    EntryAddress,
    FaultRecord,
    GivenRead,
    GraphScope,
    InputRef,
    JobRef,
    LanguageNote,
    PlanFragment,
    PortRef,
    Producer,
    Raised,
    ResultRef,
    Rounding,
    Unplaced,
    UpstreamRef,
    Validation,
    ValueClocks,
    WorkerSpec,
)
from senselab_core.runtime.execution.lineage import AbsentValueRead, DroppedRead, InputRead, ValueRead
from senselab_core.runtime.execution.services import ServiceEntry
from senselab_core.runtime.execution.stored_inputs import StoredRead
from senselab_core.runtime.site_placement import CurrentValues

Register = Callable[..., None]

_PLAN = "ab" * 32
_CHECKSUM = "python-" + "ab" * 32
_OTHER_CHECKSUM = "python-" + "cd" * 32
_INPUT = "content:" + "cd" * 32
_OUTPUT = "output:" + "ef" * 32
_PORT = "content:" + "34" * 32
_HASHER = "56" * 32
_FINGERPRINT = "78" * 32
_LINEAGE = "9a" * 32
_ENTRY = EntryAddress(checksum=_CHECKSUM, fingerprint=_FINGERPRINT)
_OTHER_ENTRY = EntryAddress(checksum=_OTHER_CHECKSUM, fingerprint=_FINGERPRINT)
_STORED = UpstreamRef(
    entry=_ENTRY,
    outputs="output:" + "12" * 32,
    lineage=_LINEAGE,
    port="value",
    port_identity=_PORT,
    port_hasher=_HASHER,
)
_READ = StoredRead(
    ref=_STORED,
    task="t",
    declared="Audio",
    key=InputRef(input_identity=_PORT, input_hasher=_HASHER),
    port_type="Audio",
    policy=_HASHER,
)
_PRODUCER = Producer(entry=_ENTRY, outputs=_OUTPUT, lineage=_LINEAGE, port="value")
_GATHER = gather_identity([_PORT])
_LOOP_END = LoopEnd(rounds=2, stopped="max-rounds")
_UNPLACED = Unplaced(segment=1, backend="mms", fault="content", message="a segment holds 10 ms")
_GIVEN = GivenRead(port_identity=_INPUT)
_ABSENT = AbsentRead(absent=Absent(cause_class="content", cause="unfitted"), port_identity=_PORT, port_hasher=_HASHER)


def _placement() -> NodePlacement:
    return NodePlacement(
        backend="b",
        backend_version="1",
        backend_params={},
        stack="s",
        env="host",
        device="cpu",
        batch_size=2,
        resource_class="cpu",
    )


def register_execution_samples(register: Register) -> None:
    """Register the samples of every type here through `register` (`values.register_samples`)."""
    live = TimeAnchor(clock_id="s", absolute_start_ns=2**60).model_dump()
    register(
        ClockFrame,
        lambda: [ClockFrame(), ClockFrame.of({"a": TimeAnchor(clock_id="s", absolute_start_ns=2**60)})],
        invalid_updates=[{"pairs": (("b", live), ("a", live))}, {"pairs": (("a", live), ("a", live))}],
    )
    register(
        ValueClocks,
        lambda: [ValueClocks(), ValueClocks(names=("a", "b"), recording="a", step_ns=1)],
        invalid_updates=[{"names": ("",)}, {"recording": ""}, {"step_ns": 0}],
    )
    jobs = (JobRef(plan_hash=_PLAN, node="n", element=(0,)), JobRef(plan_hash=_PLAN, node="n", element=(1,)))
    register(JobRef, lambda: list(jobs), invalid_updates=[{"plan_hash": "x"}, {"element": (-1,)}, {"node": "a.b"}])
    faults = (
        FaultRecord.from_exception(ContentFault("bad input")),
        FaultRecord.from_exception(RuntimeError()),
    )
    register(
        FaultRecord,
        lambda: list(faults),
        invalid_updates=[
            {"fault": "other"},
            {"gap": True, "charged": True},
            {"fault": "resource", "charged": True},
            {"type": ""},
        ],
    )
    register(
        Raised,
        lambda: [
            Raised(error="own"),
            Raised(error="python/builtins.KeyError", at=("numpy/numpy.linalg._linalg:inv:3", "own")),
        ],
        invalid_updates=[{"error": "KeyError"}, {"error": "a b"}, {"at": ("numpy/numpy.linalg",)}],
    )
    register(
        PlanFragment,
        lambda: [
            PlanFragment(
                plan_hash=_PLAN,
                node="n",
                jobs=jobs,
                inputs=({"x": _INPUT}, {"x": _PORT}),
                reads=({}, {"x": (_STORED,)}),
                placement=_placement(),
            ),
            PlanFragment(
                plan_hash=_PLAN,
                node="n",
                jobs=jobs[:1],
                inputs=({"xs": _GATHER},),
                reads=({"xs": (_STORED,)},),
                placement=_placement(),
            ),
            PlanFragment(
                plan_hash=_PLAN,
                node="n",
                jobs=jobs[:1],
                inputs=({"xs": gather_identity([_PORT, _PORT])},),
                reads=({"xs": (_STORED, _ABSENT)},),
                placement=_placement(),
            ),
            PlanFragment(
                plan_hash=_PLAN,
                node="n",
                jobs=jobs[:1],
                inputs=({"xs": gather_identity([_PORT, _INPUT])},),
                reads=({"xs": (_STORED, _GIVEN)},),
                placement=_placement(),
            ),
            PlanFragment(
                plan_hash=_PLAN,
                node="n",
                jobs=jobs[:1],
                inputs=({},),
                placement=_placement(),
            ),
        ],
        invalid_updates=[
            {"format": "plan-fragment@13.0"},
            {"format": "plan-fragment@4.0"},
            {"inputs": ()},
            {"jobs": ()},
            {"reads": ({"x": (_STORED,)},)},
            {"reads": ({}, {"x": (_STORED.model_copy(update={"port_identity": _INPUT}),)})},
        ],
    )
    register_ref_samples(register, jobs, faults)
    register_absent_read_samples(register)
    register_node_input_samples(register)
    register_event_samples(register, jobs, faults)


def register_absent_read_samples(register: Register) -> None:
    """Register the samples of `AbsentRead`, `GivenRead`, and the records of what a job read."""
    register(
        Producer,
        lambda: [_PRODUCER, _PRODUCER.model_copy(update={"port": "segments", "item": 1})],
        invalid_updates=[{"outputs": _INPUT}, {"lineage": "l"}, {"port": ""}, {"item": -1}],
    )
    register(
        InputRead,
        lambda: [
            InputRead(port="audio", port_identity=_INPUT),
            InputRead(port="text", port_identity=_PORT, position=1),
        ],
        invalid_updates=[{"port": ""}, {"position": -1}, {"port_identity": _OUTPUT}, {"kind": "value"}],
    )
    register(
        ValueRead,
        lambda: [
            ValueRead(port="audio", producer=_PRODUCER, port_identity=_PORT, port_hasher=_HASHER),
            ValueRead(port="text", producer=_PRODUCER, port_identity=_INPUT, port_hasher=_HASHER),
        ],
        invalid_updates=[{"port": ""}, {"producer": None}, {"port_identity": _OUTPUT}, {"port_hasher": "h"}],
    )
    absent = AbsentValueRead(
        port="audio",
        cause_class=_ABSENT.absent.cause_class,
        cause=_ABSENT.absent.cause,
        port_identity=_PORT,
        port_hasher=_HASHER,
    )
    register(
        AbsentValueRead,
        lambda: [
            absent,
            absent.model_copy(update={"position": 1}),
            absent.model_copy(update={"producer": _PRODUCER}),
            absent.model_copy(update={"unnamed": True}),
        ],
        invalid_updates=[{"cause_class": "other"}, {"cause": ""}, {"port_identity": _OUTPUT}, {"port_hasher": "h"}],
    )
    dropped = DroppedRead(port="items", position=1, cause_class=_ABSENT.absent.cause_class, cause=_ABSENT.absent.cause)
    register(
        DroppedRead,
        lambda: [
            dropped,
            dropped.model_copy(update={"producer": _PRODUCER}),
            dropped.model_copy(update={"position": None, "unnamed": True}),
        ],
        invalid_updates=[{"port": ""}, {"position": -1}, {"cause_class": "other"}, {"cause": ""}],
    )
    register(GivenRead, lambda: [_GIVEN], invalid_updates=[{"port_identity": _OUTPUT}])
    register(
        AbsentRead,
        lambda: [
            _ABSENT,
            _ABSENT.model_copy(update={"absent": Absent(cause_class="content", cause="not-routed")}),
            _ABSENT.model_copy(update={"producer": _PRODUCER}),
            _ABSENT.model_copy(update={"unnamed": True}),
        ],
        invalid_updates=[
            {"absent": {"cause_class": "other", "cause": "unfitted"}},
            {"producer": {"entry": _ENTRY.model_dump()}},
            {"producer": _PRODUCER.model_dump(), "unnamed": True},
            {"port_identity": _OUTPUT},
            {"port_hasher": "h"},
        ],
    )


def register_ref_samples(register: Register, jobs: tuple[JobRef, ...], faults: tuple[FaultRecord, ...]) -> None:
    """Register the samples of `ResultRef`, `UpstreamRef` and `ElementRef`, which name `jobs` and `faults`."""
    register(
        ResultRef,
        lambda: [
            ResultRef(job=jobs[0], key_digest=_CHECKSUM, entry=_ENTRY, output_identity=_OUTPUT, lineage=_LINEAGE),
            ResultRef(job=jobs[1], key_digest=_CHECKSUM, failure=faults[0]),
            ResultRef(
                job=jobs[0],
                key_digest=_CHECKSUM,
                entry=_ENTRY,
                output_identity=_OUTPUT,
                lineage=_LINEAGE,
                served="exact",
                port_identities={"audio": _PORT},
                port_hashers={"audio": _HASHER},
                lengths_ns={"audio": 0},
            ),
            ResultRef(
                job=jobs[0],
                key_digest=_CHECKSUM,
                entry=_ENTRY,
                output_identity=_OUTPUT,
                lineage=_LINEAGE,
                port_identities={"segments": _PORT, "ok": _INPUT},
                port_hashers={"segments": _HASHER, "ok": _HASHER},
                element_identities={"segments": (_INPUT, _PORT)},
                element_hashers={"segments": (_HASHER, _HASHER)},
                scalars={"ok": True},
            ),
        ],
        invalid_updates=[
            {"key_digest": "k"},
            {"entry": _OTHER_ENTRY.model_dump()},
            {"output_identity": _OUTPUT, "failure": faults[0].model_dump()},
            {"served": "other"},
            {"lineage": "l"},
            {"lengths_ns": {"audio": -1}},
            {"port_identities": {"audio": _OUTPUT}},
            {"port_hashers": {"video": _HASHER}},
            {"element_identities": {"segments": (_INPUT,)}},
            {"element_hashers": {"segments": ("h",)}},
            {"scalars": {"ok": "yes"}},
        ],
    )
    register(
        UpstreamRef,
        lambda: [
            _STORED,
            _STORED.model_copy(update={"item": 1}),
            UpstreamRef(
                entry=_OTHER_ENTRY,
                outputs=_OUTPUT,
                lineage=_LINEAGE,
                port="audio",
                port_identity=_INPUT,
                port_hasher=_HASHER,
                length_ns=5,
            ),
        ],
        invalid_updates=[
            {"entry": {"checksum": "k", "fingerprint": _FINGERPRINT}},
            {"entry": {"checksum": _CHECKSUM, "fingerprint": "f"}},
            {"outputs": _INPUT},
            {"lineage": "l"},
            {"port": ""},
            {"port_identity": _OUTPUT},
            {"port_hasher": "h"},
            {"length_ns": -1},
            {"item": -1},
        ],
    )
    register(
        StoredRead,
        lambda: [_READ, _READ.model_copy(update={"declared": "Video"})],
        invalid_updates=[{"ref": {}}, {"key": {}}, {"task": 1}, {"policy": "p"}],
    )
    register(
        ElementRef,
        lambda: [
            ElementRef(entry=_ENTRY, port="segments", index=0, element_identity=_INPUT, element_hasher=_HASHER),
            ElementRef(
                entry=EntryAddress(checksum=_OTHER_CHECKSUM, fingerprint=_FINGERPRINT),
                port="segments",
                index=2,
                element_identity=_PORT,
                element_hasher=_HASHER,
            ),
        ],
        invalid_updates=[
            {"entry": {"checksum": "k", "fingerprint": _FINGERPRINT}},
            {"port": ""},
            {"index": -1},
            {"element_identity": _OUTPUT},
            {"element_hasher": "h"},
        ],
    )


def register_node_input_samples(register: Register) -> None:
    """Register the samples of a compiled node's inputs: the references, the worker, the carried fields, the scope."""
    register(
        PortRef,
        lambda: [
            PortRef(entry=_ENTRY, port="value", port_identity=_PORT, port_hasher=_HASHER),
            PortRef(entry=_OTHER_ENTRY, port="audio", port_identity=_INPUT, port_hasher=_HASHER),
        ],
        invalid_updates=[
            {"entry": {"checksum": "k", "fingerprint": _FINGERPRINT}},
            {"port": ""},
            {"port_identity": _OUTPUT},
            {"port_hasher": "h"},
        ],
    )
    register(
        EntryAddress,
        lambda: [_ENTRY, _OTHER_ENTRY],
        invalid_updates=[{"checksum": "k"}, {"fingerprint": "f"}],
    )
    register(
        InputRef,
        lambda: [
            InputRef(input_identity=_INPUT, input_hasher=_HASHER),
            InputRef(input_identity=_PORT, input_hasher=_HASHER),
        ],
        invalid_updates=[{"input_identity": _OUTPUT}, {"input_hasher": "h"}],
    )
    register(
        WorkerSpec,
        lambda: [
            WorkerSpec(backend="b", backend_version="1", model=None, env="host", device="cpu"),
            WorkerSpec(
                backend="b",
                backend_version="2",
                model=ModelIdentity(id="org/m", identity="0" * 40),
                env="isolated:x",
                device="cuda:0",
            ),
        ],
        invalid_updates=[{"backend": ""}, {"model": "main"}, {"device": ""}],
    )
    register(
        Carried,
        lambda: [
            Carried(device="cpu", env="host", why="", resource_class="cpu", batch_size=1, partition=None),
            Carried(device="cuda:0", env="isolated:x", why="fits", resource_class="gpu", batch_size=8, partition="p"),
        ],
        invalid_updates=[{"device": ""}, {"batch_size": "many"}],
    )
    register(
        GraphScope,
        lambda: [GraphScope(plan_hash=_PLAN), GraphScope(plan_hash=_PLAN, path="loop/0")],
        invalid_updates=[{"plan_hash": "p"}],
    )
    register(
        EnvLock,
        lambda: [EnvLock(digest="1" * 64), EnvLock(digest="2" * 64)],
        invalid_updates=[{"digest": "lock"}],
    )


def _unplaced_event(job: JobRef) -> Event:
    """Return an `unplaced` event of `job`: segment 1 of its item, left unplaced by `mms`."""
    return Event(
        kind="unplaced",
        node="n",
        job=job,
        key=_CHECKSUM,
        attempt="a",
        ordinal=1,
        writer="w",
        seq=9,
        t_ns=10,
        unplaced=_UNPLACED,
    )


def register_event_samples(register: Register, jobs: tuple[JobRef, ...], faults: tuple[FaultRecord, ...]) -> None:
    """Register the samples of the run events, which name `jobs` and `faults`, and of the run's state."""
    register(
        Event,
        lambda: [
            Event(kind="queued", node="n", job=jobs[0], attempt="a-1", ordinal=1, writer="w", seq=0, t_ns=1),
            Event(
                kind="finished",
                node="n",
                job=jobs[1],
                key=_CHECKSUM,
                attempt="a-2",
                ordinal=2,
                writer="w",
                seq=3,
                placement_digest="12" * 32,
                env="host",
                output=_OUTPUT,
                entry=_ENTRY,
                t_ns=2,
            ),
            Event(
                kind="failed",
                node="n",
                job=jobs[0],
                fault="content",
                failure=faults[0],
                attempt="a",
                ordinal=1,
                writer="w",
                seq=1,
                t_ns=3,
            ),
            Event(
                kind="cache_hit",
                node="n",
                job=jobs[1],
                key=_CHECKSUM,
                reuse="equivalent",
                output=_OUTPUT,
                entry=_ENTRY,
                attempt="a",
                ordinal=1,
                writer="w",
                seq=2,
                t_ns=4,
            ),
            Event(kind="started", node="n", job=jobs[0], attempt="a", ordinal=1, writer="w", seq=4, t_ns=5),
            Event(
                kind="blocked",
                node="n",
                job=jobs[0],
                upstream=("m",),
                attempt="a",
                ordinal=1,
                writer="w",
                seq=5,
                t_ns=6,
            ),
            Event(kind="cancelled", node="n", job=jobs[1], attempt="a", ordinal=1, writer="w", seq=6, t_ns=7),
            Event(
                kind="loop", node="n", job=jobs[0], attempt="a", ordinal=1, writer="w", seq=8, t_ns=9, loop=_LOOP_END
            ),
            _unplaced_event(jobs[0]),
            Event(
                kind="placement",
                attempt="a",
                ordinal=1,
                writer="w",
                seq=7,
                t_ns=8,
                placement=PlacementRecord(
                    resource_class="cpu", verdict="no-hook", used=CurrentValues(max_workers=1, layers={})
                ),
            ),
        ],
        invalid_updates=[
            {"format": "run-event@12.0"},
            {"entry": _OTHER_ENTRY.model_dump()},
            {"kind": "other"},
            {"attempt": ""},
            {"seq": -1},
            {"ordinal": 0},
            {"writer": ""},
            {"t_ns": -1},
            {"fault": "resource"},
            {"reuse": "other"},
            {"key": "k"},
            {"placement_digest": "x"},
            {"upstream": ("",)},
            {"loop": {"rounds": -1, "stopped": "until"}},
        ],
    )
    register_ending_samples(register)
    register_state_samples(register)


def register_ending_samples(register: Register) -> None:
    """Register the samples of how a loop element ended and of the notes an item's result may carry."""
    register(
        LoopEnd,
        lambda: [_LOOP_END, LoopEnd(rounds=1, stopped="until"), LoopEnd(rounds=0, stopped="error")],
        invalid_updates=[{"rounds": -1}, {"stopped": "converged"}],
    )
    register(
        Unplaced,
        lambda: [_UNPLACED, Unplaced(segment=0, backend="qwen-aligner", fault="resource", message="")],
        invalid_updates=[{"segment": -1}, {"backend": ""}, {"fault": "other"}],
    )
    register(
        Rounding,
        lambda: [
            Rounding(port="audio", exponents=(0,), moved=0.0),
            Rounding(port="clips", exponents=(1, -15), moved=3e-8),
        ],
        invalid_updates=[{"port": ""}, {"exponents": ()}, {"moved": -1.0}, {"moved": float("inf")}],
    )
    register(
        LanguageNote,
        lambda: [
            LanguageNote(
                backend="transformers", language_from="detected", languages=("fr", "en"), probabilities=(0.97, 0.91)
            ),
            LanguageNote(backend="mms", language_from="assumed", languages=("en",)),
            LanguageNote(backend="transformers", language_from="not-stated", languages=("und",)),
        ],
        invalid_updates=[
            {"backend": ""},
            {"language_from": "guessed"},
            {"languages": ()},
            {"probabilities": (0.5, 1.5)},
        ],
    )
    read = "content:" + "a" * 64
    register(
        CutFile,
        lambda: [CutFile(input=read, stated=2, held=1), CutFile(input=read, stated=1, held=0)],
        invalid_updates=[{"input": "a"}, {"stated": 0}, {"held": -1}],
    )
    register(
        DecodedStream,
        lambda: [
            DecodedStream(stream=1, picture=True, decoder="PyAV", version="14.2.0"),
            DecodedStream(stream=0, picture=False, decoder="PyAV", version="14.2.0"),
        ],
        invalid_updates=[{"stream": -1}, {"decoder": ""}, {"version": ""}],
    )
    register(
        EncodeMode,
        lambda: [EncodeMode(mode="encode", encoder="libx264"), EncodeMode(mode="remux", encoder="h264_nvenc")],
        invalid_updates=[{"mode": "copy"}, {"encoder": ""}],
    )
    register(
        Validation,
        lambda: [
            Validation(backend="vllm", counts={"bad_label": 1, "clamped": 0}),
            Validation(backend="b", counts={}),
            Validation(backend="b", counts={"held": 2}, spans_ns={"held": [(0, 80)]}),
        ],
        invalid_updates=[{"backend": ""}, {"counts": {"bad_label": -1}}, {"spans_ns": {"held": [(5, 5)]}}],
    )


def register_state_samples(register: Register) -> None:
    """Register the samples of the pool holds and the service entries."""
    register(
        PoolHold,
        lambda: [
            PoolHold(queue="cpu", residency="ab" * 32, epoch=1),
            PoolHold(queue="gpu", residency="cd" * 32, epoch=3),
        ],
        invalid_updates=[{"queue": ""}, {"epoch": 0}],
    )
    attested = [
        Attestation(engine_version="0.31.0", served_model="org/m", model_identity="a" * 40, config_digest="c" * 64),
        Attestation(engine_version="0.32.0", served_model="org/n", model_identity="b" * 40, config_digest="d" * 64),
    ]
    register(Attestation, lambda: list(attested), invalid_updates=[{"engine_version": ""}, {"config_digest": ""}])
    register(
        ServiceEntry,
        lambda: [
            ServiceEntry(identity=attested[0], endpoint="http://127.0.0.1:8000", lease="a" * 32),
            ServiceEntry(identity=attested[1], endpoint="http://127.0.0.1:8001", lease="a" * 32),
        ],
        invalid_updates=[{"format": "service-entry@1.0"}, {"endpoint": ""}, {"lease": ""}],
    )
