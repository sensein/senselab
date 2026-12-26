"""Job formation: one job's call, inputs and clocks; its code license, staleness, the worker's reads and context.

A key holds the batch formation of the request a job is sent in (`request_components`), which the job alone picks
(`batching.formation`). A failure is never stored.
"""

import sysconfig
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from senselab_worker import WIRE_VERSION

from senselab_core.kernel.content import content_identity, input_identity
from senselab_core.kernel.declare import InconsistentInputs, TaskSpec
from senselab_core.kernel.identity import (
    Attestation,
    ExecutionContext,
    IdentityPolicy,
    InputIdentity,
    ResolvedModel,
    gather_identity,
    is_gather,
)
from senselab_core.kernel.license import License
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import (
    FileStamp,
    PlainText,
    Recording,
    StaleSource,
    Text,
    UndecodableSource,
)
from senselab_core.kernel.time import AmbiguousClock
from senselab_core.kernel.wire import WireFormatRetired
from senselab_core.runtime import audio_io, video_io
from senselab_core.runtime.call import InputUnreadable, RunConfig, env_license, host_hardware
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.absence import AbsentNotAccepted, check_accepted
from senselab_core.runtime.execution.executor import AbsentRead, ElementRef, EntryAddress, FaultRecord, JobRef, Read
from senselab_core.runtime.execution.outputs import (
    IdentitiesMismatch,
    JobClocks,
    OutputTypeMismatch,
    presented,
    read_element,
    read_port,
    value_clocks,
)
from senselab_core.runtime.execution.workers import PRECISION
from senselab_core.runtime.hardware import host_token, numerics_class
from senselab_core.runtime.keys import Call, Placement
from senselab_core.runtime.launch import launch, worker_variables
from senselab_core.runtime.network import network_variables
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.vllm_server import attested_fields, server_launch, server_variables

PortReader = Callable[[EntryAddress, str], object]
"""Reads the stored form of one output port of an upstream entry, that member alone.

It raises `FileNotFoundError` when the entry is not stored, `LookupError` when it holds no such port, and `OSError` or
`ValueError` when it cannot be read.
"""
InputReader = Callable[[Path], object]
"""Reads the value of a graph input from its locator."""


@dataclass(frozen=True)
class Upstream:
    """An input read from upstream jobs' outputs: where each element is stored, the source task and port type.

    A gathered input reads every ref, in order, as one list; any other reads its one ref, or its item of a list port.
    An accepted `Absent` (`AbsentRead`) is read as itself.
    """

    refs: tuple[Read, ...]
    task: str
    declared: str
    gathered: bool = False


@dataclass(frozen=True)
class Job:
    """One job: its reference, the call keyed for it, its input values by port and its clocks in the run.

    `call.inputs` holds the identity of each input; `values` holds the value of each graph input, and `upstream`
    names each input read from the result store, which `execute` resolves. `clocks` is the job's `JobClocks`, or the
    fault that refuses it at formation (`job_clocks`).
    """

    ref: JobRef
    call: Call
    values: Mapping[str, object]
    clocks: JobClocks | FaultRecord = field(default_factory=JobClocks)
    upstream: Mapping[str, Upstream] = field(default_factory=dict)


def code_license(run: RunConfig, placement: Placement, call: Call) -> License | None:
    """Return the code license of the backend's env, once `run.licenses`, when given, accepts it and the model's.

    Raises:
        LicenseRefused: the policy refuses the env's or the model's license.
    """
    backend = placement.backend
    code = env_license(backend)
    if run.licenses is not None:
        run.licenses.check(f"the env of backend {backend.name!r}", code)
        if call.model is not None:
            run.licenses.check(f"model {call.model.ref}", call.model.license)
    return code


def stale(job: Job) -> FaultRecord | None:
    """Return the content fault of a job one of whose file-backed inputs no longer matches its stamp, else None."""
    for value in job.values.values():
        for source, stamp, check in _stamped(value):
            try:
                check(stamp, source)
            except (StaleSource, UndecodableSource) as exc:
                return FaultRecord.from_exception(exc)
            except OSError as exc:
                return FaultRecord.from_exception(StaleSource(f"{source} cannot be read: {exc.strerror or exc}"))
    return None


def _stamped(value: object) -> Iterator[tuple[str, FileStamp, Callable[[Any, str], None]]]:
    """Yield `(path, stamp, check)` of each file a value is read from: a recording's stamped groups, a video.

    A list yields those of its members.
    """
    if isinstance(value, list):
        for member in value:
            yield from _stamped(member)
    if isinstance(value, Video):
        yield value.source, value.stamp, video_io.check
    for group in value.groups.values() if isinstance(value, Recording) else ():
        source, stamp = getattr(group, "source", None), getattr(group, "source_stamp", None)
        if source is not None and stamp is not None:
            yield source, stamp, audio_io.check


def member_identities(value: object) -> list[InputIdentity]:
    """Return the identity of each member of a graph input given as a list, in order."""
    assert isinstance(value, list)
    return [input_identity(v) for v in value]


def read_held_input(held: InputReader, locator: Path, identity: str) -> object:
    """Return the graph input of `identity` that `held` reads from `locator`.

    Raises:
        OSError: the file cannot be read.
        IdentitiesMismatch: the file holds a value of another identity.
        ValueError: the file cannot be decoded.
    """
    value = held(locator)
    found = gather_identity(member_identities(value)) if is_gather(identity) else input_identity(value)
    if found != identity:
        raise IdentitiesMismatch(f"the held value is no longer {identity}")
    return value


def _held_values(job: Job, inputs: Mapping[str, Path], held: InputReader) -> dict[str, object] | FaultRecord:
    """Return each graph input of `job` read from its locator in `inputs`, or the gap of the first that cannot be."""
    values: dict[str, object] = {}
    for port, locator in inputs.items():
        try:
            values[port] = read_held_input(held, locator, job.call.inputs[port])
        except IdentitiesMismatch as exc:
            return FaultRecord.gap_of(IdentitiesMismatch.__name__, f"input {port!r}: {exc}")
        except (OSError, ValueError) as exc:
            return FaultRecord.gap_of(InputUnreadable.__name__, f"input {port!r} cannot be read: {exc}")
    return values


def _plain(value: object) -> object:
    return PlainText(content=value.content) if isinstance(value, Text) and not isinstance(value, PlainText) else value


def as_declared(task: TaskSpec, values: Mapping[str, object]) -> dict[str, object]:
    """Return `values` with the value of each `Text` port, and each member of a `list[Text]` port, held as `PlainText`.

    A `Text` that is not plain text, a transcript, is read by the task as the text its content is.
    """
    held: dict[str, object] = {}
    for port, value in values.items():
        declared = task.inputs.get(port)
        if declared == "Text":
            held[port] = _plain(value)
        elif declared == "list[Text]" and isinstance(value, list):
            held[port] = [_plain(v) for v in value]
        else:
            held[port] = value
    return held


def read_inputs(
    job: Job, inputs: Mapping[str, Path], read: PortReader, held: InputReader, policy: IdentityPolicy
) -> Job | FaultRecord:
    """Return `job` with every input read, in the worker that runs it, or the job's failure.

    A graph input is read from its locator in `inputs` through `held` (`read_held_input`). An upstream input is one
    `read` of its ref's entry and port; a ref with an item then reads that item of the list alone (`read_element`).
    Each value read from the store must have the identity under `policy` its ref names, and carry the clocks it names.
    Every value is then `presented` on the job's clocks. A held file that cannot be read (`InputUnreadable`), an
    upstream entry missing from the store or that cannot be read, one stored in a retired wire format, or a value of
    another identity or clocks (`IdentitiesMismatch`, its file or entry replaced since) is an infrastructure gap; an
    entry that lacks its port or item, holds a value not of its declared type, holds an `Absent` its port does not
    accept (`check_accepted`), or gives inputs that break the task's constraints is a content fault of this job.
    A `Text` port holds any `Text` as plain text (`as_declared`).
    """
    clocks = job.clocks
    if isinstance(clocks, FaultRecord):
        return clocks
    values = _held_values(job, inputs, held)
    if isinstance(values, FaultRecord):
        return values
    try:
        for port, up in job.upstream.items():
            found = [_read_upstream(port, up, ref, read, policy) for ref in up.refs]
            if gap := next((f for f in found if isinstance(f, FaultRecord)), None):
                return gap
            values[port] = found if up.gathered else found[0]
            check_accepted(job.call.task, port, values[port])
        values = {p: presented(v, clocks.relabel.get(p, {})) for p, v in values.items()}
        job.call.task.check_inputs(values)
    except (OutputTypeMismatch, InconsistentInputs, AmbiguousClock, AbsentNotAccepted) as exc:
        return FaultRecord.from_exception(exc)
    return replace(job, values=as_declared(job.call.task, values))


def _read_upstream(port: str, up: Upstream, ref: Read, read: PortReader, policy: IdentityPolicy) -> object:
    """Return the value `ref` reads for input `port`, or the gap it is (`read_inputs`).

    Raises:
        OutputTypeMismatch: the entry lacks the port, or holds a value not of its declared type.
    """
    if isinstance(ref, AbsentRead):
        return ref.absent
    try:
        form = read(ref.entry, ref.port)
    except LookupError as exc:
        raise OutputTypeMismatch(f"input {port!r} reads port {ref.port!r}, which {ref.outputs} lacks") from exc
    except (OSError, ValueError) as exc:
        return FaultRecord.gap_of("UpstreamMissing", f"input {port!r} reads {ref.outputs}: {exc}")
    try:
        value = (
            read_port(up.task, ref.port, up.declared, form)
            if ref.item is None
            else read_element(up.task, ref.port, up.declared, form, ref.item)
        )
    except WireFormatRetired as exc:
        return FaultRecord.gap_of("WireFormatRetired", f"input {port!r} reads {ref.outputs}: {exc}")
    carried = ref.clocks.model_copy(update={"origin": None})
    if (content_identity(value, policy), value_clocks(value)) != ((ref.port_identity, ref.port_hasher), carried):
        return FaultRecord.gap_of(
            IdentitiesMismatch.__name__,
            f"input {port!r} reads {ref.outputs} port {ref.port!r}, which is no longer {ref.port_identity}",
        )
    return value


def used(job: Job) -> tuple[tuple[str, str], ...]:
    """Return what a job's execution uses, by port: each graph input, each upstream entry and each `Absent` it reads.

    A graph input given as a list is each of its members, as a gather is each result it reads.
    """
    found: list[tuple[str, str]] = []
    for port, identity in job.call.inputs.items():
        up = job.upstream.get(port)
        if up is not None:
            found += [(port, _used(ref)) for ref in up.refs]
        else:
            given = member_identities(job.values[port]) if is_gather(identity) else [identity]
            found += [(port, member) for member in given]
    return tuple(found)


def _used(ref: Read) -> str:
    """Return what a read uses: the output identity of the result read, else an accepted `Absent`'s content identity."""
    return ref.outputs or ref.port_identity if isinstance(ref, AbsentRead) else ref.outputs


def elements_read(job: Job) -> tuple[tuple[str, ElementRef], ...]:
    """Return each element of an upstream list output `job` reads, by input port, in port order."""
    return tuple(
        (
            port,
            ElementRef(
                entry=r.entry,
                port=r.port,
                index=r.item,
                element_identity=r.port_identity,
                element_hasher=r.port_hasher,
            ),
        )
        for port, up in sorted(job.upstream.items())
        for r in up.refs
        if not isinstance(r, AbsentRead) and r.item is not None
    )


def job_decoder(job: Job) -> str | None:
    """Return the decoder a job's file-backed inputs are read by, or None when none is file-backed."""
    return held_decoder(job.values.values())


def held_decoder(values: Iterable[object]) -> str | None:
    """Return the decoder the file-backed recordings among `values` are read by, or None when none is."""
    for value in (m for v in values for m in (v if isinstance(v, list) else [v])):
        if isinstance(value, Recording) and any(getattr(g, "source", None) is not None for g in value.groups.values()):
            return audio_io.DECODER
    return None


def job_context(  # noqa: PLR0913 - every input a context records
    placement: Placement,
    env: EnvHandle,
    expected: Attestation | None,
    profile: ExecutionProfile,
    model: ResolvedModel | None,
    decoder: str | None,
    code_license: License | None,
    *,
    declared: bool = False,
) -> ExecutionContext:
    """Return the context a job runs in: its env, attestation, network, host token, decoder, model source, license.

    `decoder` reads the job's file-backed inputs (`job_decoder`). The numerics are this host's for the placement's
    device; `declared` gives the device kind and precision alone, for a context built where the job is submitted
    rather than run.
    """
    numerics = (
        {"device_kind": placement.device.partition(":")[0], "precision": PRECISION}
        if declared
        else numerics_class(host_hardware(profile.sizing.device_query_s), placement.device, PRECISION)
    )
    return ExecutionContext(
        **env_fields(placement, env, expected, network_variables(profile.network)),
        platform=sysconfig.get_platform(),
        numerics=numerics,
        decoder=decoder,
        host=host_token(),
        protocol=f"wire@{WIRE_VERSION}",
        model_source=None if model is None else model.ref.source,
        env_license=code_license,
    )


def env_fields(
    placement: Placement, env: EnvHandle, expected: Attestation | None, declared: Mapping[str, str]
) -> dict[str, Any]:
    """Return the env's context fields: with the attestation of a server, the launch digest of any worker process.

    `declared` are the variables the profile sets on every process it starts.
    """
    backend = placement.backend
    if expected is not None:
        assert backend.server is not None
        variables = {**server_variables(backend.server.settings), **declared}
        return attested_fields(env, expected, server_launch(env, variables))
    fields = env.context_fields()
    if backend.env.kind == "host":
        return fields
    started = launch(env.python, worker_variables(backend, declared))
    return {**fields, "driver": {**fields["driver"], "launch_env": started.digest}}
