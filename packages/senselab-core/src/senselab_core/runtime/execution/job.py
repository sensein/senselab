"""Job formation: one job's call, inputs and clocks; its code license, staleness, the worker's reads and context.

A failure is never stored.
"""

import sysconfig
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from senselab_worker import WIRE_VERSION
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab_core.kernel.content import content_identity, input_identity
from senselab_core.kernel.declare import BackendSpec, InconsistentInputs, TaskSpec, kernel_types, list_item
from senselab_core.kernel.identity import (
    Attestation,
    ExecutionContext,
    IdentityPolicy,
    InputIdentity,
    gather_identity,
    is_gather,
)
from senselab_core.kernel.license import License
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import (
    FileStamp,
    IrregularGroup,
    PlainText,
    Recording,
    RegularGroup,
    StaleSource,
    Text,
    UndecodableSource,
)
from senselab_core.kernel.time import AmbiguousClock
from senselab_core.kernel.wire import WireFormatRetired
from senselab_core.runtime import audio_io, video_io
from senselab_core.runtime.call import InputUnreadable, RunConfig, env_license, host_hardware, packaged
from senselab_core.runtime.cut_files import cut
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.absence import AbsentNotAccepted, check_accepted
from senselab_core.runtime.execution.executor import (
    AbsentRead,
    EntryAddress,
    FaultRecord,
    GivenRead,
    JobRef,
    Read,
    UpstreamRef,
)
from senselab_core.runtime.execution.outputs import (
    IdentitiesMismatch,
    JobClocks,
    OutputTypeMismatch,
    presented,
    read_element,
    read_port,
    value_clocks,
)
from senselab_core.runtime.hardware import cpu_record, host_token, numerics_class
from senselab_core.runtime.keys import Call, Placement
from senselab_core.runtime.launch import launch, worker_variables
from senselab_core.runtime.license_gate import judge, refuse
from senselab_core.runtime.model_languages import known_language
from senselab_core.runtime.network import network_variables
from senselab_core.runtime.placement import companion_models
from senselab_core.runtime.precision import precision_of
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.training_data import terms_text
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
    An accepted `Absent` (`AbsentRead`) is read as itself, and a graph input in a list (`GivenRead`) from `Job.members`.
    `outside` holds the refs an earlier run stored, each with its task and port type, where a graph input names it
    (`stored_inputs.StoredRead`).
    """

    refs: tuple[Read, ...]
    task: str
    declared: str
    gathered: bool = False
    outside: Mapping[Read, tuple[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class Job:
    """One job: its reference, the call keyed for it, its input values by port and its clocks in the run.

    `call.inputs` holds the identity of each input; `values` holds the value of each graph input, and `upstream`
    names each input read from the result store, which `execute` resolves. `origins` names, by port, the stored output
    a value of `values` is, where that is known: the job is recorded as reading it, and uses the value as it is.
    `members` holds the value of each graph input that a list of `upstream` names (`GivenRead`), by its identity.
    `clocks` is the job's `JobClocks`, or the fault that refuses it at formation (`job_clocks`). `language` is the
    item's (`known_language`), once it is read.
    """

    ref: JobRef
    call: Call
    values: Mapping[str, object]
    clocks: JobClocks | FaultRecord = field(default_factory=JobClocks)
    upstream: Mapping[str, Upstream] = field(default_factory=dict)
    members: Mapping[InputIdentity, object] = field(default_factory=dict)
    origins: Mapping[str, UpstreamRef] = field(default_factory=dict)
    language: str | None = None


def _span_ns(group: RegularGroup | IrregularGroup) -> int:
    if isinstance(group, IrregularGroup):
        times = group.timestamps_ns
        return int(times[-1] - times[0]) if len(times) else 0
    return int(Fraction(group.frames) * NS_PER_S / Fraction(group.sampling_rate))


def recording_span_ns(value: object) -> int | None:
    """Return the longest span of `value`'s groups in ns when it is a recording, else None."""
    return max(_span_ns(g) for g in value.groups.values()) if isinstance(value, Recording) else None


def _is_recording(declared: str) -> bool:
    found = kernel_types().get(declared)
    return isinstance(found, type) and issubclass(found, Recording)


def job_length_ns(job: Job) -> int | None:
    """Return the longest span of `job`'s recording inputs in ns, None when it has none or one's is not recorded.

    A held input is measured; an upstream input, or an item of one, is its ref's recorded `length_ns`, so no stored
    value is read. A gathered (list) input and an accepted `Absent` do not count.
    """
    lengths = [n for p, v in job.values.items() if p not in job.upstream and (n := recording_span_ns(v)) is not None]
    for up in job.upstream.values():
        for ref in () if up.gathered else up.refs:
            if not isinstance(ref, UpstreamRef):
                continue
            if ref.length_ns is not None:
                lengths.append(ref.length_ns)
            elif _is_recording(up.declared if ref.item is None else (list_item(up.declared) or up.declared)):
                return None
    return max(lengths, default=None)


def cut_files_of(job: Job) -> list[dict[str, object]]:
    """Return a `CutFile` record of each file `job` reads as a graph input that is cut (`cut_files.cut`)."""
    held = [
        (job.call.inputs[port], member)
        for port, value in job.values.items()
        if port not in job.upstream
        for member in (value if isinstance(value, list) else [value])
    ] + list(job.members.items())
    files = [(of, v.source) for of, v in held if isinstance(v, Video)] + [
        (of, g.source)
        for of, v in held
        if isinstance(v, Recording)
        for g in v.groups.values()
        if isinstance(g, RegularGroup) and g.source
    ]
    return [{"input": of, **found._asdict()} for of, path in files if (found := cut(path)) is not None]


def job_text_chars(job: Job) -> int | None:
    """Return the characters of `job`'s held text inputs, None when it holds none; an upstream text is not read."""
    held = [len(v.content) for port, v in job.values.items() if port not in job.upstream and isinstance(v, Text)]
    return sum(held) if held else None


def licenses_of(run: RunConfig, placement: Placement, call: Call) -> tuple[License | None, Mapping[str, str]]:
    """Return the code license of the backend's env and what the run's license policy was set to accept of the call.

    The second is `ExecutionContext.accepted_licenses`.

    Raises:
        LicenseRefused: the policy refuses the env or its tool, the model or a companion the call runs.
    """
    judged = judge(run.license_policy, placement.backend, call.params, call.model, packaged().catalogue)
    refuse(run, judged.refused)
    return env_license(placement.backend), judged.accepted


def model_terms(backend: BackendSpec, call: Call) -> dict[str, str]:
    """Return the license of the weights and the training data of each model `call` runs on `backend`, by model id.

    A model read from a folder is named by its digest, as a record holds no path of this computer.
    """
    catalogue = packaged().catalogue
    models = [
        *(() if call.model is None else (call.model,)),
        *companion_models(backend, call.params, catalogue).values(),
    ]
    return {
        m.identity if m.ref.source == "local" else m.ref.id: terms_text(
            catalogue.license_of(m) or m.license, catalogue.training_data_of(m)
        )
        for m in models
    }


def stale(job: Job) -> FaultRecord | None:
    """Return the content fault of a job one of whose file-backed inputs no longer matches its stamp, else None."""
    for value in (*job.values.values(), *job.members.values()):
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


def _held_values(
    identities: Mapping[str, InputIdentity], inputs: Mapping[str, Path], held: InputReader
) -> dict[str, object] | FaultRecord:
    """Return each graph input of `inputs` read from its locator, or the gap of the first that cannot be.

    Each is under its key, which `identities` gives the identity of.
    """
    values: dict[str, object] = {}
    for key, locator in inputs.items():
        try:
            values[key] = read_held_input(held, locator, identities[key])
        except IdentitiesMismatch as exc:
            return FaultRecord.gap_of(IdentitiesMismatch.__name__, f"input {key!r}: {exc}")
        except (OSError, ValueError) as exc:
            return FaultRecord.gap_of(InputUnreadable.__name__, f"input {key!r} cannot be read: {exc}")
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


def read_inputs(  # noqa: PLR0913 - the job, where its values are held, the two readers and the policy
    job: Job,
    inputs: Mapping[str, Path],
    read: PortReader,
    held: InputReader,
    policy: IdentityPolicy,
    members: Mapping[InputIdentity, Path] | None = None,
) -> Job | FaultRecord:
    """Return `job` with every input read, in the worker that runs it, or the job's failure.

    A graph input is read from its locator in `inputs` through `held` (`read_held_input`), and one in a list from its
    locator in `members`, by identity. An upstream input is one
    `read` of its ref's entry and port; a ref with an item then reads that item of the list alone (`read_element`).
    Each value read from the store must have the identity under `policy` its ref names, and carry the clocks it names.
    Every value is then `presented` on the job's clocks. A held file that cannot be read (`InputUnreadable`), an
    upstream entry missing from the store or that cannot be read, one stored in a retired wire format, or a value of
    another identity or clocks (`IdentitiesMismatch`, its file or entry replaced since) is an infrastructure gap; an
    entry that lacks its port or item, holds a value not of its declared type, holds an `Absent` its port does not
    accept (`check_accepted`), gives inputs that break the task's constraints, or a
    transcript in a language its model is not for (`known_language`) is a content fault of this job.
    A `Text` port holds any `Text` as plain text (`as_declared`).
    """
    clocks = job.clocks
    if isinstance(clocks, FaultRecord):
        return clocks
    values = _held_values(job.call.inputs, inputs, held)
    if isinstance(values, FaultRecord):
        return values
    given = _held_values({i: i for i in members or {}}, members or {}, held)
    if isinstance(given, FaultRecord):
        return given
    try:
        for port, up in job.upstream.items():
            found = [
                given[ref.port_identity] if isinstance(ref, GivenRead) else _read_upstream(port, up, ref, read, policy)
                for ref in up.refs
            ]
            if gap := next((f for f in found if isinstance(f, FaultRecord)), None):
                return gap
            values[port] = found if up.gathered else found[0]
            check_accepted(job.call.task, port, values[port])
        values = {p: presented(v, clocks.relabel.get(p, {})) for p, v in values.items()}
        job.call.task.check_inputs(values)
        entry = packaged().catalogue.entry_of(job.call.model)
        language = known_language(job.call.params, values.values(), entry)
    except (ContentFault, OutputTypeMismatch, InconsistentInputs, AmbiguousClock, AbsentNotAccepted) as exc:
        return FaultRecord.from_exception(exc)
    return replace(job, values=as_declared(job.call.task, values), language=language)


def _read_upstream(
    port: str, up: Upstream, ref: UpstreamRef | AbsentRead, read: PortReader, policy: IdentityPolicy
) -> object:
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
    task, declared = up.outside.get(ref, (up.task, up.declared))
    try:
        value = (
            read_port(task, ref.port, declared, form)
            if ref.item is None
            else read_element(task, ref.port, declared, form, ref.item)
        )
    except WireFormatRetired as exc:
        return FaultRecord.gap_of("WireFormatRetired", f"input {port!r} reads {ref.outputs}: {exc}")
    carried = ref.clocks.model_copy(update={"origin": None, "step_ns": None})
    found = value_clocks(value).model_copy(update={"step_ns": None})
    if (content_identity(value, policy), found) != ((ref.port_identity, ref.port_hasher), carried):
        return FaultRecord.gap_of(
            IdentitiesMismatch.__name__,
            f"input {port!r} reads {ref.outputs} port {ref.port!r}, which is no longer {ref.port_identity}",
        )
    return value


def job_decoder(job: Job) -> str | None:
    """Return the decoder a job's file-backed inputs are read by, or None when none is file-backed."""
    return held_decoder((*job.values.values(), *job.members.values()))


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
    call: Call,
    decoder: str | None,
    code_license: License | None,
    accepted: Mapping[str, str] | None = None,
    *,
    declared: bool = False,
) -> ExecutionContext:
    """Return the context a job runs in: its env, attestation, network, host token, decoder, models, license.

    `decoder` reads the job's file-backed inputs (`job_decoder`). The numerics are this host's for the placement's
    device; `accepted` is what the run accepted (`licenses_of`); `declared` gives the device kind and precision
    alone and no processor, for a context built where the job is submitted rather than run.

    Raises:
        PrecisionUnknown: as `precision_of`.
    """
    precision = precision_of(placement.backend, call.model, placement.device, packaged().catalogue)
    device_kind = placement.device.partition(":")[0]
    here = None if declared else host_hardware(profile.sizing.device_query_s)
    numerics = (
        {"device_kind": device_kind, "precision": precision}
        if here is None
        else numerics_class(here, placement.device, precision)
    )
    return ExecutionContext(
        **env_fields(placement, env, expected, network_variables(profile.network)),
        platform=sysconfig.get_platform(),
        numerics=numerics,
        decoder=decoder,
        host=host_token(),
        protocol=f"wire@{WIRE_VERSION}",
        model_source=None if call.model is None else call.model.ref.source,
        env_license=code_license,
        companions={c.role: str(c.model) for c in placement.backend.companions_for(call.params)},
        accepted_licenses=accepted,
        model_terms=model_terms(placement.backend, call),
        cpu=None if here is None else cpu_record(here.cpu),
        reproducibility=placement.backend.reproducibility(device_kind, placement.backend_params),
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
