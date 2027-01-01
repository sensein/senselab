"""A task call, a run's settings and a call's result, and what a declaring package hands the runtime.

A declaring package hands the runtime its catalogue, how its backends' envs open and its tasks and backends through
the `register` function its `PACKAGES_GROUP` entry point names (`packaged`). Until one does, the catalogue is empty
and no env opens.
"""

import contextlib
import functools
import json
import os
import threading
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field, replace
from importlib.metadata import entry_points
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple, cast, get_type_hints

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    PlainSerializer,
    ValidationError,
    ValidationInfo,
    model_validator,
)

from senselab_core.kernel._base import FrozenMapping, NonEmptyStr
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.declare import (
    REGISTRY,
    BackendSpec,
    DuplicateDeclaration,
    Registry,
    TaskParams,
    TaskSpec,
    kernel_types,
    list_item,
)
from senselab_core.kernel.formats import readable
from senselab_core.kernel.graph import BackendEntries, _accepts
from senselab_core.kernel.identity import (
    DEFAULT_REUSE_POLICY,
    ExecutionContext,
    IdentityPolicy,
    InputIdentity,
    ModelRef,
    OutputIdentity,
    ResolvedModel,
    ReusePolicy,
    gather_identity,
    text_identity_fields,
)
from senselab_core.kernel.license import License
from senselab_core.kernel.media import Video, clip_span
from senselab_core.kernel.port_types import PORT_PROTOCOLS
from senselab_core.kernel.signals import Audio, PlainText, Recording, StaleSource, UndecodableSource, text_identity
from senselab_core.kernel.time import TimeAnchor
from senselab_core.kernel.wire import from_wire_form, holds_array_form
from senselab_core.runtime import clips, series_io, video_io
from senselab_core.runtime.audio_io import DECODER, open_audio
from senselab_core.runtime.calibration import RunCalibration
from senselab_core.runtime.catalogue import Catalogue, CatalogueEntry, UnknownModel
from senselab_core.runtime.compare import RunConfigFile, Thresholds
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.absence import ABSENT_FORMAT, UnknownCause, check_rows
from senselab_core.runtime.execution.executor import EntryAddress
from senselab_core.runtime.hardware import HardwareInfo, probe_hardware, with_visible
from senselab_core.runtime.identity_policies import config_policy
from senselab_core.runtime.keys import Placement, request_components
from senselab_core.runtime.licenses import LicensePolicy, LockRecords, backend_license
from senselab_core.runtime.models import resolve
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.runtime.revision import PROCESS_RESOLVER, Resolver

if TYPE_CHECKING:
    from senselab_core.runtime.execution.ancestry import GivenToCall, Lineage
    from senselab_core.runtime.execution.executor import LanguageNote
    from senselab_core.runtime.execution.step_notes import ReplyNote, StepLanguageNote

ITEM_ID = "call"


def open_sequence(path: str | PathLike[str]) -> Recording | Video:
    """Open the file at `path` as what it is: a sound file is an audio, any other file a video (read by its task).

    Raises:
        OSError: if it cannot be read.
        StaleSource: if it changed while it was read.
    """
    try:
        return open_audio(path)
    except UndecodableSource:
        return video_io.open_video(path)


_READERS: Mapping[str, tuple[Callable[[str | PathLike[str]], Recording | Video], Callable[[], str | None]]] = {
    "Audio": (open_audio, lambda: DECODER),
    "RegularSeries": (open_audio, lambda: DECODER),
    "Sequenced": (open_sequence, lambda: DECODER),
    "Video": (video_io.open_video, lambda: None),
}


Inputs = Annotated[Mapping[str, Any], AfterValidator(FrozenMapping), PlainSerializer(dict)]


class TaskCall(BaseModel):
    """A validated call: the task and its version, one input per declared port, validated params, the model.

    Built from a mapping (`{task, inputs, params, model, backend_params}`, the one call shape), `params` is
    validated against the declared task's params, `model` is parsed from its reference string and an absent
    `task_version` is the declared one; tasks are looked up in the validation context's `registry`, else the
    packaged one. `backend_params` maps a backend name to that backend's params, held as given: only the values
    that change. A plan validates every entry against its own backend and reads that of the backend it places.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    task: NonEmptyStr
    task_version: NonEmptyStr
    inputs: Inputs
    params: TaskParams
    model: ModelRef | None = None
    backend_params: BackendEntries = FrozenMapping({})

    @model_validator(mode="before")
    @classmethod
    def _from_call_shape(cls, data: Any, info: ValidationInfo) -> Any:  # noqa: ANN401 - pydantic's hook signature
        if not isinstance(data, Mapping) or not isinstance(data.get("task"), str):
            return data
        out = dict(data)
        if "task_version" not in out or not isinstance(out.get("params"), TaskParams):
            registry = (info.context or {}).get("registry")
            out.setdefault("task_version", (registry or packaged().registry).spec(out["task"]).version)
            if not isinstance(out.get("params"), TaskParams):
                out["params"] = cls.parse_params(out["task"], out.get("params") or {}, registry)
        out["model"] = cls.parse_model(out.get("model"))
        return out

    @staticmethod
    def parse_params(task: str, params: Mapping[str, Any], registry: Registry | None = None) -> TaskParams:
        """Return `params` validated against the params of `task` in `registry` (the packaged one when None).

        Raises:
            UnknownTask: `task` is not declared.
            pydantic.ValidationError: the params do not validate.
            InconsistentInputs: the params contradict a constraint the task declares.
        """
        spec = (registry or packaged().registry).spec(task)
        validated = spec.params.model_validate(dict(params))
        spec.check_params(validated)
        return validated

    @staticmethod
    def parse_model(model: ModelRef | str | None) -> ModelRef | None:
        """Return `model` as a reference: a string is parsed with `ModelRef.parse`.

        Raises:
            ValueError: the string is not a model reference.
        """
        return ModelRef.parse(model) if isinstance(model, str) else model


@dataclass(frozen=True)
class RunConfig:
    """A run's settings: `reuse`, the widest policy under which a stored result serves a call, `verify`, `licenses`.

    `config` is the run config file (`RunConfigFile.load`, the packaged one unless a user's is merged over it), whose
    sections are `thresholds`, `calibration` and `identity`. `verify` is the fraction of cross-context hits recomputed
    and compared under `thresholds`. `licenses` is the user's license policy; None is `LicensePolicy()`, under which a
    model or tool that is non-commercial or whose terms are unknown is refused (`license_policy`). `settings` holds the
    values tasks read, from which a task's `run.<path>` profile slices are cut (`keys.profile_slices`).
    """

    reuse: ReusePolicy = DEFAULT_REUSE_POLICY
    verify: float = 0.0
    licenses: LicensePolicy | None = None
    config: RunConfigFile = field(default_factory=RunConfigFile.load)
    settings: Mapping[str, Any] = field(default_factory=lambda: FrozenMapping({}))

    def __post_init__(self) -> None:
        """Refuse a `verify` outside [0, 1] and an identity policy that cannot be built; hold `settings` read-only."""
        if not 0.0 <= self.verify <= 1.0:
            raise ValueError(f"verify is a fraction in [0, 1], got {self.verify}")
        object.__setattr__(self, "settings", FrozenMapping(dict(self.settings)))
        self.identity_policy  # noqa: B018 - built here so a bad `identity` section fails with the config

    @property
    def license_policy(self) -> LicensePolicy:
        """The license policy the run is under: `licenses`, or the default one."""
        return self.licenses if self.licenses is not None else LicensePolicy()

    @property
    def thresholds(self) -> Thresholds:
        """The run config's comparison thresholds."""
        return self.config.thresholds

    @property
    def config_hash(self) -> str:
        """The run config's hash, `RunConfigFile.config_hash`."""
        return self.config.config_hash

    @property
    def identity_policy(self) -> IdentityPolicy:
        """The identity policy the run config's `identity` section chooses (`identity_policies.config_policy`)."""
        return config_policy(self.config)

    @property
    def calibration(self) -> RunCalibration:
        """What the run overrides of its profile's `calibration` section (`RunCalibration.apply`)."""
        return self.config.calibration


@dataclass(frozen=True)
class Origin:
    """Where an output of a call is from: the step that made it, and that step's entry, context and placement.

    `step` is the step's name in a pipeline, and of a tool's own call the last part of the tool's name. `reused` is the
    policy that admitted a stored result, or None when the step executed. `lineage_digest` is its entry's lineage
    digest. `language` is what is known of how the language of its item came about, empty when the call named it or none
    matters. `reply_notes` is what was left out of a model's reply or changed in it (`ReplyNote`) in the step.
    """

    step: str
    output_identity: OutputIdentity
    entry: EntryAddress
    context: ExecutionContext
    placement: Placement
    reused: ReusePolicy | None
    lineage_digest: str = field(repr=False, compare=False)
    language: "tuple[LanguageNote, ...]" = field(default=(), compare=False)
    reply_notes: "tuple[ReplyNote, ...]" = field(default=(), compare=False)


@dataclass(frozen=True)
class Result:
    """What a call of a tool or a pipeline gave: its `outputs`, each with where it is from in `origins`.

    `entry`, `context`, `placement`, and the others that an `Origin` has are those of the one step that gave the
    outputs. When several steps did, reading them raises a `LookupError`, and `origins[<output>]` has them. An output
    of a pipeline that is absent has no origin; `lineage` says what made it absent. `store` is the root of the result
    store that holds the outputs, and `given` what the call read of the values it was given, with the calls that gave
    them. `reply_notes` is that of every step, one whose output is not the call's too. `language_notes` is the
    language note of every step that has one, named by its step. `not_given` names the optional inputs the call
    left out.
    """

    outputs: dict[str, object]
    origins: dict[str, Origin]
    store: Path = field(repr=False, compare=False)
    given: "GivenToCall" = field(repr=False, compare=False)
    _lineage: "Callable[[Result, str], Lineage]" = field(repr=False, compare=False)
    reply_notes: "tuple[ReplyNote, ...]" = field(default=(), compare=False)
    language_notes: "tuple[StepLanguageNote, ...]" = field(default=(), compare=False)
    not_given: tuple[str, ...] = ()

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - an output has the type of its port
        """Return output `name` by its name, as `outputs[name]`; an unknown name raises `AttributeError`."""
        outputs = self.__dict__.get("outputs", {})
        if name in outputs:
            return outputs[name]
        raise AttributeError(f"{type(self).__name__} has no output {name!r}; it has {sorted(outputs)}")

    def _of_one_step(self, name: str) -> Any:  # noqa: ANN401 - the type of the field of `Origin`
        found = {o.step: getattr(o, name) for o in self.origins.values()}
        if len(found) == 1:
            return next(iter(found.values()))
        said = f"from the steps {sorted(found)}" if found else "all absent"
        raise LookupError(f"the outputs are {said}; read origins[<output>].{name}")

    @property
    def output_identity(self) -> OutputIdentity:
        """The identity of the outputs."""
        return cast("OutputIdentity", self._of_one_step("output_identity"))

    @property
    def entry(self) -> EntryAddress:
        """The entry of the store that holds the outputs."""
        return cast("EntryAddress", self._of_one_step("entry"))

    @property
    def context(self) -> ExecutionContext:
        """Where and with what the outputs were made."""
        return cast("ExecutionContext", self._of_one_step("context"))

    @property
    def placement(self) -> Placement:
        """The backend, the model, and the device that the call was given."""
        return cast("Placement", self._of_one_step("placement"))

    @property
    def reused(self) -> ReusePolicy | None:
        """The policy that admitted a stored result, or None when the call executed."""
        return cast("ReusePolicy | None", self._of_one_step("reused"))

    @property
    def lineage_digest(self) -> str:
        """The lineage digest of the entry."""
        return cast("str", self._of_one_step("lineage_digest"))

    @property
    def language(self) -> "tuple[LanguageNote, ...]":
        """What is known of how the language of the item came about, empty when the call named it or none matters."""
        return cast("tuple[LanguageNote, ...]", self._of_one_step("language"))

    @property
    def checksum(self) -> str:
        """The checksum of the job that made the result, which its entry is stored under."""
        return self.entry.checksum

    def lineage(self, output: str | None = None) -> "Lineage":
        """Return what made `output`, back to its sources: each entry's call, context, times and run.

        `print` it to read it. `output` can be left out when one step gave every output. A value an earlier call of a
        tool gave leads on to that call, when a tool is given it as it is and its result is in this call's store. Any
        other value is a source: a copy, a part, a changed value, plain text or a number, one loaded from a file, and
        every value given to a pipeline or by one, has no earlier result that is known. When the result was served from
        an earlier run that made it from something else of equal content, that history is given beside the call's own
        values (`EntryNode.first_inputs`). It is read from the recorded contexts of the store that holds the result,
        with no output opened.

        Raises:
            LookupError: several steps gave the outputs and none is named, or none has the name.
            FileNotFoundError: the store, or the run of a pipeline, is gone.
            OSError, ValueError, LookupError: an entry exists and its context cannot be read.
        """
        names = sorted(self.outputs)
        if output is None:
            steps = {self.origins[n].step if n in self.origins else n for n in names}
            if len(steps) > 1:
                raise LookupError(f"name the output: lineage({names[0]!r}); there are {names}")
            output = names[0]
        if output not in self.outputs:
            raise LookupError(f"there is no output {output!r}; there are {names}")
        return self._lineage(self, output)


EnvOpener = Callable[[BackendSpec, ExecutionProfile, str], EnvHandle]
"""Open the env a backend declares under a profile for workers on a device, building it if needed."""
EnvProbe = Callable[[BackendSpec, ExecutionProfile, str], bool]
"""Whether the env a backend declares is built under a profile for a device, building nothing."""


class EnvUnreadable(Exception):  # noqa: N818 - a state, not an error of the caller
    """The env a backend declares cannot be read without building it; the message says why."""


EnvRead = Callable[[BackendSpec, ExecutionProfile, str], EnvHandle | None]
"""The handle of the env a backend declares if it is built under a profile for a device, else None; builds nothing.

Raises `EnvUnreadable` for any cause it cannot read it.
"""
EnvLock = Callable[[BackendSpec], Path]
"""The lock file the isolated or server env a backend declares is built from, reading nothing."""


def _unbuilt(backend: BackendSpec, profile: ExecutionProfile, device: str) -> bool:  # noqa: ARG001 - an EnvProbe
    return False


def _unread(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle | None:  # noqa: ARG001 - an EnvRead
    return None


def _no_lock(backend: BackendSpec) -> Path:
    raise LookupError(f"no package has said which lock the env of backend {backend.name!r} is built from")


class InputUnreadable(ValueError):
    """An input given as a path whose file its port type's reader cannot read or decode."""


@dataclass(frozen=True)
class Packaged:
    """What a declaring package hands the runtime: catalogue, env opener, registry, lock records, env probe and locks.

    `lock_records` gives each backend's env-lock package license records, from which `env_license` derives; without
    them no stored result is served unless the run's license policy allows unlicensed hits. `env_built` says whether
    a backend's env is built (by default none is), and `env_read` gives the built env's handle (by default none).
    `env_lock` names the lock a backend's env is built or checked from (by default none is known).
    """

    catalogue: Catalogue
    open_env: EnvOpener
    registry: Registry = REGISTRY
    lock_records: LockRecords | None = None
    env_built: EnvProbe = _unbuilt
    env_read: EnvRead = _unread
    env_lock: EnvLock = _no_lock


def env_license(backend: BackendSpec) -> License | None:
    """Return the code license of `backend`'s env, `backend_license` over the packaged lock records.

    None when the declaring package hands no lock records.

    Raises:
        ValueError, MissingLicense: as the lock records provider and `backend_license`.
    """
    records = packaged().lock_records
    return None if records is None else _derived_license(records, backend)


@functools.cache
def _derived_license(records: LockRecords, backend: BackendSpec) -> License:
    return backend_license(backend, records(backend))


def _no_env(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    raise LookupError(f"no package has said how to open env {backend.env.kind!r} of backend {backend.name!r}")


_PACKAGED = Packaged(Catalogue(entries=()), _no_env)


PACKAGES_GROUP = "senselab.packages"
"""The entry-point group of declaring packages; each entry names a `register(registry) -> Packaged | None` function.

`register` declares the package's tasks and backends in `registry` and returns its `Packaged`, or None when it
declares only. Importing the package declares nothing.
"""

_STATE = {"registered": False, "discovered": False, "loading": False, "attempted": False}
_DISCOVERY = threading.RLock()


def use_packaged(packaged: Packaged) -> Packaged:
    """Make `packaged` what the runtime reads, and return what it read before."""
    global _PACKAGED  # noqa: PLW0603 - the process-wide counterpart of REGISTRY
    previous, _PACKAGED = _PACKAGED, packaged
    _STATE["registered"] = True
    return previous


def packaged() -> Packaged:
    """Return what the runtime reads: the catalogue and env opener last given to `use_packaged`.

    When no package has been registered, the first call calls every entry point's `register` under a lock, each
    over a staging copy of `REGISTRY`, and every concurrent first call waits for it. The declarations and the
    `Packaged` are merged only when every entry point succeeds; a failure raises `PackageLoadError` naming the
    entry point, changes nothing and is retried by the next call.

    Raises:
        PackageLoadError: an entry point fails to load or register, or two of them declare the same task or backend
            or both return a `Packaged`.
    """
    if _STATE["discovered"]:
        return _PACKAGED
    with _DISCOVERY:
        if _STATE["discovered"] or _STATE["loading"]:
            return _PACKAGED
        if not _STATE["registered"] or _STATE["attempted"]:
            _STATE["attempted"] = True
            _STATE["loading"] = True
            try:
                _load_entry_points()
            finally:
                _STATE["loading"] = False
        _STATE["discovered"] = True
    return _PACKAGED


class PackageLoadError(RuntimeError):
    """An entry point of `PACKAGES_GROUP` failed to load, or collides with another."""


def _declared(registry: Registry) -> dict[tuple[str, ...], None]:
    keys: dict[tuple[str, ...], None] = {(t.name,): None for t in registry.tasks()}
    keys.update({(t.name, b.name): None for t in registry.tasks() for b in registry.backends(t.name)})
    return keys


def _load_entry_points() -> None:
    staging = Registry()
    staging.restore(REGISTRY.snapshot())
    owners: dict[tuple[str, ...], str] = {k: "a declaration made before discovery" for k in _declared(staging)}
    found: tuple[str, Packaged] | None = None
    for entry in entry_points(group=PACKAGES_GROUP):
        name = f"{entry.name} = {entry.value}"
        try:
            result = entry.load()(staging)
        except Exception as error:
            raise _load_error(name, error, owners) from error
        owners.update({k: name for k in _declared(staging) if k not in owners})
        if result is not None:
            if found is not None:
                raise PackageLoadError(f"entry points {found[0]!r} and {name!r} both return a Packaged")
            found = (name, result)
    REGISTRY.restore(staging.snapshot())
    if found is not None:
        use_packaged(found[1])


def _load_error(name: str, error: Exception, owners: dict[tuple[str, ...], str]) -> PackageLoadError:
    if isinstance(error, DuplicateDeclaration):
        existing = error.existing
        key = (existing.name,) if isinstance(existing, TaskSpec) else (existing.task, existing.name)
        return PackageLoadError(
            f"entry point {name!r} redeclares {'/'.join(key)!r}, declared by {owners.get(key, 'another package')}"
        )
    return PackageLoadError(f"entry point {name!r} failed to load: {type(error).__name__}: {error}")


def placement_of(task: str, model: ModelRef | None, execution: ExecutionProfile) -> Placement:
    """Return where `task` on `model` would run under `execution` on this host, starting nothing.

    Raises:
        UnknownTask: the task is not declared.
        UnlistedSource, NoBackend, NoDevice: as `resolve_execution`.
    """
    spec = packaged().registry.spec(task)
    _, entry = _resolve_model(spec, model, execution, packaged().catalogue)
    placement = resolve_execution(
        spec,
        entry,
        execution,
        host_hardware(execution.sizing.device_query_s),
        packaged().registry,
        packaged().catalogue,
    )
    return replace(placement, **request_components(placement.backend))


def _resolve_model(
    spec: TaskSpec, ref: ModelRef | None, profile: ExecutionProfile, catalogue: Catalogue
) -> tuple[ResolvedModel | None, CatalogueEntry | None]:
    """Return `pin_model` under the profile's network policy, its source allowlist checked before resolving."""
    return pin_model(
        spec.name,
        ref,
        catalogue,
        resolver=replace(PROCESS_RESOLVER, network=profile.network),
        admit=lambda ref: profile.check_source(ref, catalogue),
    )


def pin_model(
    task: str,
    ref: ModelRef | None,
    catalogue: Catalogue,
    *,
    resolver: Resolver = PROCESS_RESOLVER,
    admit: Callable[[ModelRef], None] | None = None,
) -> tuple[ResolvedModel | None, CatalogueEntry | None]:
    """Return the model `ref` resolves to and the catalogue entry of that `(id, revision)`, None off every pin.

    A catalogue model at its catalogue revision is the catalogue's pin, with no lookup; any other is `resolve()`d
    through `resolver`, and a hub model's reference is first given to `admit`, which raises to refuse it. With `ref`
    None the task's catalogue default is used, and a task without one has no model.
    """
    if ref is None:
        try:
            default = catalogue.default(task)
        except UnknownModel:
            return None, None
        ref = default.ref
    entry = next((e for e in catalogue.entries if (e.ref.source, e.id) == (ref.source, ref.id)), None)
    if entry is not None and ref.ref == entry.revision:
        return ResolvedModel(ref=ref, identity=entry.revision, license=entry.license), entry
    if ref.source == "hf" and admit is not None:
        admit(ref)
    resolved = resolve(ref, resolver=resolver)
    if entry is None or resolved.identity != entry.revision:
        return resolved, None
    return resolved.model_copy(update={"license": entry.license}), entry


def input_binding(port_type: str) -> Literal["path", "text", "value"]:
    """Return how `bind_input` takes a `str` for `port_type`: a `path` it reads, the `text` itself or a `value`.

    A `value` port takes the object, or for a type that is not a kernel type its JSON value; a path is refused.
    """
    if port_type == "Text":
        return "text"
    return "path" if port_type in _READERS else "value"


def input_decoder(port_type: str) -> str | None:
    """Return the decoder a path given for `port_type` is read by: its reader's, None for a type without one."""
    return _READERS[port_type][1]() if port_type in _READERS else None


def _with_identities(model: type[BaseModel], value: Mapping[str, Any]) -> dict[str, Any]:
    """Return `value` with each `TextIdentity` field of `model` it gives replaced by the identity (`text_identity`)."""
    return {k: text_identity(k, v) if k in text_identity_fields(model) else v for k, v in value.items()}


def input_model(port_type: str) -> type[BaseModel] | None:
    """Return the model `bind_input` holds a value of `port_type` as: the type itself, or what a protocol port binds to.

    `Text` binds to `PlainText`, `Sequenced` is described by `Audio` (a video is bound by its format tag) and a type
    with a reader to what the reader returns; None for a type that is not a kernel type, and for a protocol no one
    model holds (`Timed`).
    """
    kernel_type = kernel_types().get(port_type)
    if kernel_type is None:
        return None
    if issubclass(kernel_type, BaseModel):
        return kernel_type
    if port_type == "Text":
        return PlainText
    if port_type == "Sequenced":
        return Audio
    if port_type not in _READERS:
        return None
    returned: type[BaseModel] = get_type_hints(_READERS[port_type][0])["return"]
    return returned


def _checked_mapping(port: str, port_type: str, value: Mapping[str, Any]) -> object:
    """Return the value a wire mapping holds for a port, bound by its format tag for a `Sequenced` port.

    A mapping with a format tag for a port of a type without a format field, a signal, is bound by its tag too.

    Raises:
        InputMismatch: the mapping does not hold the fields of the port's type.
        InputUnreadable: the mapping is no value of a protocol port's type.
    """
    model = input_model(port_type)
    tagged = "format" in value and model is not None and "format" not in model.model_fields
    if model is not None and port_type != "Sequenced" and not tagged:
        try:
            return model.model_validate(_with_identities(model, value))
        except ValidationError as err:
            faults = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in err.errors())
            raise InputMismatch(f"input {port!r} is not a wire form of type {port_type}: {faults}") from err
    wanted = "a series or a video" if port_type == "Sequenced" else f"a {port_type}"
    try:
        found = from_wire_form(value)
    except ValueError as err:
        raise InputUnreadable(f"input {port!r} is not {wanted}: {err}") from err
    if not isinstance(found, kernel_types()[port_type]):
        raise InputUnreadable(f"input {port!r} is a {type(found).__name__}, not {wanted}")
    return found


class InputMismatch(ValueError):
    """An input that is not what its port takes: another type, no list or an empty one, or an absent value."""

    @classmethod
    def of_list(cls, port: str, item: str, found: str) -> "InputMismatch":
        """Return the error of a `list[item]` port, naming what it takes and what it was given."""
        item = takes(item)
        return cls(f"input {port!r} takes a list of {item}, got {found}; give a list of at least one {item}")


@contextlib.contextmanager
def naming(where: str) -> Iterator[None]:
    """Begin the message of an input refused within with `where`, the task or record the input is of."""
    try:
        yield
    except (InputMismatch, InputUnreadable) as err:
        raise type(err)(f"{where}: {err}") from err


class GivenInput(NamedTuple):
    """The first input of a content in a run (`refuse_two_clocks`).

    `where` is its name in a message, `anchors` and `places` the anchor and `clip_span` of each recording it is, and
    `placed` whether a task it is given to keys the latter. `anchors` is None for a stored output, which each record
    reads by itself.
    """

    where: str
    anchors: list[TimeAnchor | None] | None
    places: list[tuple[int, int, str] | None]
    placed: bool


ClocksGiven = dict[InputIdentity, GivenInput]
"""The inputs of a run, by their content."""


def refuse_two_clocks(
    given: ClocksGiven, where: str, identity: InputIdentity, value: object, *, placed: bool = False
) -> None:
    """Add the input `where`, of content `identity`, to `given`, the inputs of one run.

    A run holds one value per content, so inputs of equal content would all get one start and clock. `placed` is whether
    a task that keys a clip's place (`TaskSpec.span_keyed`, `source_keyed`) reads it: clips of equal frames would all
    get one file and span. To any other task they are the same.

    Raises:
        InputMismatch: an input of the same content is on another start or clock, or, where one is `placed`, is a clip
            of another file or span.
    """
    held = value if isinstance(value, list) else [value]
    anchors = [v.anchor if isinstance(v, Recording | Video) else None for v in held]
    places = [clip_span(v) for v in held]
    own = GivenInput(where, anchors, places, placed)
    first = given.get(identity, own)
    first = own if first.anchors is None else first
    if first.anchors != anchors:
        raise InputMismatch(
            f"{first.where} and {where} hold the same content with different start times or clock names, which one run"
            " cannot keep apart; run them separately, or leave the starts and clock names out"
        )
    if first.places != places and (placed or first.placed):
        raise InputMismatch(
            f"{first.where} and {where} are clips of equal frames from two files or two spans, which one run cannot"
            " keep apart as its inputs for a task that reads their place; cut them in the run itself, with"
            " signal.windows, signal.crop and the task in one graph over the whole videos"
        )
    given[identity] = first._replace(placed=placed or first.placed)


def refuse_absent(values: Mapping[str, object], accepting: Collection[str]) -> None:
    """Return when no value bound for a port outside `accepting` is an `Absent` or a list holding one.

    Raises:
        InputMismatch: naming the port, the cause and what to leave out.
    """
    for port, value in sorted(values.items()):
        listed = isinstance(value, list)
        members = [] if port in accepting else value if isinstance(value, list) else [value]
        for i, member in enumerate(members):
            if isinstance(member, Absent):
                where, leave = (f" at position {i}", "it out of the list") if listed else ("", "its record out")
                raise InputMismatch(
                    f"input {port!r} got an absent value{where} ({member.cause_class}: {member.cause}), which it does "
                    f"not take; leave {leave}"
                )


def _absent_or(value: object) -> object:
    """Return an `Absent` or its wire form as the `Absent` without its source, any other value as it is."""
    if isinstance(value, Mapping) and readable(ABSENT_FORMAT, value.get("format")):
        value = from_wire_form(value)
    return value.model_copy(update={"source": None}) if isinstance(value, Absent) else value


def _from_form(port: str, port_type: str, value: object) -> object:
    """Return an `Absent` without its source and the value a wire form for a kernel type holds, else `value`."""
    if port_type not in kernel_types():
        return _absent_or(value) if isinstance(value, Absent) else value
    value = _absent_or(value)
    return _checked_mapping(port, port_type, value) if isinstance(value, Mapping) else value


def _bind_list(port: str, item: str, value: object) -> tuple[InputIdentity, list[object], str | None]:
    """Return a list input bound member by member: its identity is the gather of its members' (`gather_identity`).

    A member may be an `Absent` (`refuse_absent`).

    Raises:
        InputMismatch: `value` is not a list of at least one `item`.
        InputUnreadable: as `bind_input`, for a member.
    """
    if not isinstance(value, list | tuple):
        raise InputMismatch.of_list(port, item, f"one {type(value).__name__}")
    if not value:
        raise InputMismatch.of_list(port, item, "an empty list")
    bound = []
    for i, member in enumerate(value):
        if item in kernel_types() and isinstance(member, list | tuple):
            raise InputMismatch.of_list(port, item, f"a list at position {i}, and takes one level of list")
        given = _absent_or(member)
        absent = isinstance(given, Absent)
        bound.append((input_identity(given), given, None) if absent else bind_input(f"{port}[{i}]", item, given))
    decoders = {decoder for _, _, decoder in bound if decoder is not None}
    return gather_identity([identity for identity, _, _ in bound]), [v for _, v, _ in bound], next(iter(decoders), None)


def bind_shared(port: str, port_type: str, value: object) -> tuple[InputIdentity, object, str | None]:
    """Return `bind_input` of a value given once for every record; a list given as JSON is one value, held as given.

    A list of values `json_form` wrote arrays into is bound as those values.

    Raises:
        InputMismatch, InputUnreadable: as `bind_input`.
    """
    if list_item(port_type) is not None and is_json(value) and not holds_array_form(value):
        return input_identity(value), value, None
    return bind_input(port, port_type, value)


def is_json(value: object) -> bool:
    """Whether `value` is a JSON value as it is."""
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def takes(port_type: str) -> str:
    """Return the names of the types a value for a port of `port_type` may have: of a protocol, those that meet it."""
    known = kernel_types()
    if known.get(port_type) not in PORT_PROTOCOLS:
        return port_type
    *most, last = sorted(n for n, t in known.items() if t not in PORT_PROTOCOLS and _accepts(n, port_type))
    return f"{', '.join(most)} or {last}"


def bind_input(port: str, port_type: str, value: object) -> tuple[InputIdentity, object, str | None]:
    """Return an input's identity, the value its item carries and the decoder that read it from a path, if one did.

    A `str` for a `Text` port is held as `PlainText`; a path or a wire mapping for a `Sequenced` port is the audio or
    the video it is. A `list[T]` port takes a list of at least one `T`, each bound so, and its identity is that of the
    gather of its members.

    Raises:
        InputMismatch: a value is not of the port's type or has a row with an unknown cause, or a `list[T]` port is
            given no list or an empty one.
        InputUnreadable: a path's file cannot be read or decoded by its port type's reader, for any cause, a wire
            mapping is not what its port takes, or a clip's root is not the one recorded for its span (`clips`).
    """
    if (item := list_item(port_type)) is not None:
        return _bind_list(port, item, value)
    decoder = None
    value = _from_form(port, port_type, value)
    if port_type == "Text" and isinstance(value, str):
        value = PlainText(content=value)
    if isinstance(value, str | PathLike) and port_type in kernel_types():
        if port_type not in _READERS:
            raise InputMismatch(f"input {port!r} is a {port_type}, which is not read from a path; pass the value")
        reader, named = _READERS[port_type]
        try:
            value = reader(value)
        except (OSError, StaleSource, UndecodableSource) as err:
            raise InputUnreadable(f"input {port!r} cannot be read: {err}") from err
        decoder = None if isinstance(value, Video) else named()
    wanted = kernel_types().get(port_type)
    if wanted is not None and not isinstance(value, wanted | Absent):
        raise InputMismatch(f"input {port!r} takes a value of type {takes(port_type)}, got {type(value).__name__}")
    try:
        check_rows(value)
    except UnknownCause as err:
        raise InputMismatch(f"input {port!r}: {err}") from err
    if isinstance(value, Video) and value.span is not None:
        span = (value.span.start_ns, value.span.end_ns)
        if value.frames_root is None or not clips.recorded(value.stamp.content, span, value.frames_root):
            raise InputUnreadable(
                f"input {port!r} is a clip whose frames root is not recorded for its source's bytes and span; crop the "
                "source again"
            )
    series_io.refuse_table_backed(port, value)
    return input_identity(value), value, decoder


@functools.cache
def _probed(timeout_s: float | None, path: str | None, visible: str | None) -> HardwareInfo:
    return with_visible(probe_hardware(timeout_s=timeout_s))


def host_hardware(timeout_s: float | None = None) -> HardwareInfo:
    """Return this host's hardware, probed within `timeout_s` (`sizing.device_query_s`) once per process and bound.

    The probe is kept per `PATH` and `CUDA_VISIBLE_DEVICES`, the variables that decide what it reads, so a probe made
    under another `nvidia-smi` or another set of visible cards is not this one. It lists the visible cards
    (`with_visible`), resolved here once.
    """
    return _probed(timeout_s, os.environ.get("PATH"), os.environ.get("CUDA_VISIBLE_DEVICES"))
