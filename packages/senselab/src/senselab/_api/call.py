"""The base of every generated task class and the error envelope; a configured task runs on a warm pool (`call`)."""

import functools
import inspect
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar, NoReturn, ParamSpec, Self, TypeVar, cast

from pydantic import BaseModel, ConfigDict, ValidationError
from senselab_core.kernel._base import FrozenMapping, NonEmptyStr, closest
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset
from senselab_core.kernel.declare import (
    PORT_NAME,
    REGISTRY,
    DeclaredParams,
    InconsistentInputs,
    Registry,
    RetiredTask,
    TaskParams,
    TaskSpec,
    UnknownTask,
    UnsupportedParams,
    WrongInputs,
    kernel_types,
)
from senselab_core.kernel.identity import ModelRef
from senselab_core.kernel.license import LicenseConflict
from senselab_core.kernel.signals import RegularSeries
from senselab_core.kernel.time import AmbiguousClock
from senselab_core.kernel.wire import WireFormatRetired
from senselab_core.runtime.call import InputUnreadable, Result, TaskCall
from senselab_core.runtime.downloads import NoAccess, NotOnThisComputer
from senselab_core.runtime.execution.calls import CallFailed
from senselab_core.runtime.execution.calls import call as run_call
from senselab_core.runtime.execution.outputs import OutputTypeMismatch
from senselab_core.runtime.execution.pipelines import BUILD, Unknown, add
from senselab_core.runtime.execution.results import ResultSet
from senselab_core.runtime.execution.workers import WorkerLoadFailed
from senselab_core.runtime.folder import holds_contained_sound
from senselab_core.runtime.keys import MissingProfileSlice
from senselab_core.runtime.licenses import LicenseRefused
from senselab_core.runtime.locks import LeaseLost, LeaseTimeout
from senselab_core.runtime.models import ModelResolutionError
from senselab_core.runtime.placement import BackendParamsMismatch
from senselab_core.runtime.profiles import NoBackend, NoDevice, UnlistedSource
from senselab_core.runtime.vllm_server import AttestationMismatch, VllmStartError
from senselab_core.runtime.worker_client import WorkerFatal, WorkerLost
from senselab_worker.faults import FaultClass, ProtocolError

from senselab._api import doubtful_times, slow_tiles, voices_in_silence
from senselab._api.languages import warn_of_call
from senselab._api.model_names import names_of


class _Unset:
    """The value of a parameter the caller did not give."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()
"""The default of a parameter whose declared default is not a literal: the declared default applies."""


class ErrorEnvelope(BaseModel):
    """The one error shape of every surface: `{code, message, fix, field, suggestions}`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: NonEmptyStr
    message: NonEmptyStr
    fix: NonEmptyStr
    field: str | None = None
    suggestions: tuple[str, ...] = ()


def _remade(kind: type["ApiError"], args: tuple[object, ...]) -> "ApiError":
    """Return a pickled error of class `kind` without its envelope, which its state holds."""
    return kind.__new__(kind, *args)


class ApiError(Exception):
    """An error of the task API, carrying its `ErrorEnvelope`."""

    def __init__(
        self, code: str, message: str, fix: str, field: str | None = None, suggestions: Iterable[str] = ()
    ) -> None:
        """Build the envelope; `str` of the error is its message."""
        super().__init__(message)
        self.envelope = ErrorEnvelope(code=code, message=message, fix=fix, field=field, suggestions=tuple(suggestions))

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle the message and the envelope: an error raised in another process is read whole."""
        return _remade, (type(self), self.args), self.__dict__

    def to_dict(self) -> dict[str, Any]:
        """Return the envelope as a JSON-ready mapping."""
        return self.envelope.model_dump(mode="json")


_RETIRED_FIX = "call the task the message names; a retired name keys nothing"
"""The fix of a `RetiredTask` envelope (`retired_task`)."""

_LOAD_FIX = "the backend's worker did not start or load; this is a fault of the host or its env, not of the input"
"""The fix of a `WorkerLoadFailed` envelope (`worker_load_failed`)."""

ERROR_CODES: tuple[tuple[type[Exception], str, str], ...] = (
    (InconsistentInputs, "inconsistent_inputs", "give inputs and params that agree; `describe` lists the constraints"),
    (RetiredTask, "retired_task", _RETIRED_FIX),
    (UnknownTask, "unknown_task", "name a declared task; `tasks()` lists them"),
    (AmbiguousClock, "ambiguous_clock", "see the message; recordings of one content need the same anchor"),
    (OutputTypeMismatch, "output_type_mismatch", "a backend returned a value of the wrong type; report the backend"),
    (WireFormatRetired, "wire_format_retired", "recompute the call; its stored output is in a retired format"),
    (UnlistedSource, "unlisted_source", "list the model source in the execution profile's allowlist"),
    (NoBackend, "no_backend", "choose a model with a backend, or one the execution profile allows"),
    (NoDevice, "no_device", "make a device the backend supports available, or change the execution profile"),
    (ModelResolutionError, "model_resolution_failed", "check the model reference and the network, then retry"),
    (BackendParamsMismatch, "invalid_backend_params", "give params only for a declared backend, as it declares them"),
    (
        UnsupportedParams,
        "unsupported_params",
        "give a value the placed backend supports, or prefer a backend that does",
    ),
    (LicenseConflict, "license_conflict", "one subject has two license records; report the catalogue"),
    (MissingProfileSlice, "missing_profile_slice", "set the run settings or dataset profile value the task reads"),
    (VllmStartError, "server_start_failed", "see the server log; retry once the host has the resources it needs"),
    (AttestationMismatch, "attestation_mismatch", "start the server as the backend declares it"),
    (LeaseTimeout, "resource_busy", "retry when the other holder of the resource has finished"),
    (LeaseLost, "resource_busy", "retry; another process took the resource over while this call held it"),
    (WorkerLoadFailed, "worker_load_failed", _LOAD_FIX),
    (WorkerFatal, "worker_failed", "the worker stopped; this is a fault of the host, not of the input"),
    (WorkerLost, "worker_failed", "the worker stopped; this is a fault of the host, not of the input"),
    (ProtocolError, "worker_failed", "the worker broke its protocol; report the backend"),
    (
        LicenseRefused,
        "license_refused",
        "see the message for the setting that allows it and for the other backends of the task",
    ),
    (NotOnThisComputer, "not_on_this_computer", "see the message for the command that fetches it"),
    (NoAccess, "no_access", "see the message for the page to sign up at and where to give your token"),
    (ValueError, "invalid_call", "see the message for the value to correct"),
)
"""Each error `calls.call` documents, with its envelope code and fix; the first row an instance matches wins."""

_OF_LINES = (LicenseRefused, NotOnThisComputer, NoAccess)
"""The errors of `ERROR_CODES` whose message is several lines."""

_FAULT_FIX = {
    FaultClass.CONTENT: "the backend rejected the input; correct or replace it",
    FaultClass.RESOURCE: "the call ran out of memory or time; give it a smaller input or more resources",
    FaultClass.INFRASTRUCTURE: "the backend failed for a reason of its own, not of the input; report it",
}


def api_error(error: Exception) -> ApiError | None:
    """Return the `ApiError` for an error `calls.call` documents, or None when it documents none such.

    A `WorkerLoadFailed` is `worker_load_failed` with its message, or the envelope of its cause
    when that is a server that did not start (`server_start_failed`) or attests another model (`attestation_mismatch`).
    The message is one line, but for those of `_OF_LINES`, which hold a line to copy.
    """
    if isinstance(error, WorkerLoadFailed):
        cause = error.__cause__
        if isinstance(cause, (VllmStartError, AttestationMismatch)):
            return api_error(cause)
        return ApiError("worker_load_failed", " ".join(str(error).split()), _LOAD_FIX)
    if isinstance(error, CallFailed):
        fault = error.failure.fault_class
        return ApiError(f"{fault.value}_fault", str(error), _FAULT_FIX[fault])
    for kind, code, fix in ERROR_CODES:
        if isinstance(error, kind):
            joined = str(error) if kind in _OF_LINES else " ".join(str(error).split())
            return ApiError(code, joined or type(error).__name__, fix)
    return None


def reraise(error: Exception) -> NoReturn:
    """Raise the `ApiError` envelope for `error` from it; an error with no envelope is raised as it is."""
    envelope = api_error(error)
    if envelope is None:
        raise error
    raise envelope from error


Given = ParamSpec("Given")
Returned = TypeVar("Returned")


def bound(
    name: str, signature: inspect.Signature, args: Sequence[Any], kwargs: Mapping[str, Any]
) -> inspect.BoundArguments:
    """Return the arguments of a call of `name` by parameter name.

    Raises:
        ApiError: `unknown_param` for a name `signature` does not have, `wrong_inputs` for any other misfit. It ends
            with the example of the `About` of task `name`, if it has one.
    """
    try:
        return signature.bind(*args, **kwargs)
    except TypeError as error:
        from senselab._api.information import ABOUT  # noqa: PLC0415 - only an error needs the texts

        example = ABOUT[name].example if name in ABOUT else ""
        known = [p for p in signature.parameters if p != "self"]
        unknown = next((k for k in kwargs if k not in known), None)
        named = next((p for p in known if str(error).endswith(repr(p))), None)
        near = () if unknown is None else closest(unknown, known)
        why = str(error) if unknown is None else f"got an unexpected keyword argument {unknown!r}"
        meant = f" Did you mean {near[0]!r}?" if near else ""
        shown = f" For example:\n\n{example}" if example else ""
        raise ApiError(
            "wrong_inputs" if unknown is None else "unknown_param",
            f"{name}(): {why}{'.' if meant or shown else ''}{meant}{shown}",
            f"it takes {known}",
            field=unknown or named,
            suggestions=near,
        ) from None


def checked(task: str | None = None) -> Callable[[Callable[Given, Returned]], Callable[Given, Returned]]:
    """Return a decorator of a callable of `task`: arguments that do not fit it are an `ApiError` (`bound`).

    With None it is a method of an object that has the `name`.
    """

    def decorate(function: Callable[Given, Returned]) -> Callable[Given, Returned]:
        signature = inspect.signature(function)

        @functools.wraps(function)
        def call(*args: Given.args, **kwargs: Given.kwargs) -> Returned:
            name = task if task is not None else cast("Any", args[0]).name
            bound(name, signature, args, kwargs)
            return function(*args, **kwargs)

        return call

    return decorate


def callable_names(spec: TaskSpec) -> tuple[str, str]:
    """Return `spec`'s generated class and function under `senselab`: `audio.Embeddings`, `audio.embeddings`."""
    *namespace, segment = spec.name.split(".")
    cls = "".join(w.capitalize() for w in segment.split("_"))
    return ".".join([*namespace, cls]), ".".join([*namespace, segment])


def task_spec(name: str, registry: Registry = REGISTRY) -> TaskSpec:
    """Return the declared task `name`.

    Raises:
        ApiError: `retired_task` naming the replacement, or `unknown_task` with the closest declared names.
    """
    for spec in registry.tasks():
        if spec.name == name:
            return spec
    replacement = registry.replacement(name)
    if replacement is not None:
        raise ApiError(
            "retired_task",
            f"task {name!r} is retired; call {replacement!r}",
            _RETIRED_FIX,
            field="task",
            suggestions=[replacement],
        )
    declared = [s.name for s in registry.tasks()]
    raise ApiError(
        "unknown_task",
        f"no task {name!r} is declared",
        "name a declared task; `tasks()` lists them",
        field="task",
        suggestions=closest(name, declared),
    )


def _of_steps(value: object) -> bool:
    """Whether `value` is, or lists, what the steps of a pipeline being written give."""
    return any(isinstance(v, Unknown) for v in (value if isinstance(value, list) else [value]))


def _is_data(value: object, declared: type | None) -> bool:
    return isinstance(value, str | PathLike) or declared is None or isinstance(value, declared)


def check_inputs(
    name: str, declared: Mapping[str, str], inputs: Mapping[str, Any], accepting: Collection[str] = ()
) -> None:
    """Refuse a value of `inputs` that its input of tool or pipeline `name` cannot take.

    `declared` is the type of each input and `accepting` those that take an absent value. In a pipeline being written,
    what a step gives has no value yet and is checked by its type.

    Raises:
        ApiError: `wrong_input_type`, naming the input.
    """
    types = kernel_types()
    for port, value in inputs.items():
        if (isinstance(value, Absent) and port in accepting) or (BUILD.get() is not None and _of_steps(value)):
            continue
        if not _is_data(value, types.get(declared[port])):
            raise ApiError(
                "wrong_input_type",
                f"input {port!r} of {name!r} is of type {declared[port]}, got {type(value).__name__}",
                f"pass {declared[port]}, a path or a URI"
                + ("; the `signal` tasks take any series" if isinstance(value, RegularSeries) else ""),
                field=port,
            )


class ConfiguredTask:
    """Base of the generated task classes: immutable, configured with a model and params.

    A subclass sets `name` to its declared task name and gives `__init__` and `call` real signatures.
    """

    name: ClassVar[str]
    registry: ClassVar[Registry] = REGISTRY
    __slots__ = ("_backend_params", "_given", "_model", "_params", "_step_name")
    _backend_params: Mapping[str, Any]
    _given: dict[str, Any]
    _model: ModelRef | None
    _params: TaskParams
    _step_name: str | None

    def __init_subclass__(cls, **kwargs: Any) -> None:  # noqa: ANN401 - passed on
        """Check the arguments of the class's own methods (`checked`)."""
        super().__init_subclass__(**kwargs)
        for method in {"__init__", "with_params", "call", "__call__", "map"} & set(vars(cls)):
            setattr(cls, method, checked(cls.name)(vars(cls)[method]))

    def __init__(
        self,
        model: ModelRef | str | None,
        params: Mapping[str, Any],
        backend_params: Mapping[str, Any] | None,
    ) -> None:
        """Validate the configuration; `UNSET` params take their declared default."""
        given = {k: v for k, v in params.items() if v is not UNSET}
        object.__setattr__(self, "_given", given)
        object.__setattr__(self, "_params", self._validate_params(given))
        object.__setattr__(self, "_model", _model_ref(model, self.name))
        object.__setattr__(self, "_backend_params", FrozenMapping(dict(backend_params or {})))
        object.__setattr__(self, "_step_name", None)

    @classmethod
    def from_mapping(
        cls,
        model: ModelRef | str | None = None,
        params: Mapping[str, Any] | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Self:
        """Configure from the params mapping of the one call shape, parsed as `TaskCall` parses it."""
        task = object.__new__(cls)
        ConfiguredTask.__init__(task, model, params or {}, backend_params)
        return task

    @property
    def spec(self) -> TaskSpec:
        """The declaration of this task."""
        return task_spec(self.name, self.registry)

    @property
    def model(self) -> ModelRef | None:
        """The model reference, if one was given."""
        return self._model

    @property
    def params(self) -> TaskParams:
        """The validated params."""
        return self._params

    @property
    def backend_params(self) -> Mapping[str, Any]:
        """The per-backend params, by backend name, as given."""
        return self._backend_params

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; use with_params")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __repr__(self) -> str:
        """Return the class with its model and given params."""
        return f"{type(self).__name__}(model={None if self._model is None else str(self._model)!r}, **{self._given!r})"

    def _validate_params(self, given: Mapping[str, Any]) -> TaskParams:
        try:
            return TaskCall.parse_params(self.name, given, self.registry)
        except InconsistentInputs as error:
            raise api_error(error) from None  # type: ignore[misc]
        except (ValidationError, ValueError) as error:
            raise _params_error(self.name, self.spec.params, given, error) from None

    def _replace(self, changes: Mapping[str, Any]) -> Self:
        merged = {**self._given, **{k: v for k, v in changes.items() if v is not UNSET}}
        changed = type(self)(self._model, **merged, backend_params=self._backend_params)
        object.__setattr__(changed, "_step_name", self._step_name)
        return changed

    def named(self, name: str) -> Self:
        """DRAFT: return this task under the step name `name`, for a call inside a pipeline (`sl.pipeline`).

        Raises:
            ApiError: `name` is not one a step can have.
        """
        if not re.fullmatch(PORT_NAME, name):
            raise ApiError("invalid_pipeline", f"a step cannot be named {name!r}", "use letters, digits, and `_`")
        named = self._replace({})
        object.__setattr__(named, "_step_name", name)
        return named

    def _run(self, inputs: Mapping[str, Any]) -> Result:
        """Run this task on `inputs`; in a pipeline being written, add it as a step, whose outputs read as a result."""
        if BUILD.get() is not None:
            inputs = self._present(inputs)
            check_inputs(self.name, self.spec.inputs, inputs, self.spec.accepting)
            return cast("Result", add(self, inputs, self._step_name))
        try:
            result = _session_call(self._call(opened(self.spec.inputs, inputs)))
        except Exception as error:
            reraise(error)
        warn_of_call(self.name, result.language)
        slow_tiles.warn_of_call(self.name, result)
        doubtful_times.warn_of_call(self.name, result)
        voices_in_silence.warn_of_call(self.name, result)
        return result

    def _map(self, dataset: Dataset, bind: Mapping[str, str] | None) -> ResultSet:
        from senselab._api.facade import map_over  # noqa: PLC0415 - the facade imports this module

        return map_over(self, dataset, bind)

    def _task_call(self) -> TaskCall:
        """Return the call of this task with no inputs, to be bound from a dataset's records."""
        spec = self.spec
        return TaskCall(
            task=spec.name,
            task_version=spec.version,
            inputs={},
            params=self._params,
            model=self._model,
            backend_params=self._backend_params,
        )

    def _present(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Return `inputs` without those the call leaves out (`TaskSpec.given`)."""
        try:
            return self.spec.given(inputs)
        except WrongInputs as error:
            fix = f"see `describe({self.spec.name!r})` for each input"
            raise ApiError("wrong_inputs", str(error), fix, field=", ".join(error.ports)) from None

    def _call(self, inputs: Mapping[str, Any]) -> TaskCall:
        spec, inputs = self.spec, self._present(inputs)
        check_inputs(spec.name, spec.inputs, inputs, spec.accepting)
        return TaskCall(
            task=spec.name,
            task_version=spec.version,
            inputs=inputs,
            params=self._params,
            model=self._model,
            backend_params=self._backend_params,
        )


def opened(ports: Mapping[str, str], inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Return `inputs`, the sound `multimodal.demux` takes out in place of a path to sound in a container.

    `ports` is the type of each input.

    Raises:
        InputUnreadable: a container has no sound that can be taken out.
    """

    def one(port: str, value: object) -> object:
        if ports.get(port) not in ("Audio", "RegularSeries") or not isinstance(value, str | PathLike):
            return value
        if not holds_contained_sound(Path(value)):
            return value
        taken = {"task": "multimodal.demux", "inputs": {"video": value}}
        sound = _session_call(TaskCall.model_validate(taken)).outputs["audio"]
        if isinstance(sound, Absent):
            raise InputUnreadable(f"input {port!r}: the file {Path(value).name!r} gives no sound: {sound.cause}")
        return sound

    return {port: one(port, value) for port, value in inputs.items()}


def _session_call(task: TaskCall) -> Result:
    """Run `task` with the session's settings."""
    from senselab._api.facade import session  # noqa: PLC0415 - the facade imports this module

    current = session()
    return run_call(task, config=current.config, profile=current.execution, session=current.pool, store=current.store)


def _model_ref(model: ModelRef | str | None, task: str) -> ModelRef | None:
    try:
        return TaskCall.parse_model(model)
    except ValueError as error:
        names = names_of(task)
        listed = f". The models of {task} are {', '.join(names)}: model=sl.{task}.models.<name>" if names else ""
        raise ApiError(
            "invalid_model",
            f"{error}{listed}",
            "write the model as `org/name@revision`, `url:...` or `local:...`",
            "model",
            closest(str(model), names),
        ) from None


def _params_error(task: str, model: type[DeclaredParams], given: Mapping[str, Any], error: Exception) -> ApiError:
    known = sorted(model.model_fields)
    unknown = sorted(set(given) - set(known))
    if unknown:
        return ApiError(
            "unknown_param",
            f"task {task!r} has no param {unknown[0]!r}",
            f"use one of the declared params: {known}",
            field=unknown[0],
            suggestions=closest(unknown[0], known),
        )
    first = error.errors()[0] if isinstance(error, ValidationError) and error.errors() else None
    field = str(first["loc"][0]) if first and first["loc"] else None
    if first and first["type"] == "missing" and len(first["loc"]) == 1:
        text = f"{task}(): missing a required argument: {field!r}"
        return ApiError("wrong_inputs", text, f"see `describe({task!r})` for each param", field=field)
    return ApiError(
        "invalid_param",
        f"param {field!r} of task {task!r} is invalid: {first['msg'] if first else error}",
        f"see `describe({task!r})` for the type of each param",
        field=field,
    )
