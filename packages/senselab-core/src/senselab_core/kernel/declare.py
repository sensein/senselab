"""Task and backend declarations, the registry that holds them, and the identity of a call.

Declarations only: no graph, planner or execution (ADR-001).
"""

import re
import types
import typing
from collections.abc import Callable, Iterable, Mapping, Set
from enum import Enum
from typing import Annotated, Any, Final, Literal, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from senselab_worker.faults import ContentFault

import senselab_core.kernel.time  # noqa: F401 - importing it defines the time types
from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr, StrMap, refuse_unknown
from senselab_core.kernel._kinds import MAPPINGS, SEQUENCES, UNIONS, plain, wrong_kind
from senselab_core.kernel._param_values import ParamValues, check_values, non_empty, one_of
from senselab_core.kernel._precision import check_declared
from senselab_core.kernel.absent import AbsentMode
from senselab_core.kernel.companions import Companion, check_companions
from senselab_core.kernel.dataset_profile import ARTIFACT_SLICE, SECTIONS
from senselab_core.kernel.embedding_purposes import EmbeddingPurpose, check_purpose
from senselab_core.kernel.formats import Formatted
from senselab_core.kernel.identity import (
    SLICE_PART,
    SLICE_PLACEHOLDER,
    Attestation,
    CallIdentity,
    Params,
    ProfileSliceIdentity,
    ResolvedModel,
    SliceName,
)
from senselab_core.kernel.offers import Offers, check_offers
from senselab_core.kernel.port_types import PORT_PROTOCOLS, optional_ports, port_types
from senselab_core.kernel.signals import Recording
from senselab_core.kernel.variations import Reproducibility, Variation

C = TypeVar("C", bound=type)
V = TypeVar("V")

TaskKind = Literal["transform", "fit"]

PORT_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
"""A kernel port type name, a node id or a graph port name."""
LIST_PORT = re.compile(rf"^list\[({PORT_NAME}|list\[{PORT_NAME}\])\]$")
"""A `list[T]` port type; group 1 is `T`, itself a list where a graph maps a list port over the records."""


def list_item(port_type: str) -> str | None:
    """Return `T` of a `list[T]` port type, None for any other."""
    return found[1] if (found := LIST_PORT.match(port_type)) else None


def member_type(port_type: str) -> str:
    """Return the type of what a port holds, out of every list around it."""
    return member_type(item) if (item := list_item(port_type)) else port_type


OUTPUT_AFFECTING: frozenset[str] = frozenset({"batch_formation", "chunk_grid"})
"""Logical-key components a backend may declare output-affecting (ADR-002)."""


class DuplicateDeclaration(ValueError):
    """A declaration repeats an existing one; `existing` is that one."""

    def __init__(self, message: str, existing: "TaskSpec | BackendSpec") -> None:
        """Hold the existing declaration."""
        super().__init__(message)
        self.existing = existing


class UnknownTask(LookupError):
    """A task name that no declaration in the registry carries."""


class RetiredTask(UnknownTask):
    """A task name a declared task replaced; `replacement` is that task's name."""

    def __init__(self, name: str, replacement: str) -> None:
        """Name the retired name and its replacement."""
        super().__init__(f"task {name!r} is retired; call {replacement!r}")
        self.replacement = replacement


class UnsupportedParams(ValueError):
    """A param value the placed backend does not support (`BackendSpec.supports`, `offers`): a configuration error."""


class InconsistentInputs(ContentFault, ValueError):
    """A call's inputs or params contradict a constraint its task declares."""


WHOLE_KEY = "given_whole"
"""The `json_schema_extra` key that declares a block param as one unit: given whole or not at all."""


class WrongInputs(ValueError):
    """A call that does not give a task's inputs: `ports` are those it lacks or that the task does not have."""

    def __init__(self, spec: "TaskSpec", given: Iterable[str]) -> None:
        """Say what `spec` takes, which of it may be left out, and what was `given`."""
        held = set(given)
        self.ports = sorted((set(spec.inputs) - held - set(spec.optional)) | (held - set(spec.inputs)))
        takes = f"{sorted(set(spec.inputs) - set(spec.optional))}"
        takes += f", and {list(spec.optional)} may be left out" if spec.optional else ""
        super().__init__(f"task {spec.name!r} takes inputs {takes}; got {sorted(held)}")


def is_whole(field: FieldInfo) -> bool:
    """Whether `field` is a block declared whole (`WHOLE_KEY`)."""
    extra = field.json_schema_extra
    return isinstance(extra, dict) and extra.get(WHOLE_KEY) is True


def merged(
    base: Mapping[str, Any],
    top: Mapping[str, Any],
    additive: Set[str] = frozenset(),
    *,
    model: "type[BaseModel] | None",
) -> dict[str, Any]:
    """Return `top` over `base`: mappings merge at any depth, and any other value of `top` replaces the one of `base`.

    Lists under a key in `additive` take the union. `model` is the params model both are values of: a block it declares
    whole (`WHOLE_KEY`) is replaced. None says that they are values of no params model.
    """
    fields = {} if model is None else model.model_fields
    out = dict(base)
    for key, value in top.items():
        held, field = out.get(key), fields.get(key)
        if isinstance(held, Mapping) and isinstance(value, Mapping) and not (field and is_whole(field)):
            out[key] = merged(held, value, additive, model=_block_type(field))
        elif key in additive and isinstance(held, list) and isinstance(value, list):
            out[key] = [*held, *(item for item in value if item not in held)]
        else:
            out[key] = value
    return out


def _block_type(field: FieldInfo | None) -> "type[DeclaredParams] | None":
    kind = None if field is None else field.annotation
    return kind if isinstance(kind, type) and issubclass(kind, DeclaredParams) else None


def blocks(model: type[BaseModel]) -> "dict[str, DeclaredParams]":
    """Return the default of each param of `model` that is a block of settings: its default is a `DeclaredParams`."""
    defaults = {n: f.get_default(call_default_factory=True) for n, f in model.model_fields.items()}
    return {n: d for n, d in defaults.items() if isinstance(d, DeclaredParams)}


class DeclaredParams(BaseModel):
    """Base for declared params: immutable, checked for unknown names and wrong kinds, blocks filled from defaults.

    A mapping given for a field whose default is itself a `DeclaredParams` (a block) is merged over that default
    (`merged`), so it holds only the values that change: a member left out takes the packaged value, an optional one
    too. A block declared whole (`WHOLE_KEY`) is given with all its parts or not at all, and a member left out takes
    the member's own default. A boolean or text for a number, and anything but a boolean for a boolean,
    is refused; an integer serves for a number.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _refuse_unknown(cls, data: object) -> object:
        if isinstance(data, Mapping):
            refuse_unknown("param", data, cls.model_fields)
        return data

    @field_validator("*", mode="before")
    @classmethod
    def _fill_block_and_check_kind(cls, value: Any, info: ValidationInfo) -> Any:  # noqa: ANN401 - whatever was given
        assert info.field_name is not None
        field = cls.model_fields[info.field_name]
        value = plain(value)
        if isinstance(value, Mapping):
            default = field.get_default(call_default_factory=True)
            if isinstance(default, DeclaredParams):
                if is_whole(field):
                    _refuse_part(info.field_name, value, type(default))
                name = info.field_name
                return merged({name: default.model_dump()}, {name: value}, model=cls)[name]
        refused = wrong_kind(field.annotation, value)
        if refused is not None:
            raise ValueError(info.field_name + refused)
        return value


def _refuse_part(name: str, value: Mapping[str, Any], block: type[DeclaredParams]) -> None:
    refuse_unknown("param", value, block.model_fields)
    missing = sorted(n for n, f in block.model_fields.items() if f.is_required() and n not in value)
    if missing:
        raise ValueError(f"{name} is given whole or not at all; missing: {missing}")


PROBE_KEY = "contract_probe"
"""The `json_schema_extra` key under which a param declares the sample value contract cases build it with."""


class TaskParams(DeclaredParams):
    """Base for a task's params."""

    @classmethod
    def contract_sample(cls, name: str) -> Any:  # noqa: ANN401 - a param's value
        """Return the sample param `name` declares under `PROBE_KEY`.

        Raises:
            KeyError: the param declares none.
        """
        extra = cls.model_fields[name].json_schema_extra
        return (extra if isinstance(extra, dict) else {})[PROBE_KEY]


class BackendParams(DeclaredParams):
    """Base for a backend's params, validated against the chosen backend only."""

    def needed_device_memory(self, stated: int | None) -> int | None:
        """Return the bytes of device memory these params need; the backend's `stated` figure unless overridden."""
        return stated


class NonCanonicalParams(TypeError):
    """A params model declares a field whose type has no canonical JSON form."""


_SCALARS: tuple[type, ...] = (type(None), bool, int, float, str)


def check_canonical_params(model: type[BaseModel]) -> None:
    """Check that every field of `model` has a type whose values have one canonical JSON form.

    Allowed, recursively: `None`, `bool`, `int`, `float`, `str`; `Literal` of those; an `Enum` whose
    values are all `str`; `list[X]`, `tuple[X, ...]` and `tuple[X, Y, ...]`; `dict[str, X]` and
    `Mapping[str, X]`; `Optional` and unions of allowed types; nested `DeclaredParams`; and
    `Annotated` constraints over any of these.

    Raises:
        NonCanonicalParams: naming the first field and type outside that set, such as `set`,
            `frozenset`, `Decimal`, `datetime`, `Path`, `bytes`, `Any` or `object`.
    """
    _check_model(model, model.__name__, set())


def _check_model(model: type[BaseModel], where: str, seen: set[type[BaseModel]]) -> None:
    if model in seen:
        return
    seen.add(model)
    for name, field in model.model_fields.items():
        _check_type(field.annotation, f"{where}.{name}", seen)


def _check_type(t: object, where: str, seen: set[type[BaseModel]]) -> None:
    origin = typing.get_origin(t)
    if origin is None:
        _check_plain(t, where, seen)
    else:
        _check_generic(origin, typing.get_args(t), t, where, seen)


def _check_generic(origin: object, args: tuple[object, ...], t: object, where: str, seen: set[type[BaseModel]]) -> None:
    if origin is Annotated:
        _check_type(args[0], where, seen)
    elif origin is Literal:
        bad = [a for a in args if type(a) not in _SCALARS]
        if bad:
            raise NonCanonicalParams(f"{where}: Literal values must be JSON scalars, got {bad!r}")
    elif origin in UNIONS or (origin in SEQUENCES and args):
        for arg in args:
            if arg is not Ellipsis:
                _check_type(arg, where, seen)
    elif origin in MAPPINGS and len(args) == 2:  # noqa: PLR2004 - a mapping type has a key and a value parameter
        if args[0] is not str:
            raise NonCanonicalParams(f"{where}: mapping keys must be str, got {args[0]!r}")
        _check_type(args[1], where, seen)
    else:
        raise NonCanonicalParams(f"{where}: {t!r} has no canonical JSON form; declare a canonical type")


def _check_plain(t: object, where: str, seen: set[type[BaseModel]]) -> None:
    if t in _SCALARS:
        return
    if isinstance(t, type) and issubclass(t, Enum):
        if not all(type(m.value) is str for m in t):
            raise NonCanonicalParams(f"{where}: an Enum param must have str values, {t.__qualname__} does not")
    elif isinstance(t, type) and issubclass(t, DeclaredParams):
        _check_model(t, where, seen)
    else:
        raise NonCanonicalParams(f"{where}: {t!r} has no canonical JSON form; declare a canonical type")


BY_REFERENCE = ("clock_id", "start")
"""The properties of `InputsAgree` that are of a run, not of a value, checked before a job is looked up."""


class InputsAgree(Frozen):
    """The two input ports `ports` hold values with equal `property`; one list port named twice, its members.

    For `clock_id`, a recording's clock and every clock any other value carries (`clocks_in`) are one live clock in the
    run. For `start`, recordings whose absolute start is known start at most half a sample apart; one of unknown start
    agrees with any.
    """

    kind: Literal["inputs_agree"] = "inputs_agree"
    ports: tuple[str, str]
    property: Literal["clock_id", "start", "text", "sampling_rate", "channels", "frames"]


class ParamsOrdered(Frozen):
    """The param `low` is at most the param `high`, whenever both are given."""

    kind: Literal["params_ordered"] = "params_ordered"
    low: NonEmptyStr
    high: NonEmptyStr


Constraint = Annotated[InputsAgree | ParamsOrdered, Field(discriminator="kind")]
"""A relation between a task's inputs or between its params, checked before a call is keyed."""

AbsentModes = Annotated[Mapping[str, AbsentMode], AfterValidator(FrozenMapping), PlainSerializer(dict)]
"""A read-only mapping of input port to the mode it takes an `Absent` in; serialised as a dict."""


def _data_path(path: str) -> str:
    parts = path.split("/")
    if "\\" in path or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"data_sources path {path!r} is not a relative file path of /-separated names")
    return path


DataPath = Annotated[str, AfterValidator(_data_path)]
"""A packaged file's path relative to the declaring module's top-level package, `/`-separated."""


ROWED = ("EmbeddingRows", "Intervals")
"""The types of the output ports `TaskSpec.same_rows` may name."""


class TaskSpec(Frozen):
    """A declared task: its name and version, kind, typed ports, params model, constraints and profile slices.

    `inputs` and `outputs` map port names to kernel type names. `constraints` name only declared ports and params.
    `profile_slices` names the profile slices a call of the task reads; each enters its key by identity.
    `optional` names the input ports a call may leave out, declared after the others (`T | None` in a task class): the
    worker reads None there, the call's key holds nothing of the port, and its provenance names it (`given`).
    `absent` gives the mode of each input port that does not propagate an `Absent`; a `fill` port's value is the
    params field `fill_<port>`. `like` maps an output port to the input port whose concrete type it takes in a graph:
    the output is declared as that input's type, or a list of it, and the worker returns the input's class.
    `data_sources` names the packaged files its implementation reads (`DataPath`). `slice_checks` maps a declared
    slice to the `module:function` that checks its value at plan time: `function(value, params)` raises `LookupError`
    for a value the slice lacks and `ValueError` for one it should not have. `bounded_by_input` names the params that
    are durations in seconds the model's `max_input` bounds, which a plan refuses above it. `span_keyed` names the
    `Video` input ports whose clip enters the key by its span on its source's clock as well as by its frames, and
    `source_keyed` the input ports whose clip does by the content of its source file too: those an output names the
    source of, or takes sound from.
    `input_forms` maps an input port to the `module:function` that makes the contract harness's value for it of the one
    generated for its type, `function(value) -> value` on kernel values: for a port that takes only some values of its
    type, such as audio of two channels, or outputs that hold content only for some, such as gaps. A form returns a
    value of the port's type, deterministically and offline (`testing.contracts.InputFormError`); a list port that
    accepts absences may hold `Absent` elements. `by_position` names the list input ports whose elements' positions
    the task gives in its outputs or reads a meaning from: no `drop` may come before one, in the task or in a graph.
    `same_rows` names output ports of `ROWED` types whose rows are of the same things, in one order, such as faces and
    their embeddings: outputs that differ in their number of rows are refused. A task with an output of each of these
    types has to say it, or `()` when their rows are of different things.
    `reply_changes` and `other_counts` map each count a backend may give in its `senselab_worker.notes.validation` to
    what it says: that something was left out of a model's reply or changed in it, or anything else.
    """

    name: NonEmptyStr
    version: NonEmptyStr
    kind: TaskKind
    inputs: StrMap
    outputs: StrMap
    params: type[TaskParams]
    constraints: tuple[Constraint, ...] = ()
    profile_slices: tuple[SliceName, ...] = ()
    absent: AbsentModes = FrozenMapping({})
    like: StrMap = FrozenMapping({})
    data_sources: tuple[DataPath, ...] = ()
    slice_checks: StrMap = FrozenMapping({})
    bounded_by_input: tuple[NonEmptyStr, ...] = ()
    span_keyed: tuple[NonEmptyStr, ...] = ()
    source_keyed: tuple[NonEmptyStr, ...] = ()
    input_forms: StrMap = FrozenMapping({})
    by_position: tuple[NonEmptyStr, ...] = ()
    same_rows: tuple[NonEmptyStr, ...] | None = None
    optional: tuple[NonEmptyStr, ...] = ()
    reply_changes: StrMap = FrozenMapping({})
    other_counts: StrMap = FrozenMapping({})

    @model_validator(mode="after")
    def _optional_inputs_come_last(self) -> "TaskSpec":
        required = len(self.inputs) - len(self.optional)
        if self.optional and (required < 1 or list(self.inputs)[required:] != list(self.optional)):
            raise ValueError(
                f"{self.name}: optional names {self.optional}; they are the last of the inputs {list(self.inputs)}, "
                "after at least one that every call gives"
            )
        return self

    @model_validator(mode="after")
    def _counts_have_a_name_and_one_meaning(self) -> "TaskSpec":
        if both := sorted(self.reply_changes.keys() & self.other_counts.keys()):
            raise ValueError(f"{self.name}: {both} are in both reply_changes and other_counts: keep each in one")
        if not all(name.strip() and what.strip() for name, what in {**self.reply_changes, **self.other_counts}.items()):
            raise ValueError(f"{self.name}: a count in reply_changes or other_counts has no name or no meaning")
        return self

    @model_validator(mode="after")
    def _same_rows_name_outputs_with_rows(self) -> "TaskSpec":
        if self.same_rows is None:
            rowed = [p for p, kind in self.outputs.items() if kind in ROWED]
            if {self.outputs[p] for p in rowed} == set(ROWED):
                raise ValueError(
                    f"{self.name}: name the outputs of {rowed} whose rows are of the same things in same_rows, or say "
                    "that none are with same_rows=()"
                )
            return self
        wrong = sorted(p for p in self.same_rows if self.outputs.get(p) not in ROWED)
        if wrong or len(self.same_rows) == 1:
            raise ValueError(f"{self.name}: same_rows names two or more outputs of {ROWED}, not {self.same_rows}")
        return self

    @model_validator(mode="after")
    def _input_forms_map_inputs_to_functions(self) -> "TaskSpec":
        for port, form in self.input_forms.items():
            module, _, function = form.partition(":")
            if port not in self.inputs or not module or not function:
                raise ValueError(f"{self.name}: input_forms maps {port!r} to {form!r}, not an input to module:function")
        return self

    @model_validator(mode="after")
    def _span_keyed_names_video_inputs(self) -> "TaskSpec":
        wrong = sorted(p for p in self.span_keyed if self.inputs.get(p) != "Video")
        if wrong:
            raise ValueError(f"{self.name}: span_keyed names {wrong}, which are not Video input ports")
        if wrong := sorted(p for p in self.source_keyed if self.inputs.get(p) not in ("Video", "Sequenced")):
            raise ValueError(f"{self.name}: source_keyed names {wrong}, which are not input ports of one video")
        return self

    @model_validator(mode="after")
    def _ports_are_not_reserved(self) -> "TaskSpec":
        reserved = sorted(p for p in (*self.inputs, *self.outputs) if p.startswith("_"))
        if reserved:
            raise ValueError(f"{self.name}: port names starting with an underscore are reserved, got {reserved}")
        return self

    @model_validator(mode="after")
    def _like_names_an_input_of_the_output_type(self) -> "TaskSpec":
        for output, port in self.like.items():
            declared = self.inputs.get(port)
            if output not in self.outputs or declared is None:
                raise ValueError(f"{self.name}: like maps {output!r} to {port!r}; name an output and an input port")
            allowed = (declared, f"list[{declared}]", list_item(declared))
            if self.outputs[output] not in allowed:
                raise ValueError(
                    f"{self.name}: output {output!r} is like {port!r}, so it is {declared}, list[{declared}] or "
                    f"the element of a list input, not {self.outputs[output]}"
                )
        return self

    @model_validator(mode="after")
    def _slices_name_sections_and_params(self) -> "TaskSpec":
        for name in self.profile_slices:
            source, section, *rest = name.split(".")
            if source == "dataset" and section not in SECTIONS:
                raise ValueError(f"{self.name}: slice {name!r} names no dataset profile section; one of {SECTIONS}")
            if f"{source}.{section}." == ARTIFACT_SLICE and len(rest) != 1:
                raise ValueError(f"{self.name}: slice {name!r} is not one whole artifact, {ARTIFACT_SLICE}<key>")
            unknown = sorted(set(re.findall(SLICE_PLACEHOLDER, name)) - set(self.params.model_fields))
            if unknown:
                raise ValueError(f"{self.name}: slice {name!r} names {unknown}, which are not params of the task")
        return self

    @model_validator(mode="after")
    def _bounds_name_params(self) -> "TaskSpec":
        unknown = sorted(set(self.bounded_by_input) - set(self.params.model_fields))
        if unknown:
            raise ValueError(f"{self.name}: bounded_by_input names {unknown}, which are not params of the task")
        return self

    @model_validator(mode="after")
    def _checks_name_declared_slices(self) -> "TaskSpec":
        unknown = sorted(set(self.slice_checks) - set(self.profile_slices))
        if unknown:
            raise ValueError(f"{self.name}: slice_checks name {unknown}, which are not in its profile_slices")
        return self

    def resolved_slices(self, params: Mapping[str, Any]) -> tuple[str, ...]:
        """Return the declared slice names with each `{param}` filled from `params`, a node's completed params.

        Raises:
            ValueError: a filled param's value is not one key of a path.
        """
        return tuple(
            re.sub(SLICE_PLACEHOLDER, lambda found: self._slice_part(name, found[1], params), name)
            for name in self.profile_slices
        )

    def _slice_part(self, name: str, param: str, params: Mapping[str, Any]) -> str:
        value = params.get(param)
        if not isinstance(value, str) or re.fullmatch(SLICE_PART, value) is None:
            raise ValueError(
                f"{self.name}: slice {name!r} takes {{{param}}} from param {param!r}, whose value {value!r} is not one"
                " key of a path"
            )
        return value

    @property
    def accepting(self) -> frozenset[str]:
        """The input ports that take an `Absent` as their value."""
        return frozenset(port for port, mode in self.absent.items() if mode == "accept")

    def drop_refusal(self, port: str) -> str | None:
        """Return why no absent element may be dropped before `port`, None when one may (`by_position`)."""
        if port not in self.by_position:
            return None
        accepts = port in self.accepting
        return (
            f"{self.name}: absent {port!r} is drop, but the task tells its elements apart by position, and each one "
            f"after a dropped one would be taken for another; {'leave drop out' if accepts else 'declare accept'}, as "
            "the port then takes the absent value itself"
        )

    @model_validator(mode="after")
    def _absent_modes_name_inputs(self) -> "TaskSpec":
        wrong = sorted(p for p in self.by_position if list_item(self.inputs.get(p, "")) is None)
        if wrong:
            raise ValueError(f"{self.name}: by_position names {wrong}, which are not list input ports")
        for port, mode in self.absent.items():
            if port not in self.inputs:
                raise ValueError(f"{self.name}: absent names {port!r}, which is not an input port")
            if mode == "propagate":
                raise ValueError(f"{self.name}: absent {port!r} is propagate, which every port does unless declared")
            if mode == "drop" and (refusal := self.drop_refusal(port)):
                raise ValueError(refusal)
            if mode == "fill" and f"fill_{port}" not in self.params.model_fields:
                raise ValueError(f"{self.name}: absent {port!r} is fill, so params must declare fill_{port}")
        return self

    @model_validator(mode="after")
    def _constraints_name_declared_things(self) -> "TaskSpec":
        for c in self.constraints:
            names, declared = (
                (c.ports, self.inputs) if isinstance(c, InputsAgree) else ((c.low, c.high), self.params.model_fields)
            )
            unknown = [n for n in names if n not in declared]
            if unknown:
                raise ValueError(f"{self.name}: constraint {c.kind} names {unknown}, which the task does not declare")
        return self

    def given(self, inputs: Mapping[str, V]) -> dict[str, V]:
        """Return the `inputs` of a call without the optional ones that are None, which is leaving them out.

        Raises:
            WrongInputs: `inputs` names a port the task does not have, or lacks one that every call gives.
        """
        found = {p: v for p, v in inputs.items() if v is not None or p not in self.optional}
        if set(found) - set(self.inputs) or set(self.inputs) - set(found) - set(self.optional):
            raise WrongInputs(self, found)
        return found

    def check_inputs(self, values: Mapping[str, object]) -> None:
        """Check each `InputsAgree` constraint on `values`, but for those of a property `BY_REFERENCE`.

        A constraint on an optional input that is left out is not checked.

        Raises:
            InconsistentInputs: two inputs differ in a property the task declares they share.
        """
        for c in self.constraints:
            if isinstance(c, InputsAgree) and c.property not in BY_REFERENCE and set(c.ports) <= set(values):
                first, second = (getattr(values[p], c.property) for p in c.ports)
                if first != second:
                    raise InconsistentInputs(
                        f"inputs {c.ports[0]!r} and {c.ports[1]!r} of {self.name!r} differ in {c.property}: "
                        f"{first!r} and {second!r}"
                    )

    def check_params(self, params: BaseModel) -> None:
        """Check each `ParamsOrdered` constraint against the validated params.

        Raises:
            InconsistentInputs: a `low` param exceeds its `high` param.
        """
        for c in self.constraints:
            if isinstance(c, ParamsOrdered):
                low, high = getattr(params, c.low), getattr(params, c.high)
                if low is not None and high is not None and low > high:
                    raise InconsistentInputs(f"param {c.low!r} ({low}) exceeds param {c.high!r} ({high})")


EnvName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]*$")]
"""The name of an env and its lock: lower-case letters, digits and hyphens."""


class Env(Frozen):
    """Where a backend runs: `host` in the senselab venv, `isolated` in its own locked env, `server` in an engine's env.

    Build with `Env.host()`, `Env.isolated(name)` or `Env.server(name)`; `name` names the env's lock.
    """

    kind: Literal["host", "isolated", "server"]
    name: EnvName | None = None

    @model_validator(mode="after")
    def _check_name(self) -> "Env":
        if (self.kind == "host") != (self.name is None):
            raise ValueError(f"an {self.kind} env {'takes no' if self.kind == 'host' else 'needs a'} name")
        return self

    @classmethod
    def host(cls) -> "Env":
        """Return the in-process env, the locked senselab venv."""
        return cls(kind="host")

    @classmethod
    def isolated(cls, name: str) -> "Env":
        """Return the locked env `name` that a worker subprocess runs in."""
        return cls(kind="isolated", name=name)

    @classmethod
    def server(cls, name: str) -> "Env":
        """Return the env `name` of a long-lived engine process."""
        return cls(kind="server", name=name)


class ServerConfig(Frozen):
    """How a server backend's engine runs.

    `settings` are the keys `vllm_server.server_args` reads. How long the engine has to become healthy is the
    profile's `vllm.startup_s`, not a property of the backend.
    """

    settings: Params


TunableValue = bool | int | float | str
Tunables = Annotated[
    Mapping[str, tuple[TunableValue, ...]],
    AfterValidator(lambda v: FrozenMapping({k: non_empty(k, x) for k, x in v.items()})),
    PlainSerializer(dict),
]
"""A read-only mapping of tunable name to its declared values, at least one each."""


ModuleName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*$")]


RESERVED_VARIABLE_NAMES = frozenset({"PATH", "VIRTUAL_ENV"})
"""Variables a declaration never sets: the executable search path and an outer env's root."""
RESERVED_VARIABLE_PREFIXES = ("PYTHON", "LD_", "DYLD_", "CONDA_")
"""Prefixes of variables a declaration never sets: the interpreter's path and isolation flags, the dynamic loader's
search and preloads, and an outer env's."""


def reserved_variable(name: str) -> bool:
    """Return whether `name` is reserved: a declared launch variable of that name would undo a worker's isolation."""
    return name in RESERVED_VARIABLE_NAMES or name.startswith(RESERVED_VARIABLE_PREFIXES)


MODEL_RATE: Final = "model"
"""The `audio_rate` of a backend that takes the rate its model's processor names."""


class BackendSpec(Frozen):
    """A declared implementation of a task.

    `models` are the catalogue models it serves; `env` where it runs; `batch_invariant` whether an
    item's outputs are independent of its batch-mates; `tunables` the declared values of each
    tunable; `worker` the module serving `load(init)` and `handle(state, items, params)`; `worker_sources` the
    source file of each module of an isolated backend's worker, by dotted name, `worker` among them (empty
    for a host or server backend and for a worker the runtime itself provides), which `ensure_env` places in the env;
    `load_stub` the `init` under which `load` builds the fake stack's model in place of weights; `params` its
    `BackendParams` model; `server` the engine configuration of an `Env.server` backend, whose `worker` module runs in
    this process and is given the running server (`load` takes it in `init["server"]`); `requirements` the
    requirement strings a host backend needs from the senselab lock (`ensure_env` refuses an `Env.host()` backend
    unless that lock covers each). `output_affecting` names the components of `OUTPUT_AFFECTING` that change this
    backend's outputs and so enter its call identity, held sorted and once each; `chunk_grid` names the grid its worker
    cuts an item into when that grid is not a backend param; `min_input_ns` the shortest audio, in ns, it accepts, which
    its worker refuses shorter than with a `ContentFault` before the model runs (`None` for no minimum);
    `audio_channels` and `audio_rate` the number of channels and the rate in Hz of the audio it accepts, others being
    a `ContentFault` too (`None` for any, `MODEL_RATE` for the rate of its model's processor);
    `min_frame_px` the smallest side, in pixels, of a video it accepts (`None` for no minimum);
    `empty_outputs_allowed` how many of the batch-invariance case's items may leave an output port empty (every item
    fills every port by default); `reads_clips` whether
    it reads a clip (a `Video` with a span) as its span, which the runtime refuses it otherwise. `input_types` names,
    by input port, the concrete kernel type it reads through a port the task declares as a protocol. `supports`
    maps a task param to the only values this backend takes (every value when the param is absent). `offers` lists,
    per value of one param, the names another, subset-valued, param may hold (`Offers`). `data_sources` names the
    packaged files its implementation reads (`DataPath`). `device_memory_bytes` is the device memory, in bytes, a GPU
    must have for it to run (`None` where it declares none), unless its params need another
    (`BackendParams.needed_device_memory`): placement refuses a host none of whose cards has that much.
    `launch_variables` are environment variables its worker's process is started with, over the profile's
    (`launch.worker_variables`), and so enter the worker's launch digest. `precision` is the torch dtype it runs a
    model in, by device kind, one for each of `devices` (empty for a backend without a model), and on CUDA where
    float32 work may run in TF32 (`senselab_worker.precision`); its worker is given the dtype and passes it to its
    library. `recorded_precision` whether it also runs quantized checkpoints, whose precision is what the catalogue
    records of the model, `precision` being the dtype they compute in.
    `varies` says on which GPUs, and with which of its params, its model may answer one input differently from run to
    run (`Variation`); its results record so.
    `replaces_text` whether, given a transcript, it writes the words it hears in place of the given ones.
    `embedding_purpose`: see `embedding_purposes`. `companions` are the models it loads that a call does not name
    (`Companion`).
    """

    task: NonEmptyStr
    name: NonEmptyStr
    version: NonEmptyStr
    stack: NonEmptyStr
    models: tuple[NonEmptyStr, ...] = ()
    env: Env
    devices: tuple[NonEmptyStr, ...] = Field(min_length=1)
    batch_invariant: bool
    tunables: Tunables = FrozenMapping({})
    output_affecting: tuple[str, ...] = ()
    worker: ModuleName
    worker_sources: StrMap = FrozenMapping({})
    load_stub: Params
    params: type[BackendParams] = BackendParams
    server: ServerConfig | None = None
    requirements: tuple[NonEmptyStr, ...] = ()
    chunk_grid: NonEmptyStr | None = None
    min_input_ns: int | None = Field(default=None, gt=0)
    audio_channels: int | None = Field(default=None, gt=0)
    audio_rate: Annotated[int, Field(gt=0)] | Literal["model"] | None = None
    min_frame_px: int | None = Field(default=None, gt=0)
    empty_outputs_allowed: int = Field(default=0, ge=0)
    reads_clips: bool = False
    input_types: StrMap = FrozenMapping({})
    supports: ParamValues = FrozenMapping({})
    launch_variables: StrMap = FrozenMapping({})
    offers: Offers | None = None
    data_sources: tuple[DataPath, ...] = ()
    device_memory_bytes: int | None = Field(default=None, gt=0)
    precision: StrMap = FrozenMapping({})
    recorded_precision: bool = False
    varies: tuple[Variation, ...] = ()
    replaces_text: bool = False
    embedding_purpose: EmbeddingPurpose = "not-known"
    companions: tuple[Companion, ...] = ()

    @model_validator(mode="after")
    def _check_precision(self) -> "BackendSpec":
        check_declared(self.precision, self.devices, bool(self.models or self.recorded_precision))
        return self

    @model_validator(mode="after")
    def _varies_on_its_devices(self) -> "BackendSpec":
        if other := sorted({v.on for v in self.varies} - {*self.devices}):
            raise ValueError(f"varies names {other}, not among the devices {list(self.devices)}")
        for variation in self.varies:
            check_values(f"backend {self.name!r} varies with", variation.when, self.name, self.params)
        return self

    @field_validator("launch_variables")
    @classmethod
    def _check_launch_variables(cls, v: Mapping[str, str]) -> Mapping[str, str]:
        bad = sorted(n for n in v if re.fullmatch(r"[A-Z][A-Z0-9_]*", n) is None)
        if bad:
            raise ValueError(f"launch_variables names {bad}, which are not environment variable names")
        reserved = sorted(n for n in v if reserved_variable(n))
        if reserved:
            raise ValueError(
                f"launch_variables names {reserved}, which a worker's launch reserves (`reserved_variable`)"
            )
        return v

    @field_validator("output_affecting")
    @classmethod
    def _check_output_affecting(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not set(v) <= OUTPUT_AFFECTING:
            raise ValueError(f"output_affecting may name only {sorted(OUTPUT_AFFECTING)}, got {sorted(v)}")
        return tuple(sorted(set(v)))

    @field_validator("worker_sources")
    @classmethod
    def _check_worker_sources(cls, v: Mapping[str, str]) -> Mapping[str, str]:
        bad = [m for m in v if not re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*", m)]
        if bad:
            raise ValueError(f"worker_sources names {bad}, not dotted module names")
        return v

    @model_validator(mode="after")
    def _check_worker_placement(self) -> "BackendSpec":
        if self.worker_sources and self.worker not in self.worker_sources:
            raise ValueError(f"worker_sources must hold the worker module {self.worker!r}")
        if self.worker_sources and self.env.kind == "host":
            raise ValueError("a host backend runs in the senselab venv and places no worker sources")
        return self

    @model_validator(mode="after")
    def _check_server(self) -> "BackendSpec":
        if (self.env.kind == "server") != (self.server is not None):
            raise ValueError("a server backend declares `server`, and no other backend does")
        if self.env.kind == "server" and self.worker_sources:
            raise ValueError("a server backend's worker runs in the senselab venv and places no worker sources")
        return self

    def inputs_for(self, task: "TaskSpec") -> dict[str, str]:
        """Return `task`'s input port types as this backend reads them: `input_types` over the declared ones."""
        return {**task.inputs, **self.input_types}

    def reproducibility(self, device_kind: str, params: BaseModel) -> Reproducibility | None:
        """Return what the record of a result says of another run; None when nothing declared holds for it."""
        return next((v.said for v in self.varies if v.holds(device_kind, params)), None)

    def companions_for(self, params: BaseModel) -> tuple[Companion, ...]:
        """Return the companions a call with `params` runs."""
        return tuple(c for c in self.companions if c.runs(params))

    def unsupported(self, params: BaseModel) -> list[str]:
        """Return why each of `params`' values is outside what the backend takes.

        One entry is `name=value (supports a, b)` for a value outside `supports`; another names the entries of the
        subset-valued param that `offers` does not list for the selecting param's value.
        """
        refused = [
            f"{name}={getattr(params, name)!r} (supports {', '.join(repr(v) for v in allowed)})"
            for name, allowed in self.supports.items()
            if not one_of(getattr(params, name), allowed)
        ]
        offers = self.offers
        if offers is None:
            return refused
        chosen = getattr(params, offers.param)
        selector = getattr(params, offers.by)
        offered = offers.values.get(selector, ())
        if chosen is not None:
            outside = [n for n in chosen if n not in offered]
            if outside:
                listed = ", ".join(offered) or "nothing"
                refused.append(f"{offers.param}={outside!r} ({offers.by}={selector!r} offers {listed})")
        taken = set(offered if chosen is None else chosen)
        refused += [
            f"{fix.param}={getattr(params, fix.param)!r} ({fix.reason})"
            for fix in offers.fixed
            if taken & set(fix.names) and not one_of(getattr(params, fix.param), fix.values)
        ]
        return refused

    @model_validator(mode="after")
    def _check_batching(self) -> "BackendSpec":
        if self.batch_invariant and "batch_formation" in self.output_affecting:
            raise ValueError("a batch-invariant backend cannot declare batch_formation output-affecting")
        return self


class Registry:
    """Declared tasks and their backends, in declaration order.

    Refuses a repeated task name, a repeated backend name within a task, or a backend of an undeclared
    task. Records the module that declared each, when given.
    """

    def __init__(self) -> None:
        """Start empty."""
        self._tasks: dict[str, TaskSpec] = {}
        self._backends: dict[str, dict[str, BackendSpec]] = {}
        self._retired: dict[str, str] = {}
        self._modules: dict[tuple[str, ...], str] = {}

    def add_task(self, spec: TaskSpec, replaces: tuple[str, ...] = (), module: str | None = None) -> None:
        """Declare `spec`, declared in `module`, and each name in `replaces` as retired in its favour.

        A retired name raises `RetiredTask` on lookup.

        Raises:
            NonCanonicalParams: if its params model has a field with no canonical JSON form.
            DuplicateDeclaration: if its name is already declared, or a name in `replaces` is a
                declared or retired name.
        """
        check_canonical_params(spec.params)
        for name in (spec.name, *replaces):
            if name in self._retired:
                existing = self._tasks[self._retired[name]]
                raise DuplicateDeclaration(f"task name {name!r} is retired in favour of {existing.name!r}", existing)
        if spec.name in replaces:
            raise ValueError(f"task {spec.name!r} cannot replace itself")
        taken = [n for n in replaces if n in self._tasks]
        if taken:
            raise DuplicateDeclaration(f"task {taken[0]!r} is declared and cannot be retired", self._tasks[taken[0]])
        if spec.name in self._tasks:
            raise DuplicateDeclaration(f"task {spec.name!r} is already declared", self._tasks[spec.name])
        self._tasks[spec.name] = spec
        self._backends[spec.name] = {}
        self._retired.update(dict.fromkeys(replaces, spec.name))
        if module is not None:
            self._modules[(spec.name,)] = module

    def add_backend(self, spec: BackendSpec, module: str | None = None) -> None:
        """Declare `spec`, declared in `module`, for its task.

        Raises:
            NonCanonicalParams: if its params model has a field with no canonical JSON form.
            UnknownTask: if its task is not declared.
            DuplicateDeclaration: if the task already has a backend of that name.
            ValueError: if `supports` names a field its task's params lack, lists a value that field does not take,
                or leaves out the field's default, `input_types` names a port the task lacks or a type that is
                not a concrete kernel type, or `check_companions` refuses a companion.
        """
        check_canonical_params(spec.params)
        backends = self._task_backends(spec.task)
        for check in (_check_supports, check_offers, _check_input_types, check_companions, check_purpose):
            check(spec, self._tasks[spec.task])
        if spec.name in backends:
            raise DuplicateDeclaration(
                f"backend {spec.name!r} of task {spec.task!r} is already declared", backends[spec.name]
            )
        backends[spec.name] = spec
        if module is not None:
            self._modules[(spec.task, spec.name)] = module

    def snapshot(self) -> "RegistrySnapshot":
        """Return a copy of the declarations, for `restore`."""
        backends = {t: dict(b) for t, b in self._backends.items()}
        return dict(self._tasks), backends, dict(self._retired), dict(self._modules)

    def restore(self, snapshot: "RegistrySnapshot") -> None:
        """Make the declarations those `snapshot` took, dropping any declared since."""
        tasks, backends, retired, modules = snapshot
        self._tasks = dict(tasks)
        self._retired = dict(retired)
        self._backends = {t: dict(b) for t, b in backends.items()}
        self._modules = dict(modules)

    def module(self, task: str, backend: str | None = None) -> str | None:
        """Return the module that declared `task`, or its backend `backend`; None when none was recorded."""
        return self._modules.get((task,) if backend is None else (task, backend))

    def tasks(self) -> list[TaskSpec]:
        """Return the declared tasks."""
        return list(self._tasks.values())

    def spec(self, task: str) -> TaskSpec:
        """Return the declared task `task`, or raise `UnknownTask`."""
        self._task_backends(task)
        return self._tasks[task]

    def backends(self, task: str) -> list[BackendSpec]:
        """Return the backends of `task`, or raise `UnknownTask`."""
        return list(self._task_backends(task).values())

    def retired(self, task: str) -> tuple[str, ...]:
        """Return the retired names `task` replaced, in declaration order."""
        return tuple(name for name, replacement in self._retired.items() if replacement == task)

    def replacement(self, name: str) -> str | None:
        """Return the task that replaced the retired name `name`, or None when `name` is not retired."""
        return self._retired.get(name)

    def _task_backends(self, task: str) -> dict[str, BackendSpec]:
        try:
            return self._backends[task]
        except KeyError:
            if task in self._retired:
                raise RetiredTask(task, self._retired[task]) from None
            raise UnknownTask(f"no task {task!r} is declared; declared: {sorted(self._tasks)}") from None


def backend_label(registry: "Registry", backend: BackendSpec) -> str:
    """Return the name `backend` is known by in `registry`: its own, or `<task>/<backend>` when tasks share the name."""
    shared = sum(b.name == backend.name for t in registry.tasks() for b in registry.backends(t.name)) > 1
    return f"{backend.task}/{backend.name}" if shared else backend.name


def _check_input_types(backend: BackendSpec, task: TaskSpec) -> None:
    """Refuse an `input_types` entry for a port the task lacks or declares concrete, or whose type the port refuses."""
    from senselab_core.kernel.graph import _accepts  # noqa: PLC0415 - graph imports this module

    known = kernel_types()
    for port, kind in backend.input_types.items():
        declared = task.inputs.get(port)
        if declared is None:
            raise ValueError(f"backend {backend.name!r} reads input port {port!r}, which {task.name!r} lacks")
        if known.get(declared) not in PORT_PROTOCOLS:
            raise ValueError(f"backend {backend.name!r} reads {port!r} as {kind!r}, but {declared!r} is not a protocol")
        if kind not in known:
            raise ValueError(f"backend {backend.name!r} reads {port!r} as {kind!r}, which is no kernel type")
        if known[kind] in PORT_PROTOCOLS:
            raise ValueError(f"backend {backend.name!r} reads {port!r} as {kind!r}, a protocol: name a concrete type")
        if not _accepts(kind, declared):
            raise ValueError(f"backend {backend.name!r} reads {port!r} as {kind!r}, which is not a {declared}")


def _check_supports(backend: BackendSpec, task: TaskSpec) -> None:
    """Refuse a `supports` entry that is no param of `task`, lists a value it does not take, or omits its default."""
    check_values(f"backend {backend.name!r} supports", backend.supports, task.name, task.params)
    for name, allowed in backend.supports.items():
        field = task.params.model_fields[name]
        default = field.get_default(call_default_factory=True)
        if not field.is_required() and not one_of(default, allowed):
            raise ValueError(f"backend {backend.name!r} leaves out the default {name}={default!r}")


RegistrySnapshot = tuple[
    dict[str, TaskSpec], dict[str, dict[str, BackendSpec]], dict[str, str], dict[tuple[str, ...], str]
]
"""What `Registry.snapshot` returns: tasks, backends per task, retired names, declaring modules."""

REGISTRY = Registry()
"""The process-wide registry: what discovery merges the declaring packages' `register` calls into."""


def kernel_types() -> dict[str, type]:
    """Return the kernel value types a port may name, by name: every `Recording` and `Formatted` subclass and protocol.

    The protocols are `PORT_PROTOCOLS`. A subclass whose `port_value` is False is left out.
    """
    found: dict[str, type] = {Recording.__name__: Recording} | {p.__name__: p for p in PORT_PROTOCOLS}
    pending: list[type] = [Recording, Formatted]
    while pending:
        for sub in pending.pop().__subclasses__():
            if getattr(sub, "port_value", True):
                found[sub.__name__] = sub
            pending.append(sub)
    return found


def task(  # noqa: PLR0913 - a task declares its name, version, kind, constraints, slices, modes and registry
    *,
    name: str,
    version: str,
    kind: TaskKind,
    constraints: tuple[Constraint, ...] = (),
    profile_slices: tuple[str, ...] = (),
    absent: Mapping[str, AbsentMode] = FrozenMapping({}),
    like: Mapping[str, str] = FrozenMapping({}),
    replaces: tuple[str, ...] = (),
    data_sources: tuple[str, ...] = (),
    slice_checks: Mapping[str, str] = FrozenMapping({}),
    bounded_by_input: tuple[str, ...] = (),
    span_keyed: tuple[str, ...] = (),
    source_keyed: tuple[str, ...] = (),
    input_forms: Mapping[str, str] = FrozenMapping({}),
    by_position: tuple[str, ...] = (),
    same_rows: tuple[str, ...] | None = None,
    reply_changes: Mapping[str, str] = FrozenMapping({}),
    other_counts: Mapping[str, str] = FrozenMapping({}),
    registry: Registry | None = None,
) -> Callable[[C], C]:
    """Set the decorated class's `spec` to its `TaskSpec`, and declare it in `registry` when one is given.

    A package declares such classes in the registry its `register` is given, with `declare_module`. `absent` maps an
    input port to the mode it takes an `Absent` in (`TaskSpec.absent`); `like` maps an output port to the input port
    whose type it preserves (`TaskSpec.like`); `replaces` names the task names it retires (`Registry.add_task`);
    `data_sources` the packaged files it reads (`TaskSpec.data_sources`); `slice_checks` the plan-time checks of its
    slices (`TaskSpec.slice_checks`); `bounded_by_input` the params bounded by the model's input (`TaskSpec`);
    `span_keyed` the Video ports keyed by a clip's span (`TaskSpec.span_keyed`), `source_keyed`
    those keyed by its source file too; `input_forms` the contract harness's
    form of a port's value (`TaskSpec.input_forms`); `by_position` the list ports read by position and
    `same_rows` the outputs with a row for each of the same things (`TaskSpec`); `reply_changes` and `other_counts` say
    what the counts of its backends mean (`TaskSpec`).

    The class holds `inputs` and `outputs`, each mapping port names to kernel value types (a port protocol, a
    `Recording` or a `Formatted` result), to `bool`, or to `list[T]` of one, and may hold `Params`, a `TaskParams`
    subclass (`TaskParams` when absent). An input of type `T | None` may be left out of a call (`TaskSpec.optional`).

    Raises:
        TypeError: if `inputs` or `outputs` is missing or maps a port to anything but a kernel value type or a list
            of one.
    """

    def declare(cls: C) -> C:
        optional = optional_ports(cls)
        spec = TaskSpec(
            name=name,
            version=version,
            kind=kind,
            inputs=port_types(cls, "inputs", optional),
            outputs=port_types(cls, "outputs"),
            params=getattr(cls, "Params", TaskParams),
            constraints=constraints,
            profile_slices=profile_slices,
            absent=absent,
            like=like,
            data_sources=data_sources,
            slice_checks=slice_checks,
            bounded_by_input=bounded_by_input,
            span_keyed=span_keyed,
            source_keyed=source_keyed,
            input_forms=input_forms,
            by_position=by_position,
            same_rows=same_rows,
            optional=tuple(optional),
            reply_changes=reply_changes,
            other_counts=other_counts,
        )
        if registry is not None:
            registry.add_task(spec, replaces, cls.__module__)
        cls.spec = spec  # type: ignore[attr-defined]
        cls.replaces = replaces  # type: ignore[attr-defined]
        return cls

    return declare


def backend(*, name: str, version: str, registry: Registry | None = None, **fields: Any) -> Callable[[C], C]:  # noqa: ANN401
    """Set the decorated class's `spec` to backend `name`'s `BackendSpec`, and declare it in `registry` when given.

    `fields` are the other `BackendSpec` fields.

    Raises:
        pydantic.ValidationError: if a field is missing or not of its declared form.
        NonCanonicalParams, UnknownTask, DuplicateDeclaration: as `Registry.add_backend`.
    """
    spec = BackendSpec(name=name, version=version, **fields)

    def declare(cls: C) -> C:
        if registry is not None:
            registry.add_backend(spec, cls.__module__)
        cls.spec = spec  # type: ignore[attr-defined]
        return cls

    return declare


def declare_module(registry: Registry, module: types.ModuleType) -> None:
    """Declare in `registry` every task, then every backend, that a class defined in `module` was decorated as.

    Raises:
        NonCanonicalParams, UnknownTask, DuplicateDeclaration: as `Registry.add_task` and `Registry.add_backend`.
    """
    defined = [o for o in vars(module).values() if isinstance(o, type) and o.__module__ == module.__name__]
    specs = [o.__dict__.get("spec") for o in defined]
    for cls, spec in zip(defined, specs, strict=True):
        if isinstance(spec, TaskSpec):
            registry.add_task(spec, cls.__dict__.get("replaces", ()), module.__name__)
    for spec in specs:
        if isinstance(spec, BackendSpec):
            registry.add_backend(spec, module.__name__)


def call_identity(  # noqa: PLR0913 - keyword-only, one argument per identity component
    task: TaskSpec,
    backend: BackendSpec,
    *,
    params: BaseModel,
    backend_params: BaseModel,
    model: ResolvedModel | None = None,
    profile_slices: Mapping[str, ProfileSliceIdentity] | None = None,
    batch_formation: str | None = None,
    chunk_grid: str | None = None,
    service: Attestation | None = None,
) -> CallIdentity:
    """Return the identity of calling `backend` for `task`, apart from its inputs (ADR-002).

    `params` is an instance of the task's params model and `backend_params` of the backend's; `model` is the resolved
    model, which enters as its `key_identity()`, as does each companion the call runs (`companions_for`);
    `profile_slices` maps each profile slice the call reads to its `profile:` identity. `batch_formation` (a formation
    class) and `chunk_grid` are given exactly when the backend declares them output-affecting. `service` is the
    attestation of the service answering the call, given exactly when the backend is a server backend. The runtime
    builds it with `senselab_core.runtime.keys.call_identity_of`.

    Raises:
        ValueError: if the backend implements another task, params or backend params do not match the declarations,
            an output-affecting component is given undeclared or missing, or `service` is given for a backend that is
            not a server backend or missing for one that is.
        UnpinnedModel: if `model` is not pinned.
        pydantic.ValidationError: if an identity is not of its typed form.
    """
    if backend.task != task.name:
        raise ValueError(f"backend {backend.name!r} implements {backend.task!r}, not {task.name!r}")
    for model_type, value, whose in ((task.params, params, task.name), (backend.params, backend_params, backend.name)):
        if type(value) is not model_type:
            raise ValueError(f"params of {whose!r} are {model_type.__name__}, got {type(value).__name__}")
    components = {"batch_formation": batch_formation, "chunk_grid": chunk_grid}
    for name, component in components.items():
        if (name in backend.output_affecting) != (component is not None):
            state = "declares" if name in backend.output_affecting else "does not declare"
            raise ValueError(f"backend {backend.name!r} {state} {name} output-affecting, got {component!r}")
    if (backend.server is not None) != (service is not None):
        state = "is" if backend.server is not None else "is not"
        raise ValueError(f"backend {backend.name!r} {state} a server backend, got service {service!r}")
    return CallIdentity(
        task=task.name,
        task_version=task.version,
        backend=backend.name,
        backend_version=backend.version,
        model=None if model is None else model.key_identity(),
        params=params.model_dump(mode="json"),
        backend_params=backend_params.model_dump(mode="json"),
        profile_slices=profile_slices or {},
        service=service,
        companion_models={c.role: c.resolved.key_identity() for c in backend.companions_for(params)},
        **components,
    )
