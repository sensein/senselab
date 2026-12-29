"""Shared base model and field types of the kernel."""

import difflib
import math
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, NoReturn, Self, TypeVar, cast

import numpy
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    ModelWrapValidatorHandler,
    PlainSerializer,
    Strict,
    StringConstraints,
    ValidationError,
    ValidatorFunctionWrapHandler,
    model_validator,
)
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from senselab_worker.canonical import ARRAY_TOKEN, QUIET_NAN_BITS, Recurse, Tokeniser, Walk
from senselab_worker.digest import identity_digest, npy_digest

K = TypeVar("K")
V = TypeVar("V")
F = TypeVar("F", bound="Frozen")

_DIGEST_TAG = "value@2"


class FrozenMapping(Mapping[K, V]):
    """A read-only mapping that pickles and deep-copies.

    Item assignment and deletion raise `TypeError`; attribute assignment raises `AttributeError`; a
    second call of `__init__` on a built mapping raises `TypeError`.
    """

    __slots__ = ("_items",)
    _items: MappingProxyType[K, V]

    def __init__(self, items: Mapping[K, V]) -> None:
        """Hold a copy of `items`; a mapping is initialised once."""
        try:
            object.__getattribute__(self, "_items")
        except AttributeError:
            object.__setattr__(self, "_items", MappingProxyType(dict(items)))
            return
        raise TypeError("a FrozenMapping is initialised once")

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"FrozenMapping is read-only; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"FrozenMapping is read-only; cannot delete {name!r}")

    def __getitem__(self, key: K) -> V:
        return self._items[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"FrozenMapping({dict(self._items)!r})"

    def __reduce__(self) -> tuple[type["FrozenMapping[K, V]"], tuple[dict[K, V]]]:
        return type(self), (dict(self._items),)


def is_frozen(a: numpy.ndarray) -> bool:
    """Whether `a` is a plain C-order little-endian array whose `.base` chain ends in an immutable `bytes` object."""
    if type(a) is not numpy.ndarray or not a.flags.c_contiguous or a.dtype.byteorder == ">":
        return False
    node: object = a
    while isinstance(node, numpy.ndarray):
        if node.flags.writeable:
            return False
        node = node.base
    return type(node) is bytes


def frozen_array(a: object) -> numpy.ndarray:
    """Return `a` if it `is_frozen`, otherwise a C-order little-endian copy whose buffer is an immutable `bytes` object.

    Neither the returned array nor any array on its `.base` chain can be made writeable.

    Raises:
        ValueError: if `a` is an ndarray subclass (a masked array, for example), whose extra state
            a plain copy would drop, or holds Python objects.
    """
    if isinstance(a, numpy.ndarray) and type(a) is not numpy.ndarray:
        raise ValueError(f"not a plain numpy.ndarray: {type(a).__module__}.{type(a).__qualname__}")
    if isinstance(a, numpy.ndarray) and is_frozen(a):
        return a
    x = numpy.asarray(a)
    if x.dtype.hasobject:
        raise ValueError(f"an array of Python objects has no bytes to own: {x.dtype}")
    dtype = x.dtype.newbyteorder("<")
    data = numpy.ascontiguousarray(x, dtype=dtype).tobytes(order="C")
    return numpy.frombuffer(data, dtype=dtype).reshape(x.shape)


_NPY_DIGESTS: dict[int, str] = {}
"""Digests of live frozen arrays by `id`, read and written by single dict calls under no lock (`_forget` runs from the
garbage collector, inside any allocation)."""


def _forget(key: int) -> None:
    _NPY_DIGESTS.pop(key, None)


def held_npy_digest(a: numpy.ndarray) -> str:
    """Return `npy_digest("npy@1", a)`, computed once per frozen array (`is_frozen`) and reused while it lives."""
    if not is_frozen(a):
        return npy_digest("npy@1", a)
    key = id(a)
    held = _NPY_DIGESTS.get(key)
    if held is not None:
        return held
    digest = npy_digest("npy@1", a)
    if _NPY_DIGESTS.setdefault(key, digest) is digest:
        weakref.finalize(a, _forget, key)
    return digest


def _array_token(a: numpy.ndarray, recurse: Recurse, path: str) -> object:
    return {ARRAY_TOKEN: held_npy_digest(a)}


@dataclass(frozen=True)
class HashedArray:
    """An array of which only the `digest` (`npy_digest`) is held; it is digested as the array is."""

    digest: str


def _value_family(v: object) -> tuple[str | None, object] | None:
    if isinstance(v, Frozen):
        return "$value", {"type": _type_name(type(v)), "fields": _fields(v)}
    if isinstance(v, type):
        return "$type", _type_name(v)
    if isinstance(v, Mapping):
        return None, dict(v)
    if isinstance(v, HashedArray):
        return ARRAY_TOKEN, v.digest
    return None


def _type_name(t: type) -> str:
    return f"{t.__module__}.{t.__qualname__}"


def _fields(v: "Frozen") -> dict[str, object]:
    return {name: getattr(v, name) for name in type(v).model_fields if name not in type(v).digest_excluded}


_TOKENISER = Tokeniser(array=_array_token, extra=_value_family)


def value_digest(type_name: str, fields: Mapping[str, object]) -> str:
    """Return `identity_digest("value@2", {"type": type_name, "fields": <fields in tokens>})`.

    `fields` is written by the shared `canonical.Tokeniser`, which gives each family outside JSON its
    own token: an array is `{"$array": <sha256 of its canonical .npy>}`, an integer outside the
    I-JSON range `{"$int": "<decimal>"}`, a non-finite float `{"$f": ...}`, a type
    `{"$type": "<module>.<qualname>"}` and a `Frozen` value `{"$value": {"type": ..., "fields": ...}}`;
    any other mapping is an object, and a key that starts with `$` gains one more `$`. A set, an enum, a path,
    bytes and a `Decimal` have no canonical form.

    Raises:
        NoCanonicalForm: on a value of no family, a lone surrogate, nesting deeper than `MAX_DEPTH`, or a
            container that contains itself.
        ValueError: if the tokens, inside the `{"type", "fields"}` envelope, nest deeper than `MAX_DEPTH` or
            exceed `MAX_CANONICAL_CHARS`.
    """
    return identity_digest(_DIGEST_TAG, {"type": type_name, "fields": _TOKENISER(fields, "fields")})


def digest_of(v: "Frozen") -> str:
    """Return `v`'s `value@2` digest over its held fields, computed rather than read from its cache."""
    return value_digest(_type_name(type(v)), _fields(v))


def _held_frozen(x: object) -> Iterator["Frozen"]:
    """Yield each `Frozen` held in `x` or in the containers inside it, not entering a `Frozen` or a container twice."""
    seen: set[int] = set()
    pending = [x]
    while pending:
        item = pending.pop()
        if isinstance(item, Frozen):
            yield item
        elif isinstance(item, (Mapping, list, tuple)) and id(item) not in seen:
            seen.add(id(item))
            pending.extend(reversed(list(item.values() if isinstance(item, Mapping) else item)))


def _children(value: "Frozen") -> Iterator["Frozen"]:
    for name in type(value).model_fields:
        yield from _held_frozen(getattr(value, name))


def _nodes(value: "Frozen") -> list["Frozen"]:
    """Return `value` and every `Frozen` it holds, depth first, in field order, each object once."""
    found: dict[int, Frozen] = {}
    pending = [value]
    while pending:
        node = pending.pop()
        if id(node) not in found:
            found[id(node)] = node
            pending.extend(reversed(list(_children(node))))
    return list(found.values())


def _reads(value: "Frozen") -> list["ReadUnder | None"]:
    return [v.read_under() for v in _nodes(value)]


def _carry(reads: Sequence["ReadUnder | None"], built: F) -> F:
    """Give `built`, a rebuild of the value `reads` came from, the same read of itself and of each value it holds."""
    nodes = _nodes(built)
    if len(nodes) != len(reads):
        nodes, reads = nodes[:1], reads[:1]
    for node, read in zip(nodes, reads, strict=True):
        held = object.__getattribute__(node, "__pydantic_private__")
        object.__setattr__(node, "__pydantic_private__", MappingProxyType({**held, "_read": read}))
    return built


def _rebuild(cls: type[F], fields: dict[str, Any], reads: Sequence["ReadUnder | None"] = ()) -> F:
    built = cls.model_validate(fields)
    return _carry(reads, built) if any(reads) else built


SUGGESTIONS = 3
"""How many close names an error suggests."""


def closest(word: str, known: Iterable[str], n: int = SUGGESTIONS) -> list[str]:
    """Return up to `n` of `known` closest to `word`."""
    return difflib.get_close_matches(word, sorted(known), n=n)


def refuse_unknown(what: str, given: Iterable[object], known: Iterable[str], prefix: str = "") -> None:
    """Refuse the first name of `given` that is not in `known`; `what` says what the names are.

    Raises:
        ValueError: naming it after `prefix`, the closest known name and every known one.
    """
    names = sorted(known)
    for key in sorted(set(given) - set(names), key=str):
        close = closest(str(key), names, n=1)
        hint = f"; did you mean {close[0]!r}?" if close else ""
        raise ValueError(f"unknown {what} {prefix + str(key)!r}{hint}; known: {names}")


def backend_level(value: object) -> object:
    """Return `value`; refuse a `backend_params` entry that is not a mapping: its name is a param, not a backend."""
    if isinstance(value, Mapping):
        for name, entry in value.items():
            if not isinstance(entry, Mapping):
                form = f"{{'<backend>': {{{name!r}: {entry!r}}}}}"
                raise ValueError(f"the first level of backend_params is a backend name: write {form}")
    return value


def thawed(value: object, walk: Walk | None = None) -> Any:  # noqa: ANN401
    """Return `value` with every `Mapping` as a `dict` and every `list` or `tuple` as a `list`.

    A container shared by several parents is thawed once per depth, through the shared guard.

    Raises:
        ValueError: if a container contains itself or nests deeper than `MAX_DEPTH`.
    """
    walk = Walk() if walk is None else walk
    if isinstance(value, Mapping):
        items = value
        return walk.enter(value, lambda: {k: thawed(x, walk) for k, x in items.items()})
    if isinstance(value, (list, tuple)):
        elements: Sequence[object] = value
        return walk.enter(value, lambda: [thawed(x, walk) for x in elements])
    return value


def _is_sealed(v: "Frozen") -> bool:
    return type(getattr(v, "__pydantic_private__", None)) is MappingProxyType


def _seal(v: "Frozen") -> None:
    """Make a freshly validated value read-only: its fields-set and its derived private values."""
    if _is_sealed(v):
        return
    private = MappingProxyType(dict(v._derived()))
    object.__setattr__(v, "__pydantic_fields_set__", frozenset(object.__getattribute__(v, "__pydantic_fields_set__")))
    object.__setattr__(v, "__pydantic_private__", private)


@dataclass
class _Reading:
    tag: str
    dropped: list[str]


@dataclass(frozen=True)
class ReadUnder:
    """What reading a value under a later minor cost.

    `tag` is the tag it was read under; `dropped` the fields the reader did not declare, as `<Type>.<field>`,
    dropped from the value and every value below it.
    """

    tag: str
    dropped: tuple[str, ...]


_READING: ContextVar[_Reading | None] = ContextVar("senselab_reading", default=None)
"""The record being validated, when it declares a later minor of its format: every `Frozen` under it drops the
fields it does not declare and says so here. Set by `formats.reading`."""


def ignoring_unknown_fields() -> bool:
    """Whether the record being validated declares a later minor of its format (`formats.reading`)."""
    return _READING.get() is not None


def _declared(cls: type["Frozen"], data: Mapping[Any, Any]) -> dict[Any, Any]:
    """Return `data` without the keys `cls` declares no field for, by name or alias."""
    names = set(cls.model_fields)
    for field in cls.model_fields.values():
        names.update(a for a in (field.alias, field.validation_alias) if isinstance(a, str))
    return {k: v for k, v in data.items() if k in names}


def _held_fields(cls: type["Frozen"], data: object) -> object:
    """Return what `cls` validates: a sealed instance of exactly `cls` as itself, any other model as its fields.

    Raises:
        ValueError: for anything that is neither a mapping nor a pydantic model.
    """
    if type(data) is cls and _is_sealed(data):
        return data
    if isinstance(data, BaseModel):
        held = object.__getattribute__(data, "__dict__")
        return {name: held[name] for name in cls.model_fields if name in held}
    if isinstance(data, Mapping):
        return data
    raise ValueError(f"{cls.__name__} is built from a mapping of its fields, not from a {type(data).__qualname__}")


_SCHEMA_GENERATOR_POSITION = 3
"""The position of `schema_generator` in `BaseModel.model_json_schema`'s parameters, counted from one."""


class FrozenJsonSchema(GenerateJsonSchema):
    """The JSON Schema generator of `Frozen` models, `Frozen.model_json_schema`'s default.

    It reads a model through the wrapper `_held_fields` runs in, so a recursive type has a schema.
    """

    def generate_inner(self, schema: Any) -> JsonSchemaValue:  # noqa: ANN401 - a core schema or field
        """Generate the schema of `schema`, or of the referenced model schema a `Frozen` wrapper holds."""
        inner = schema.get("schema")
        if schema.get("type") == "function-wrap" and "ref" not in schema and isinstance(inner, dict) and "ref" in inner:
            return super().generate_inner(inner)
        return super().generate_inner(schema)


class Frozen(BaseModel):
    """Immutable pydantic model that may hold numpy arrays.

    Every array a value holds is a `frozen_array`. A value is built only by validating a mapping of
    its fields (`__init__`, `model_validate`, `model_validate_json`, nested validation). A sealed
    instance of exactly the type passes as itself; any other model (an unsealed one, one made by
    `BaseModel.model_construct`, a subclass) is validated again from its fields as the type; any other
    object, `from_attributes` included, is refused. Values compare and hash by `canonical_digest`,
    computed when the value is built. Every copy (pickle, `copy`, `deepcopy`, `model_copy`,
    `__setstate__` on a blank instance) is rebuilt through `model_validate`, so it runs every
    validator. `model_construct` is refused. Validation errors do not repeat their input.

    A built value is read-only: attribute assignment and deletion raise `ValidationError`, its private
    values are a read-only mapping, `__setstate__` on it raises `TypeError`, and the class's `model_config`
    is a read-only mapping.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, extra="forbid", hide_input_in_errors=True)

    digest_excluded: ClassVar[frozenset[str]] = frozenset()
    """The fields left out of the digest, and so out of equality: provenance a value carries and is not made of."""

    identity_ignore: ClassVar[tuple[str, ...]] = ()
    """Field patterns left out of the content identity under every identity policy: what a value is not made of."""

    clock_fields: ClassVar[tuple[str, ...] | None] = None
    """The fields a re-bind to another clock shifts; a type with a `clock_id` must declare them (`()` for none)."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: type[BaseModel], handler: GetCoreSchemaHandler) -> Any:  # noqa: ANN401
        """Wrap the model's schema so `_held_fields` runs before any validator a subclass declares."""
        inner = handler(source)

        def build(data: object, validate: ValidatorFunctionWrapHandler) -> object:
            return validate(_held_fields(cls, data))

        return {"type": "function-wrap", "function": {"type": "no-info", "function": build}, "schema": inner}

    @classmethod
    def _reading(cls, data: object) -> AbstractContextManager[object]:  # noqa: ARG003
        """Return the scope `data` is validated in; a type that declares its own format enters its reading rules."""
        return nullcontext()

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401 - pydantic's arguments
        """Return pydantic's JSON Schema of the model, generated by `FrozenJsonSchema` unless a generator is given."""
        if len(args) < _SCHEMA_GENERATOR_POSITION:
            kwargs.setdefault("schema_generator", FrozenJsonSchema)
        return super().model_json_schema(*args, **kwargs)

    @model_validator(mode="wrap")
    @classmethod
    def _build(cls, data: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        """Validate a mapping or an instance (`_held_fields`) in its reading scope, and seal the value built.

        While that scope is a later minor the undeclared fields are dropped. It runs at every occurrence of the type,
        one pydantic reaches by reference included.
        """
        data = _held_fields(cls, data)
        with cls._reading(data):
            read = _READING.get()
            if read is None or not isinstance(data, Mapping):
                value = handler(data)
            else:
                kept, start = _declared(cls, data), len(read.dropped)
                read.dropped.extend(f"{cls.__name__}.{k}" for k in data if k not in kept)
                value = handler(kept)
                object.__setattr__(
                    value, "__pydantic_private__", {"_read": ReadUnder(read.tag, tuple(read.dropped[start:]))}
                )
        _seal(value)
        return value

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:  # noqa: ANN401
        """Hold the subclass's config as a read-only mapping, and require a clock type to declare its clock fields.

        Raises:
            TypeError: if a type with a `clock_id` field has no `clock_fields`, or names one that is not a field, or
                `digest_excluded` names a field it does not have.
        """
        super().__pydantic_init_subclass__(**kwargs)
        if not cls.digest_excluded <= set(cls.model_fields):
            raise TypeError(
                f"{cls.__name__}: digest_excluded names {sorted(cls.digest_excluded - set(cls.model_fields))}"
            )
        unknown = [name for name in cls.clock_fields or () if name not in cls.model_fields]
        if unknown or ("clock_id" in cls.model_fields and cls.clock_fields is None):
            raise TypeError(
                f"{cls.__name__}: clock_fields must name its clock-relative fields, got {unknown or 'none declared'}"
            )
        cls.model_config = MappingProxyType(dict(cls.model_config))  # type: ignore[assignment]

    def _derived(self) -> Mapping[str, object]:
        """Return the private values a built value holds; a subclass extends this mapping."""
        held = object.__getattribute__(self, "__pydantic_private__") or {}
        read = held.get("_read")
        if read is None:
            below = [r for child in _children(self) if (r := child.read_under()) is not None]
            read = ReadUnder(below[0].tag, tuple(k for r in below for k in r.dropped)) if below else None
        return {"_canonical": digest_of(self), "_read": read}

    def read_under(self) -> ReadUnder | None:
        """Return what reading this value under a later minor cost, None when it was read under its own."""
        read: ReadUnder | None = (self.__pydantic_private__ or {}).get("_read")
        return read

    def canonical_digest(self) -> str:
        """Return `value_digest("<module>.<qualname>", <each field's held value>)`, computed when the value was built.

        Fields are read as held, not dumped, so a `Frozen` value inside is `{"$value": ...}` and a
        held value and a mapping of its fields differ. A file-backed value's digest covers its path
        and stamp, not its bytes: two values over the same bytes at two paths are unequal.
        """
        return str(self.__pydantic_private__["_canonical"])  # type: ignore[index]

    def __setattr__(self, name: str, value: object) -> NoReturn:
        """Refuse with pydantic's `frozen_instance` `ValidationError`, whatever the name and the config."""
        raise ValidationError.from_exception_data(
            type(self).__name__, [{"type": "frozen_instance", "loc": (name,), "input": value}]
        )

    def __delattr__(self, name: str) -> NoReturn:
        """Refuse with pydantic's `frozen_instance` `ValidationError`, whatever the name and the config."""
        raise ValidationError.from_exception_data(
            type(self).__name__, [{"type": "frozen_instance", "loc": (name,), "input": None}]
        )

    def __setstate__(self, state: dict[Any, Any]) -> None:
        """Initialise a blank instance from `state["__dict__"]` through `model_validate`.

        Raises:
            TypeError: if the instance is already built.
            ValidationError: if the state's fields do not validate.
        """
        if _is_sealed(self):
            raise TypeError(f"{type(self).__name__} is read-only; __setstate__ applies only to a blank instance")
        built = type(self).model_validate(dict(state.get("__dict__", {})))
        for name in ("__pydantic_extra__", "__pydantic_private__", "__pydantic_fields_set__", "__dict__"):
            object.__setattr__(self, name, object.__getattribute__(built, name))

    def __eq__(self, other: object) -> bool:
        """Return whether `other` is of the same type with the same `canonical_digest`."""
        if not isinstance(other, Frozen):
            return NotImplemented
        return type(self) is type(other) and self.canonical_digest() == other.canonical_digest()

    def __hash__(self) -> int:
        """Return `hash(self.canonical_digest())`."""
        return hash(self.canonical_digest())

    def __reduce__(self) -> tuple[Callable[..., Any], tuple[type[Self], dict[str, Any], list[ReadUnder | None]]]:
        """Pickle as the dump, rebuilt through `model_validate`."""
        return _rebuild, (type(self), self.model_dump(), _reads(self))

    def __copy__(self) -> Self:
        """Return a copy rebuilt through `model_validate`."""
        return _rebuild(type(self), self.model_dump(), _reads(self))

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        """Return a copy rebuilt through `model_validate`; a held array that `is_frozen` is shared, not copied."""
        copied = _rebuild(type(self), self.model_dump(), _reads(self))
        if memo is not None:
            memo[id(self)] = copied
        return copied

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        """Return `model_validate` of the dump merged with `update`, so every validator runs; `deep` has no effect.

        Raises:
            ValueError: if `update` names a field the type does not have.
        """
        unknown = sorted(set(update or {}) - set(type(self).model_fields), key=str)
        if unknown:
            raise ValueError(f"{type(self).__name__} has no fields {unknown}; known: {sorted(type(self).model_fields)}")
        return _carry(_reads(self), type(self).model_validate({**self.model_dump(), **(update or {})}))

    @classmethod  # type: ignore[no-redef]
    def model_construct(cls, _fields_set: set[str] | None = None, **values: object) -> Self:  # type: ignore[override]
        """Refuse: a value is built only through validation.

        Raises:
            TypeError: always.
        """
        raise TypeError("Frozen values are built through validation")


Frozen.model_config = MappingProxyType(dict(Frozen.model_config))  # type: ignore[assignment]


def _numpy_int_to_int(v: object) -> object:
    return int(v) if isinstance(v, numpy.integer) else v


def require_ns(t: object, name: str) -> int:
    """Return `t` as an int if it is an integer (numpy integers included, bools not); raise `TypeError` otherwise."""
    if isinstance(t, bool) or not isinstance(t, (int, numpy.integer)):
        raise TypeError(f"{name} must be integer nanoseconds, got {type(t).__name__}")
    return int(t)


def _finite(v: float) -> float:
    if not math.isfinite(v):
        raise ValueError(f"must be finite, got {v}")
    return v


def require_finite(a: numpy.ndarray, what: str, *, nan_is_missing: bool = False) -> numpy.ndarray:
    """Return a frozen copy of `a` with no infinite value and, unless `nan_is_missing`, no NaN.

    With `nan_is_missing`, a NaN marks a missing sample and is held as the one quiet NaN without payload
    (`canonical.QUIET_NAN_BITS`), whatever its sign or payload.

    Raises:
        ValueError: naming `what`, on an infinite value, or on a NaN unless `nan_is_missing`.
    """
    held = frozen_array(a)
    if held.dtype.kind != "f":
        return held
    if numpy.isinf(held).any():
        raise ValueError(f"{what} must be finite; infinite values are refused")
    nan = numpy.isnan(held)
    if not nan.any():
        return held
    if not nan_is_missing:
        raise ValueError(f"{what} must be finite; NaN values are refused")
    out = numpy.array(held, copy=True)
    out.view(f"<u{out.dtype.itemsize}")[nan] = QUIET_NAN_BITS[out.dtype.itemsize]
    return frozen_array(out)


NUMERIC_KINDS = "iuf"
"""Dtype kinds a numeric array may hold: signed and unsigned integers and floats."""

LABEL_KINDS = "biufU"
"""Dtype kinds a label array may hold: those `canonical_npy_bytes` stores."""

ARRAY_FORM_KEYS = ("dtype", "shape", "values")
"""The keys of an array's JSON form (`array_form`)."""

NOT_IN_JSON: Mapping[str, float] = FrozenMapping({"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf})
"""The numbers JSON does not have, by the text an array's JSON form holds each as."""

_KIND_TYPES: Mapping[str, tuple[type, ...]] = FrozenMapping(
    {"b": (bool,), "i": (int,), "u": (int,), "f": (int, float), "U": (str,)}
)
"""The types of the values an array's JSON form holds, by dtype kind."""


def array_form(a: numpy.ndarray) -> dict[str, object]:
    """Return `a` as JSON: its little-endian `dtype` as numpy writes it, its `shape` and its `values` in C order.

    Raises:
        ValueError: if `a` holds neither booleans, integers, floats nor text.
    """
    held = frozen_array(a)
    if held.dtype.kind not in LABEL_KINDS or held.dtype.char in "gG":
        raise ValueError(f"an array of {held.dtype} has no JSON form")
    values = held.ravel().tolist()
    if held.dtype.kind == "f" and not numpy.isfinite(held).all():
        names = {math.inf: "Infinity", -math.inf: "-Infinity"}
        values = [v if math.isfinite(v) else names.get(v, "NaN") for v in values]
    return dict(zip(ARRAY_FORM_KEYS, (held.dtype.str, list(held.shape), values), strict=True))


def is_array_form(v: object) -> bool:
    """Whether `v` is a mapping of the keys of an array's JSON form."""
    return isinstance(v, Mapping) and len(v) == len(ARRAY_FORM_KEYS) and all(k in v for k in ARRAY_FORM_KEYS)


def _held_floats(values: Sequence[int | float], dtype: numpy.dtype) -> numpy.ndarray:
    """Return `values` as an array of the float `dtype`, a decimal fraction as the nearest number it holds.

    Raises:
        ValueError: on an integer `dtype` does not hold exactly, or a finite number beyond its range.
    """
    refusal = f"a value does not fit {dtype}"
    try:
        with numpy.errstate(over="ignore"):
            held = numpy.array(values, dtype=dtype)
    except OverflowError as err:
        raise ValueError(refusal) from err
    beyond = numpy.flatnonzero(numpy.isinf(held)).tolist()
    rounded = any(type(v) is int and int(x) != v for v, x in zip(values, held.tolist(), strict=True) if x - x == 0)
    if rounded or any(not math.isinf(values[i]) for i in beyond):
        raise ValueError(refusal)
    return held


def _read_array(form: Mapping[str, Any]) -> numpy.ndarray:
    """Return the array a JSON form holds (`array_form`).

    Raises:
        ValueError: if its dtype has no JSON form, its shape is not one, or its values are not of that dtype, do not
            fit it (`_held_floats`) or do not fill the shape.
    """
    named, shape, values = (form[k] for k in ARRAY_FORM_KEYS)
    try:
        dtype = numpy.dtype(str(named))
    except (TypeError, ValueError, SyntaxError) as err:
        raise ValueError(f"{named!r} is no numpy dtype") from err
    if dtype.kind not in _KIND_TYPES or dtype.char in "gG":
        raise ValueError(f"an array of {dtype} has no JSON form")
    if not isinstance(shape, list | tuple) or not isinstance(values, list | tuple):
        raise ValueError("an array's shape and values are lists; the values are flat, in C order")
    if dtype.kind == "f":
        values = [NOT_IN_JSON.get(v, v) if isinstance(v, str) else v for v in values]
    if wrong := {type(v) for v in values}.difference(_KIND_TYPES[dtype.kind]):
        raise ValueError(f"an array of {dtype} holds {' and '.join(sorted(t.__name__ for t in wrong))} values")
    if any(type(n) is not int or n < 0 for n in shape) or math.prod(shape) != len(values):
        raise ValueError(f"an array of {len(values)} values has not the shape {list(shape)}")
    if dtype.kind in "iu" and values:
        bounds = numpy.iinfo(dtype)
        if min(values) < bounds.min or max(values) > bounds.max:
            raise ValueError(f"a value does not fit {dtype}")
    if dtype.kind == "f":
        return _held_floats(values, dtype).reshape(shape)
    return numpy.array(values, dtype=str if dtype.kind == "U" else dtype).reshape(shape)


def _plain_array(v: object) -> numpy.ndarray:
    if isinstance(v, numpy.ndarray) and type(v) is not numpy.ndarray:
        raise ValueError(f"not a plain numpy.ndarray: {type(v).__module__}.{type(v).__qualname__}")
    return _read_array(cast(Mapping[str, Any], v)) if is_array_form(v) else numpy.asarray(v)


def as_int64_array(v: object, what: str = "nanosecond times") -> numpy.ndarray:
    """Validate a 1-D signed or unsigned integer array of `what` and return it as a frozen int64 copy."""
    a = _plain_array(v)
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError(f"{what} must be a 1-D integer array, got {a.ndim}-D {a.dtype}")
    if not numpy.can_cast(a.dtype, numpy.int64, casting="safe"):
        raise ValueError(f"{what} must fit int64, got {a.dtype}")
    return frozen_array(a.astype(numpy.int64, copy=False))


def as_ns_array(v: object) -> numpy.ndarray:
    """Validate a 1-D signed or unsigned integer array and return it as a frozen int64 copy."""
    return as_int64_array(v)


def as_numeric_array(v: object, ndim: int) -> numpy.ndarray:
    """Validate an `ndim`-D integer or float array (no bool, complex or datetime) and return a frozen copy."""
    a = _plain_array(v)
    if a.ndim != ndim or a.dtype.kind not in NUMERIC_KINDS or a.dtype.char in "gG":
        raise ValueError(f"expected a {ndim}-D integer or float array, got {a.ndim}-D {a.dtype}")
    return frozen_array(a)


def as_label_array(v: object) -> numpy.ndarray:
    """Validate a 1-D array of bools, numbers or strings and return a frozen copy.

    A string array is held at the width of its longest string (at least 1), so two arrays holding the
    same strings are one value whatever width they were built at. A list or JSON form with a string that
    ends in a NUL is refused: numpy drops it.
    """
    a = _plain_array(v)
    if a.dtype.kind == "U" and not isinstance(v, numpy.ndarray):
        given = cast(Mapping[str, Any], v)["values"] if is_array_form(v) else v
        if any(isinstance(x, str) and x.endswith("\0") for x in cast(Iterable[object], given)):
            raise ValueError(
                "a label ends in a NUL, which numpy drops: strip it, or pass a numpy array, held without it"
            )
    if a.ndim != 1 or a.dtype.kind not in LABEL_KINDS or a.dtype.char in "gG":
        raise ValueError(f"labels must be a 1-D bool, number or str array, got {a.ndim}-D {a.dtype}")
    if a.dtype.kind == "U":
        width = int(numpy.char.str_len(a).max(initial=1))
        a = a.astype(f"<U{width}")
    return frozen_array(a)


INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1

Nanoseconds = Annotated[int, BeforeValidator(_numpy_int_to_int), Strict(), Field(ge=INT64_MIN, le=INT64_MAX)]
"""Integer nanoseconds in the int64 range; numpy integers are accepted, floats, bools and strings are not."""

NonNegativeNs = Annotated[Nanoseconds, Field(ge=0)]

NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]

FiniteFloat = Annotated[float, Strict(), AfterValidator(_finite)]
"""A finite float; an int is accepted, bools and strings are not."""

Rate = Annotated[float, Strict(), Field(gt=0, allow_inf_nan=False)]
"""A sampling rate in Hz: a positive finite number; bools, strings and non-finite values are refused."""


@dataclass(frozen=True)
class ArrayForm:
    """What an array field holds, for its JSON Schema: element JSON types `items`, `ndim`, `unit`, `meaning`."""

    items: tuple[str, ...]
    ndim: int = 1
    unit: str | None = None
    meaning: str = ""

    def schema(self) -> dict[str, Any]:
        """Return the schema of the array: lists nested `ndim` deep, or its JSON form (`array_form`)."""
        node: dict[str, Any] = {"type": self.items[0] if len(self.items) == 1 else list(self.items)}
        for _ in range(self.ndim):
            node = {"type": "array", "items": node}
        node["type"] = ["array", "object"]
        node["properties"] = {
            "dtype": {"type": "string"},
            "shape": {"type": "array", "items": {"type": "integer"}},
            "values": {"type": "array", "items": {"type": ["string", "number", "boolean"]}},
        }
        node["required"] = list(ARRAY_FORM_KEYS)
        described = "-D ".join([str(self.ndim), "array"]) + (f" in {self.unit}" if self.unit else "")
        node["description"] = f"{described}. {self.meaning}".strip()
        node["x-senselab-ndim"] = self.ndim
        if self.unit:
            node["x-senselab-unit"] = self.unit
        return node

    def __get_pydantic_json_schema__(self, core_schema: Any, handler: Any) -> dict[str, Any]:  # noqa: ANN401, ARG002
        """Give the field this schema in place of the generator's, wherever the field is used."""
        return self.schema()


NsArray = Annotated[
    numpy.ndarray,
    BeforeValidator(as_ns_array),
    ArrayForm(("integer",), 1, "ns", "int64 nanoseconds on the clock named by `clock_id`."),
]
"""1-D frozen int64 nanoseconds."""

LabelArray = Annotated[
    numpy.ndarray,
    BeforeValidator(as_label_array),
    ArrayForm(("string", "number", "boolean"), 1, None, "One label per row, all of one kind."),
]
"""1-D frozen labels."""

StrMap = Annotated[Mapping[str, str], AfterValidator(FrozenMapping), PlainSerializer(dict)]
"""A read-only str-to-str mapping; serialised as a dict."""
